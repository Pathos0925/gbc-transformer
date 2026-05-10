#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q 12
#define ONE (1 << Q)
#define MAX_SEQ 256

typedef struct {
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t max_seq_len;
} Config;

typedef struct {
    char name[32];
    uint32_t rows;
    uint32_t cols;
    uint32_t *scale_q16;
    int8_t *data;
} Q8Tensor;

typedef struct {
    Config config;
    uint32_t tensor_count;
    Q8Tensor *tensors;
    Q8Tensor *tok_embeddings;
    Q8Tensor *rms_att_weight;
    Q8Tensor *wq;
    Q8Tensor *wk;
    Q8Tensor *wv;
    Q8Tensor *wo;
    Q8Tensor *rms_ffn_weight;
    Q8Tensor *w1;
    Q8Tensor *w2;
    Q8Tensor *w3;
    Q8Tensor *rms_final_weight;
    Q8Tensor *freq_cis_real;
    Q8Tensor *freq_cis_imag;
    Q8Tensor *wcls;
} Q8Model;

typedef struct {
    char **vocab;
    int32_t *vocab_scores;
    int vocab_size;
    int max_token_length;
} Tokenizer;

static int32_t s_x[64], s_xb[64], s_xb2[64], s_hb[172], s_hb2[172];
static int32_t s_q[64], s_k[64], s_v[64];
static int32_t s_att[8 * MAX_SEQ];
static int32_t s_logits[512];
static int32_t s_key_cache[5 * MAX_SEQ * 64];
static int32_t s_value_cache[5 * MAX_SEQ * 64];

static void die(const char *message) {
    fprintf(stderr, "error: %s\n", message);
    exit(1);
}

static uint16_t read_u16(FILE *file) {
    uint8_t b[2];
    if (fread(b, 1, 2, file) != 2) die("unexpected eof");
    return (uint16_t)(b[0] | (b[1] << 8));
}

static uint32_t read_u32(FILE *file) {
    uint8_t b[4];
    if (fread(b, 1, 4, file) != 4) die("unexpected eof");
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static int32_t read_i32(FILE *file) {
    return (int32_t)read_u32(file);
}

static uint32_t isqrt64(uint64_t x) {
    uint64_t op = x;
    uint64_t res = 0;
    uint64_t one = (uint64_t)1 << 62;
    while (one > op) one >>= 2;
    while (one != 0) {
        if (op >= res + one) {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    return (uint32_t)res;
}

static int32_t q8_value_to_q12(const Q8Tensor *tensor, uint32_t row, uint32_t col) {
    int32_t q = tensor->data[row * tensor->cols + col];
    int64_t v = (int64_t)q * (int64_t)tensor->scale_q16[row];
    return (int32_t)(v >> 4);
}

static void copy_q8_row_to_q12(int32_t *out, const Q8Tensor *tensor, uint32_t row, uint32_t cols) {
    for (uint32_t i = 0; i < cols; i++) out[i] = q8_value_to_q12(tensor, row, i);
}

static void matmul_q8(int32_t *out, const int32_t *x, const Q8Tensor *w, uint32_t row0, int n, int d) {
    for (int i = 0; i < d; i++) {
        uint32_t row = row0 + (uint32_t)i;
        const int8_t *wr = w->data + row * w->cols;
        int64_t acc = 0;
        for (int j = 0; j < n; j++) acc += (int64_t)wr[j] * (int64_t)x[j];
        acc = (acc * (int64_t)w->scale_q16[row]) >> 16;
        if (acc > INT32_MAX) acc = INT32_MAX;
        if (acc < INT32_MIN) acc = INT32_MIN;
        out[i] = (int32_t)acc;
    }
}

static int32_t exp_neg_q12(int32_t x_q12) {
    if (x_q12 <= 0) return ONE;
    if (x_q12 >= 8 * ONE) return 0;

    int64_t x = x_q12;
    int64_t x2 = (x * x) >> Q;
    int64_t x3 = (x2 * x) >> Q;
    int64_t x4 = (x3 * x) >> Q;
    int64_t denom = ONE + x + (x2 >> 1) + (x3 / 6) + (x4 / 24);
    if (denom <= 0) return 0;
    return (int32_t)(((int64_t)ONE * ONE) / denom);
}

static int32_t sigmoid_q12(int32_t x) {
    if (x >= 0) {
        int32_t e = exp_neg_q12(x);
        return (int32_t)(((int64_t)ONE * ONE) / (ONE + e));
    }
    int32_t e = exp_neg_q12(-x);
    return (int32_t)(((int64_t)ONE * e) / (ONE + e));
}

static void rmsnorm_q12(int32_t *o, const int32_t *x, const Q8Tensor *weight, uint32_t weight_row, int size) {
    uint64_t ss = 0;
    for (int i = 0; i < size; i++) ss += (uint64_t)((int64_t)x[i] * (int64_t)x[i]);
    ss /= (uint64_t)size;
    ss += 1;
    uint32_t root = isqrt64(ss);
    if (root == 0) root = 1;
    int32_t inv_q12 = (int32_t)(((uint64_t)ONE * ONE) / root);
    for (int i = 0; i < size; i++) {
        int32_t norm = (int32_t)(((int64_t)x[i] * inv_q12) >> Q);
        int32_t wr = q8_value_to_q12(weight, weight_row, (uint32_t)i);
        o[i] = (int32_t)(((int64_t)norm * wr) >> Q);
    }
}

static void softmax_q12(int32_t *x, int size) {
    int32_t max_val = x[0];
    int64_t sum = 0;
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    for (int i = 0; i < size; i++) {
        int32_t delta = max_val - x[i];
        x[i] = exp_neg_q12(delta);
        sum += x[i];
    }
    if (sum <= 0) {
        x[size - 1] = ONE;
        return;
    }
    for (int i = 0; i < size; i++) x[i] = (int32_t)(((int64_t)x[i] * ONE) / sum);
}

static int32_t float_bits_to_i32(uint32_t bits) {
    uint32_t sign = bits >> 31;
    int32_t exp = (int32_t)((bits >> 23) & 0xff) - 127;
    uint32_t mantissa = (bits & 0x7fffff) | 0x800000;
    int64_t value;
    if (((bits >> 23) & 0xff) == 0) return 0;
    if (exp >= 23) value = (int64_t)mantissa << (exp - 23);
    else if (exp >= 0) value = (int64_t)mantissa >> (23 - exp);
    else value = 0;
    return sign ? (int32_t)-value : (int32_t)value;
}

static Q8Tensor *find_tensor(Q8Model *model, const char *name) {
    for (uint32_t i = 0; i < model->tensor_count; i++) {
        if (strcmp(model->tensors[i].name, name) == 0) return &model->tensors[i];
    }
    die("missing tensor");
    return NULL;
}

static void load_q8_model(Q8Model *model, const char *path) {
    FILE *file = fopen(path, "rb");
    char magic[8];
    if (!file) die("cannot open q8 model");
    if (fread(magic, 1, 8, file) != 8 || memcmp(magic, "TS260Q8", 7) != 0) die("bad q8 model magic");

    model->config.dim = read_i32(file);
    model->config.hidden_dim = read_i32(file);
    model->config.n_layers = read_i32(file);
    model->config.n_heads = read_i32(file);
    model->config.n_kv_heads = read_i32(file);
    model->config.vocab_size = read_i32(file);
    if (model->config.vocab_size < 0) model->config.vocab_size = -model->config.vocab_size;
    model->config.max_seq_len = MAX_SEQ;
    (void)read_i32(file);

    model->tensor_count = read_u32(file);
    model->tensors = (Q8Tensor *)calloc(model->tensor_count, sizeof(Q8Tensor));
    if (!model->tensors) die("cannot allocate tensor table");

    for (uint32_t i = 0; i < model->tensor_count; i++) {
        uint16_t name_len = read_u16(file);
        if (name_len >= sizeof(model->tensors[i].name)) die("tensor name too long");
        if (fread(model->tensors[i].name, 1, name_len, file) != name_len) die("unexpected eof");
        model->tensors[i].name[name_len] = '\0';
        model->tensors[i].rows = read_u32(file);
        model->tensors[i].cols = read_u32(file);
        model->tensors[i].scale_q16 = (uint32_t *)malloc(model->tensors[i].rows * sizeof(uint32_t));
        model->tensors[i].data = (int8_t *)malloc(model->tensors[i].rows * model->tensors[i].cols);
        if (!model->tensors[i].scale_q16 || !model->tensors[i].data) die("cannot allocate tensor");
        for (uint32_t r = 0; r < model->tensors[i].rows; r++) model->tensors[i].scale_q16[r] = read_u32(file);
        if (fread(model->tensors[i].data, 1, model->tensors[i].rows * model->tensors[i].cols, file) != model->tensors[i].rows * model->tensors[i].cols) die("unexpected eof");
    }
    fclose(file);

    model->tok_embeddings = find_tensor(model, "tok_embeddings");
    model->rms_att_weight = find_tensor(model, "rms_att_weight");
    model->wq = find_tensor(model, "wq");
    model->wk = find_tensor(model, "wk");
    model->wv = find_tensor(model, "wv");
    model->wo = find_tensor(model, "wo");
    model->rms_ffn_weight = find_tensor(model, "rms_ffn_weight");
    model->w1 = find_tensor(model, "w1");
    model->w2 = find_tensor(model, "w2");
    model->w3 = find_tensor(model, "w3");
    model->rms_final_weight = find_tensor(model, "rms_final_weight");
    model->freq_cis_real = find_tensor(model, "freq_cis_real");
    model->freq_cis_imag = find_tensor(model, "freq_cis_imag");
    model->wcls = model->tok_embeddings;
}

static int load_tokenizer(Tokenizer *t, const char *path, int vocab_size) {
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    t->vocab_size = vocab_size;
    t->vocab = (char **)calloc((size_t)vocab_size, sizeof(char *));
    t->vocab_scores = (int32_t *)malloc((size_t)vocab_size * sizeof(int32_t));
    if (!t->vocab || !t->vocab_scores) return 0;
    t->max_token_length = read_i32(file);
    for (int i = 0; i < vocab_size; i++) {
        uint32_t score_bits = read_u32(file);
        int len = read_i32(file);
        t->vocab_scores[i] = float_bits_to_i32(score_bits);
        t->vocab[i] = (char *)malloc((size_t)len + 1);
        if (!t->vocab[i]) die("cannot allocate vocab token");
        if (fread(t->vocab[i], (size_t)len, 1, file) != 1) die("unexpected eof");
        t->vocab[i][len] = '\0';
    }
    fclose(file);
    return 1;
}

static int str_lookup(const char *str, Tokenizer *t) {
    for (int i = 0; i < t->vocab_size; i++) {
        if (strcmp(str, t->vocab[i]) == 0) return i;
    }
    return -1;
}

static int bpe_encode(const char *text, Tokenizer *t, int *tokens, int max_tokens) {
    int n_tokens = 0;
    const char *p = text;
    while (*p != '\0' && n_tokens < max_tokens) {
        char single[2] = {*p, '\0'};
        int id = str_lookup(single, t);
        if (id != -1) tokens[n_tokens++] = id;
        p++;
    }
    for (;;) {
        int32_t best_score = INT32_MIN;
        int best_id = -1;
        int best_idx = -1;
        for (int i = 0; i < n_tokens - 1; i++) {
            char merge[128];
            int len1 = (int)strlen(t->vocab[tokens[i]]);
            int len2 = (int)strlen(t->vocab[tokens[i + 1]]);
            if (len1 + len2 >= (int)sizeof(merge)) continue;
            strcpy(merge, t->vocab[tokens[i]]);
            strcat(merge, t->vocab[tokens[i + 1]]);
            int id = str_lookup(merge, t);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (int j = best_idx + 1; j < n_tokens - 1; j++) tokens[j] = tokens[j + 1];
        n_tokens--;
    }
    return n_tokens;
}

static int argmax_i32(const int32_t *v, int n) {
    int max_i = 0;
    int32_t max_v = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > max_v) {
            max_v = v[i];
            max_i = i;
        }
    }
    return max_i;
}

static int32_t *forward_q8(Q8Model *model, int token, int pos) {
    Config *p = &model->config;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    copy_q8_row_to_q12(s_x, model->tok_embeddings, (uint32_t)token, (uint32_t)dim);
    for (int l = 0; l < p->n_layers; l++) {
        rmsnorm_q12(s_xb, s_x, model->rms_att_weight, (uint32_t)l, dim);
        matmul_q8(s_q, s_xb, model->wq, (uint32_t)(l * dim), dim, dim);
        matmul_q8(s_k, s_xb, model->wk, (uint32_t)(l * kv_dim), dim, kv_dim);
        matmul_q8(s_v, s_xb, model->wv, (uint32_t)(l * kv_dim), dim, kv_dim);

        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            int32_t freq = q8_value_to_q12(model->freq_cis_real, (uint32_t)pos, (uint32_t)(head_dim / 2));
            int32_t fci = q8_value_to_q12(model->freq_cis_imag, (uint32_t)pos, (uint32_t)(head_dim / 2));
            int32_t v0 = s_q[i];
            int32_t v1 = s_q[i + 1];
            s_q[i] = (int32_t)((((int64_t)v0 * freq) - ((int64_t)v1 * fci)) >> Q);
            s_q[i + 1] = (int32_t)((((int64_t)v0 * fci) + ((int64_t)v1 * freq)) >> Q);
            if (i < kv_dim) {
                v0 = s_k[i];
                v1 = s_k[i + 1];
                s_k[i] = (int32_t)((((int64_t)v0 * freq) - ((int64_t)v1 * fci)) >> Q);
                s_k[i + 1] = (int32_t)((((int64_t)v0 * fci) + ((int64_t)v1 * freq)) >> Q);
            }
        }

        int loff = l * p->max_seq_len * kv_dim;
        memcpy(s_key_cache + loff + pos * kv_dim, s_k, (size_t)kv_dim * sizeof(int32_t));
        memcpy(s_value_cache + loff + pos * kv_dim, s_v, (size_t)kv_dim * sizeof(int32_t));

        for (int h = 0; h < p->n_heads; h++) {
            int32_t *q_head = s_q + h * head_size;
            int32_t *att_head = s_att + h * p->max_seq_len;
            for (int t = 0; t <= pos; t++) {
                int32_t *k_head = s_key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                int64_t score = 0;
                for (int i = 0; i < head_size; i++) score += (int64_t)q_head[i] * (int64_t)k_head[i];
                /* Q24 dot scaled by 1/sqrt(8) ~= 1448 / 4096, returned as Q12. */
                att_head[t] = (int32_t)((score * 1448) >> 24);
            }
            softmax_q12(att_head, pos + 1);
            int32_t *xb_head = s_xb + h * head_size;
            memset(xb_head, 0, (size_t)head_size * sizeof(int32_t));
            for (int t = 0; t <= pos; t++) {
                int32_t *v_head = s_value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                int32_t a = att_head[t];
                for (int i = 0; i < head_size; i++) xb_head[i] += (int32_t)(((int64_t)a * v_head[i]) >> Q);
            }
        }

        matmul_q8(s_xb2, s_xb, model->wo, (uint32_t)(l * dim), dim, dim);
        for (int i = 0; i < dim; i++) s_x[i] += s_xb2[i];
        rmsnorm_q12(s_xb, s_x, model->rms_ffn_weight, (uint32_t)l, dim);
        matmul_q8(s_hb, s_xb, model->w1, (uint32_t)(l * hidden_dim), dim, hidden_dim);
        matmul_q8(s_hb2, s_xb, model->w3, (uint32_t)(l * hidden_dim), dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            int32_t gate = sigmoid_q12(s_hb[i]);
            int32_t val = (int32_t)(((int64_t)s_hb[i] * gate) >> Q);
            s_hb[i] = (int32_t)(((int64_t)val * s_hb2[i]) >> Q);
        }
        matmul_q8(s_xb, s_hb, model->w2, (uint32_t)(l * dim), hidden_dim, dim);
        for (int i = 0; i < dim; i++) s_x[i] += s_xb[i];
    }

    rmsnorm_q12(s_x, s_x, model->rms_final_weight, 0, dim);
    matmul_q8(s_logits, s_x, model->wcls, 0, dim, p->vocab_size);
    return s_logits;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL_Q8 TOKENIZER [PROMPT] [STEPS]\n", argv[0]);
        return 2;
    }

    const char *prompt = argc > 3 ? argv[3] : "";
    int steps = argc > 4 ? atoi(argv[4]) : 64;
    if (steps < 1 || steps > MAX_SEQ) die("steps must be 1..256");

    Q8Model model;
    Tokenizer tokenizer;
    int prompt_tokens[64];
    memset(&model, 0, sizeof(model));
    memset(s_key_cache, 0, sizeof(s_key_cache));
    memset(s_value_cache, 0, sizeof(s_value_cache));
    memset(s_att, 0, sizeof(s_att));
    memset(s_logits, 0, sizeof(s_logits));

    load_q8_model(&model, argv[1]);
    if (!load_tokenizer(&tokenizer, argv[2], model.config.vocab_size)) die("cannot load tokenizer");

    int n_prompt_tokens = bpe_encode(prompt, &tokenizer, prompt_tokens, 64);
    int token = 1;

    printf("%s", prompt);
    for (int pos = 0; pos < steps; pos++) {
        int32_t *logits = forward_q8(&model, token, pos);
        int next = pos < n_prompt_tokens ? prompt_tokens[pos] : argmax_i32(logits, model.config.vocab_size);
        if (pos >= n_prompt_tokens) {
            printf("%s", tokenizer.vocab[next]);
            fflush(stdout);
        }
        token = next;
    }
    printf("\n");
    return 0;
}
