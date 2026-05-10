#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int max_seq_len;
} Config;

typedef struct {
    float *token_embedding_table;
    float *rms_att_weight;
    float *rms_ffn_weight;
    float *wq;
    float *wk;
    float *wv;
    float *wo;
    float *w1;
    float *w2;
    float *w3;
    float *rms_final_weight;
    float *freq_cis_real;
    float *freq_cis_imag;
    float *wcls;
} TransformerWeights;

typedef struct {
    char **vocab;
    float *vocab_scores;
    int vocab_size;
    int max_token_length;
} Tokenizer;

static float s_x[64], s_xb[64], s_xb2[64], s_hb[172], s_hb2[172];
static float s_q[64], s_k[64], s_v[64];
static float s_att[8 * 256];
static float s_logits[512];
static float s_key_cache[5 * 256 * 64];
static float s_value_cache[5 * 256 * 64];

static void die(const char *message) {
    fprintf(stderr, "error: %s\n", message);
    exit(1);
}

static void rmsnorm(float *o, float *x, float *weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

static void softmax(float *x, int size) {
    float max_val = x[0];
    float sum = 0.0f;
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

static void matmul(float *xout, float *x, float *w, int n, int d) {
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) val += w[i * n + j] * x[j];
        xout[i] = val;
    }
}

static void checkpoint_init_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    w->token_embedding_table = ptr;
    ptr += p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += p->n_layers * p->dim;
    w->wq = ptr;
    ptr += p->n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += p->n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += p->n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += p->n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += p->n_layers * p->dim;
    w->w1 = ptr;
    ptr += p->n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += p->n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += p->n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    w->freq_cis_real = ptr;
    ptr += p->max_seq_len * head_size / 2;
    w->freq_cis_imag = ptr;
    ptr += p->max_seq_len * head_size / 2;
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

static float *forward(Config *p, TransformerWeights *w, int token, int pos) {
    float *content_row = w->token_embedding_table + token * p->dim;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    memcpy(s_x, content_row, dim * sizeof(float));
    for (int l = 0; l < p->n_layers; l++) {
        rmsnorm(s_xb, s_x, w->rms_att_weight + l * dim, dim);
        matmul(s_q, s_xb, w->wq + l * dim * dim, dim, dim);
        matmul(s_k, s_xb, w->wk + l * dim * kv_dim, dim, kv_dim);
        matmul(s_v, s_xb, w->wv + l * dim * kv_dim, dim, kv_dim);

        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = w->freq_cis_real[pos * head_size / 2 + head_dim / 2];
            float fci = w->freq_cis_imag[pos * head_size / 2 + head_dim / 2];
            float v0 = s_q[i];
            float v1 = s_q[i + 1];
            s_q[i] = v0 * freq - v1 * fci;
            s_q[i + 1] = v0 * fci + v1 * freq;
            if (i < kv_dim) {
                v0 = s_k[i];
                v1 = s_k[i + 1];
                s_k[i] = v0 * freq - v1 * fci;
                s_k[i + 1] = v0 * fci + v1 * freq;
            }
        }

        int loff = l * p->max_seq_len * kv_dim;
        memcpy(s_key_cache + loff + pos * kv_dim, s_k, kv_dim * sizeof(float));
        memcpy(s_value_cache + loff + pos * kv_dim, s_v, kv_dim * sizeof(float));

        for (int h = 0; h < p->n_heads; h++) {
            float *q_head = s_q + h * head_size;
            float *att_head = s_att + h * p->max_seq_len;
            for (int t = 0; t <= pos; t++) {
                float *k_head = s_key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q_head[i] * k_head[i];
                att_head[t] = score / sqrtf((float)head_size);
            }
            softmax(att_head, pos + 1);
            float *xb_head = s_xb + h * head_size;
            memset(xb_head, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *v_head = s_value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float a = att_head[t];
                for (int i = 0; i < head_size; i++) xb_head[i] += a * v_head[i];
            }
        }

        matmul(s_xb2, s_xb, w->wo + l * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) s_x[i] += s_xb2[i];
        rmsnorm(s_xb, s_x, w->rms_ffn_weight + l * dim, dim);
        matmul(s_hb, s_xb, w->w1 + l * dim * hidden_dim, dim, hidden_dim);
        matmul(s_hb2, s_xb, w->w3 + l * dim * hidden_dim, dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s_hb[i];
            val *= 1.0f / (1.0f + expf(-val));
            s_hb[i] = val * s_hb2[i];
        }
        matmul(s_xb, s_hb, w->w2 + l * hidden_dim * dim, hidden_dim, dim);
        for (int i = 0; i < dim; i++) s_x[i] += s_xb[i];
    }
    rmsnorm(s_x, s_x, w->rms_final_weight, dim);
    matmul(s_logits, s_x, w->wcls, dim, p->vocab_size);
    return s_logits;
}

static int load_tokenizer(Tokenizer *t, const char *path, int vocab_size) {
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    t->vocab_size = vocab_size;
    t->vocab = (char **)calloc((size_t)vocab_size, sizeof(char *));
    t->vocab_scores = (float *)malloc((size_t)vocab_size * sizeof(float));
    if (!t->vocab || !t->vocab_scores) return 0;
    fread(&t->max_token_length, sizeof(int), 1, file);
    for (int i = 0; i < vocab_size; i++) {
        int len = 0;
        fread(&t->vocab_scores[i], sizeof(float), 1, file);
        fread(&len, sizeof(int), 1, file);
        t->vocab[i] = (char *)malloc((size_t)len + 1);
        fread(t->vocab[i], (size_t)len, 1, file);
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
        float best_score = -1e10f;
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

static int sample_token(float *probabilities, int n) {
    float r = (float)rand() / (float)RAND_MAX;
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (r < cdf) return i;
    }
    return n - 1;
}

static int argmax(float *v, int n) {
    int max_i = 0;
    float max_v = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > max_v) {
            max_v = v[i];
            max_i = i;
        }
    }
    return max_i;
}

static float *read_checkpoint(const char *path, Config *config, Config *orig_config, int *shared_weights) {
    FILE *file = fopen(path, "rb");
    if (!file) die("cannot open checkpoint");
    if (fread(config, sizeof(Config), 1, file) != 1) die("cannot read checkpoint config");
    *orig_config = *config;
    *shared_weights = config->vocab_size > 0;
    if (config->vocab_size < 0) config->vocab_size = -config->vocab_size;
    if (orig_config->vocab_size < 0) orig_config->vocab_size = -orig_config->vocab_size;
    config->max_seq_len = 256;

    fseek(file, 0, SEEK_END);
    long file_size = ftell(file);
    fseek(file, sizeof(Config), SEEK_SET);
    long weights_size = file_size - (long)sizeof(Config);
    float *data = (float *)malloc((size_t)weights_size);
    if (!data) die("cannot allocate weights");
    if (fread(data, 1, (size_t)weights_size, file) != (size_t)weights_size) die("cannot read weights");
    fclose(file);
    return data;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL TOKENIZER [PROMPT] [STEPS] [greedy]\n", argv[0]);
        return 2;
    }

    const char *prompt = argc > 3 ? argv[3] : "";
    int steps = argc > 4 ? atoi(argv[4]) : 64;
    int greedy = argc > 5 && strcmp(argv[5], "greedy") == 0;
    if (steps < 1 || steps > 256) die("steps must be 1..256");

    Config config;
    Config orig_config;
    TransformerWeights weights;
    Tokenizer tokenizer;
    int shared_weights = 0;
    int prompt_tokens[64];

    memset(s_key_cache, 0, sizeof(s_key_cache));
    memset(s_value_cache, 0, sizeof(s_value_cache));
    memset(s_att, 0, sizeof(s_att));
    memset(s_logits, 0, sizeof(s_logits));

    float *data = read_checkpoint(argv[1], &config, &orig_config, &shared_weights);
    checkpoint_init_weights(&weights, &orig_config, data, shared_weights);
    if (!load_tokenizer(&tokenizer, argv[2], config.vocab_size)) die("cannot load tokenizer");

    int n_prompt_tokens = bpe_encode(prompt, &tokenizer, prompt_tokens, 64);
    int token = 1;
    float temperature = 0.9f;
    srand(1);

    printf("%s", prompt);
    for (int pos = 0; pos < steps; pos++) {
        float *logits = forward(&config, &weights, token, pos);
        int next;
        if (pos < n_prompt_tokens) {
            next = prompt_tokens[pos];
        } else {
            if (greedy) {
                next = argmax(logits, config.vocab_size);
            } else {
                for (int q = 0; q < config.vocab_size; q++) logits[q] /= temperature;
                softmax(logits, config.vocab_size);
                next = sample_token(logits, config.vocab_size);
            }
            printf("%s", tokenizer.vocab[next]);
            fflush(stdout);
        }
        token = next;
    }
    printf("\n");
    return 0;
}
