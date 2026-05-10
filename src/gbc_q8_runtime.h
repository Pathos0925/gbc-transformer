#ifndef GBC_Q8_RUNTIME_H
#define GBC_Q8_RUNTIME_H

#include <stdint.h>

#define GBC_Q8_TENSOR_COUNT 13
#define GBC_Q8_MAX_CONTEXT 16

typedef struct {
    uint32_t scale_offset;
    uint32_t data_offset;
    uint16_t rows;
    uint16_t cols;
} gbc_q8_tensor_t;

typedef struct {
    gbc_q8_tensor_t tok_embeddings;
    gbc_q8_tensor_t rms_att_weight;
    gbc_q8_tensor_t wq;
    gbc_q8_tensor_t wk;
    gbc_q8_tensor_t wv;
    gbc_q8_tensor_t wo;
    gbc_q8_tensor_t rms_ffn_weight;
    gbc_q8_tensor_t w1;
    gbc_q8_tensor_t w2;
    gbc_q8_tensor_t w3;
    gbc_q8_tensor_t rms_final_weight;
    gbc_q8_tensor_t freq_cis_real;
    gbc_q8_tensor_t freq_cis_imag;
} gbc_q8_model_t;

uint8_t gbc_q8_init(gbc_q8_model_t *model);
uint8_t gbc_q8_read_u8(uint32_t offset);
uint32_t gbc_q8_read_u32(uint32_t offset);
int16_t gbc_q8_value_q12(const gbc_q8_tensor_t *tensor, uint16_t row, uint16_t col);
void gbc_q8_reset(void);
uint16_t gbc_q8_forward_argmax(const gbc_q8_model_t *model, uint16_t token, uint8_t pos);
void gbc_q8_progress(uint8_t layer, uint8_t stage);

#endif
