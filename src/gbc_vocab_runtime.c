#include <gb/gb.h>
#include <stdio.h>

#include "gbc_vocab.h"

static uint16_t vocab_offset(uint16_t token) {
    uint8_t old_bank = CURRENT_BANK;
    uint16_t off;
    SWITCH_ROM_MBC5(BANK(gbc_vocab_offsets));
    off = gbc_vocab_offsets[token << 1] | ((uint16_t)gbc_vocab_offsets[(token << 1) + 1] << 8);
    SWITCH_ROM_MBC5(old_bank);
    return off;
}

uint8_t gbc_vocab_token_len(uint16_t token) {
    uint8_t old_bank = CURRENT_BANK;
    uint8_t len;
    SWITCH_ROM_MBC5(BANK(gbc_vocab_lengths));
    len = gbc_vocab_lengths[token];
    SWITCH_ROM_MBC5(old_bank);
    return len;
}

int16_t gbc_vocab_token_score(uint16_t token) {
    uint8_t old_bank = CURRENT_BANK;
    int16_t score;
    SWITCH_ROM_MBC5(BANK(gbc_vocab_scores));
    score = gbc_vocab_scores[token];
    SWITCH_ROM_MBC5(old_bank);
    return score;
}

uint8_t gbc_vocab_copy_token(uint16_t token, char *out) {
    uint8_t old_bank = CURRENT_BANK;
    uint16_t off = vocab_offset(token);
    uint8_t len = gbc_vocab_token_len(token);
    SWITCH_ROM_MBC5(BANK(gbc_vocab_blob));
    for (uint8_t i = 0; i < len; i++) out[i] = (char)gbc_vocab_blob[off + i];
    out[len] = 0;
    SWITCH_ROM_MBC5(old_bank);
    return len;
}

void gbc_vocab_print_token(uint16_t token) {
    uint8_t old_bank = CURRENT_BANK;
    uint16_t off = vocab_offset(token);
    uint8_t len = gbc_vocab_token_len(token);
    SWITCH_ROM_MBC5(BANK(gbc_vocab_blob));
    for (uint8_t i = 0; i < len; i++) putchar(gbc_vocab_blob[off + i]);
    SWITCH_ROM_MBC5(old_bank);
}

int16_t gbc_vocab_lookup(const char *text, uint8_t len) {
    char token_buf[8];
    for (uint16_t token = 0; token < GBC_VOCAB_SIZE; token++) {
        uint8_t token_len = gbc_vocab_copy_token(token, token_buf);
        if (token_len == len) {
            uint8_t same = 1;
            for (uint8_t i = 0; i < len; i++) {
                if (token_buf[i] != text[i]) {
                    same = 0;
                    break;
                }
            }
            if (same) return (int16_t)token;
        }
    }
    return -1;
}
