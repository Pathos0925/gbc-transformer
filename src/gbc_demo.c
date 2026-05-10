#include <gb/gb.h>
#include <gbdk/console.h>
#include <string.h>

#include "gbc_q8_chunks.h"
#include "gbc_q8_runtime.h"
#include "gbc_tokenizer.h"
#include "gbc_vocab.h"

void putchar(char c) OLDCALL REENTRANT;

#define PROMPT_MAX 36
#define KEY_ROWS 4
#define KEY_COLS 10
#define NAV_ROWS 5
#define CMD_DELETE 0
#define CMD_ENTER 1
#define OUTPUT_MAX 80

static const char keys[KEY_ROWS][KEY_COLS + 1] = {
    "abcdefghij",
    "klmnopqrst",
    "uvwxyz .,-",
    "0123456789",
};

static UINT8 progress_phase = 0;
static UINT8 progress_step = 0;
static UINT8 progress_total = 0;

static void wait_frames(UINT8 frames) {
    while (frames--) wait_vbl_done();
}

static void print_text(const char *text) {
    while (*text) putchar(*text++);
}

static void print_small(UINT8 value) {
    if (value >= 10) {
        putchar('1');
        value -= 10;
    }
    putchar((char)('0' + value));
}

static void clear_line(UINT8 y) {
    gotoxy(0, y);
    print_text("                    ");
}

static void redraw_output(const char *text) {
    UINT8 line = 13;
    UINT8 col = 0;
    for (UINT8 y = 13; y < 17; y++) clear_line(y);
    gotoxy(0, line);
    for (UINT8 i = 0; text[i] && line < 17; i++) {
        if (col == 20) {
            line++;
            col = 0;
            if (line >= 17) break;
            gotoxy(0, line);
        }
        putchar(text[i]);
        col++;
    }
}

void gbc_q8_progress(UINT8 layer, UINT8 stage) {
    gotoxy(0, 10);
    putchar(progress_phase == 1 ? 'P' : 'G');
    putchar(' ');
    print_small((UINT8)(progress_step + 1));
    putchar('/');
    print_small(progress_total);
    print_text(" L");
    if (layer < 5) {
        print_small((UINT8)(layer + 1));
        putchar(' ');
        putchar((stage & 1) ? '*' : '.');
        print_text("        ");
    } else {
        print_text("final      ");
    }
}

static UINT8 wait_key_edge(void) {
    static UINT8 last = 0;
    UINT8 keys_now;
    UINT8 edge;
    do {
        keys_now = joypad();
        edge = keys_now & (UINT8)~last;
        last = keys_now;
        wait_vbl_done();
    } while (!edge);
    return edge;
}

static void header(void) {
    gotoxy(0, 1);
    print_text("TINYSTORIES Q8  GBC");
    gotoxy(0, 2);
    print_text("--------------------");
}

static void draw_prompt(const char *prompt, UINT8 len) {
    gotoxy(0, 4);
    print_text("Prompt:             ");
    gotoxy(0, 5);
    print_text("                    ");
    gotoxy(0, 6);
    print_text("                    ");
    gotoxy(0, 5);
    for (UINT8 i = 0; i < len; i++) {
        if (i == 20) gotoxy(0, 6);
        putchar(prompt[i]);
    }
}

static void draw_keyboard(UINT8 cx, UINT8 cy) {
    gotoxy(0, 8);
    print_text("Key: ");
    if (cy < KEY_ROWS) {
        putchar(keys[cy][cx]);
        print_text("              ");
    } else if (cx == CMD_DELETE) {
        print_text("delete        ");
    } else {
        print_text("enter         ");
    }
    for (UINT8 y = 0; y < KEY_ROWS; y++) {
        gotoxy(0, (UINT8)(10 + y));
        for (UINT8 x = 0; x < KEY_COLS; x++) {
            char key = keys[y][x];
            if (x == cx && y == cy && key >= 'a' && key <= 'z') {
                key = (char)(key - 32);
            }
            putchar(key);
            putchar(' ');
        }
    }
    gotoxy(0, 15);
    if (cy == KEY_ROWS && cx == CMD_DELETE) {
        print_text("DELETE    enter    ");
    } else if (cy == KEY_ROWS) {
        print_text("delete    ENTER    ");
    } else {
        print_text("delete    enter    ");
    }
    gotoxy(0, 16);
    print_text("A select B delete  ");
}

static void prompt_ui(char *prompt, UINT8 *len_out) {
    UINT8 cx = 0;
    UINT8 cy = 0;
    UINT8 len = 0;
    prompt[0] = 0;

    for (;;) {
        cls();
        header();
        draw_prompt(prompt, len);
        draw_keyboard(cx, cy);

        UINT8 key = wait_key_edge();
        if ((key & J_LEFT) && cx > 0) cx--;
        if ((key & J_RIGHT) && ((cy < KEY_ROWS && cx + 1 < KEY_COLS) || (cy == KEY_ROWS && cx < CMD_ENTER))) cx++;
        if ((key & J_UP) && cy > 0) cy--;
        if ((key & J_DOWN) && cy + 1 < NAV_ROWS) {
            cy++;
            if (cy == KEY_ROWS && cx > CMD_ENTER) cx = CMD_ENTER;
        }
        if ((key & J_A) && cy < KEY_ROWS && len < PROMPT_MAX) {
            prompt[len++] = keys[cy][cx];
            prompt[len] = 0;
        } else if ((key & J_A) && cy == KEY_ROWS && cx == CMD_DELETE && len > 0) {
            prompt[--len] = 0;
        } else if ((key & J_A) && cy == KEY_ROWS && cx == CMD_ENTER) {
            if (len == 0) {
                strcpy(prompt, "once upon a time there was a");
                len = (UINT8)strlen(prompt);
            }
            *len_out = len;
            return;
        }
        if ((key & J_B) && len > 0) {
            prompt[--len] = 0;
        }
    }
}

void main(void) {
    char prompt[PROMPT_MAX + 1];
    UINT16 prompt_tokens[GBC_MAX_PROMPT_TOKENS];
    UINT8 prompt_len;
    UINT8 n_prompt_tokens;
    UINT8 prefill_total;
    char generated[OUTPUT_MAX + 1];
    UINT8 generated_len;
    char token_text[GBC_VOCAB_MAX_TOKEN_LENGTH + 1];
    gbc_q8_model_t model;
    UINT8 model_ok;

    DISPLAY_ON;
    cls();
    header();
    print_text("\nLoading model...");
    model_ok = gbc_q8_init(&model);
    print_text(model_ok ? "\nModel OK" : "\nModel FAIL");
    wait_frames(60);

    for (;;) {
        prompt_ui(prompt, &prompt_len);

        cls();
        header();
        if (!model_ok) {
            print_text("Model parse FAIL\n\n");
        }

        cls();
        header();
        n_prompt_tokens = gbc_tokenize_prompt(prompt, prompt_tokens, GBC_MAX_PROMPT_TOKENS);
        prefill_total = n_prompt_tokens;
        if (prefill_total > (GBC_Q8_MAX_CONTEXT - 1)) prefill_total = (GBC_Q8_MAX_CONTEXT - 1);
        print_text("\nPrompt tokenized\n");
        if (model_ok) {
            UINT16 token = 1;
            UINT8 pos = 0;
            gbc_q8_reset();

            while (pos < prefill_total) {
                progress_phase = 1;
                progress_step = pos;
                progress_total = prefill_total;
                clear_line(10);
                clear_line(11);
                clear_line(12);
                (void)gbc_q8_forward_argmax(&model, token, pos);
                token = prompt_tokens[pos];
                pos++;
            }

            clear_line(10);
            clear_line(11);
            clear_line(12);
            gotoxy(0, 9);
            print_text("Out:");
            generated_len = 0;
            generated[0] = 0;
            redraw_output(generated);
            while (pos < GBC_Q8_MAX_CONTEXT) {
                progress_phase = 2;
                progress_step = (UINT8)(pos - prefill_total);
                progress_total = (UINT8)(GBC_Q8_MAX_CONTEXT - prefill_total);
                token = gbc_q8_forward_argmax(&model, token, pos);
                {
                    UINT8 token_len = gbc_vocab_copy_token(token, token_text);
                    for (UINT8 i = 0; i < token_len && generated_len < OUTPUT_MAX; i++) {
                        generated[generated_len++] = token_text[i];
                    }
                    generated[generated_len] = 0;
                    redraw_output(generated);
                }
                wait_vbl_done();
                pos++;
            }
        } else {
            print_text("\nNo model.");
        }
        print_text("\n\nSTART: new prompt");
        while (!(wait_key_edge() & J_START)) {
        }
    }
}
