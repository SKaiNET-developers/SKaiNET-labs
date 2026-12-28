/* Runs one case file through every kernel this CPU has. Used by test.py, which writes the case and judges the output. */
#include "fitq_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *take(FILE *f, size_t bytes) {
    void *p = malloc(bytes + 64);
    if (!p || fread(p, 1, bytes, f) != bytes) { fprintf(stderr, "short case file\n"); exit(2); }
    return p;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
    if (!in || !out) return 2;
    int32_t *h = take(in, 8 * 4); /* rows, cols, rot_in, rot_out, a8_block, batch, the bits of unit, bits per weight */
    fitq_weight w = { .bits = h[7], .rows = h[0], .cols = h[1], .rot_in = h[2], .rot_out = h[3], .a8_block = h[4] };
    memcpy(&w.unit, h + 6, 4);
    const size_t rows = (size_t)w.rows, cols = (size_t)w.cols, blocks = cols / (size_t)w.a8_block;
    w.streams = take(in, rows * cols / 8 * (size_t)w.bits);
    w.row_scales = take(in, rows * 4);
    w.sign_in = take(in, (cols + 31) / 32 * 4);
    w.out_signs = take(in, (rows + 31) / 32 * 4);
    const float *x = take(in, cols * 4 * (size_t)h[5]);
    fitq_activation a = { malloc(cols * 4), malloc(cols), malloc(blocks * 4), malloc(blocks * 4) };
    int32_t *dots = malloc(rows * blocks * 4);
    float *y = malloc(rows * 4);
    const char *names[] = { "scalar", "avx2", "avx512vnni", "neon" };
    for (int i = 0; i < 4; i++) {
        const fitq_kernel *k = fitq_select(w.bits, names[i]);
        if (!k) continue;
        printf("%s\n", k->name);
        for (int m = 0; m < h[5]; m++) {
            k->prepare(&w, x + cols * (size_t)m, &a);
            k->block_dots(&w, &a, dots);
            fwrite(a.values, 1, cols, out);
            fwrite(a.scales, 4, blocks, out);
            fwrite(a.sums, 4, blocks, out);
            fwrite(dots, 4, rows * blocks, out);
            k->rows(&w, &a, y, 0, w.rows / 16);
            fwrite(y, 4, rows, out);
            if (fitq_matmul(k, &w, x + cols * (size_t)m, y)) return 3;
            fwrite(y, 4, rows, out);
        }
    }
    return fclose(out) ? 2 : 0;
}
