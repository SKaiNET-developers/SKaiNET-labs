/*
 * One token's worth of matrix products of Qwen3-1.7B: every attention and MLP matrix of 28 layers,
 * once as fq3, once as fq4 and once as Q4_K through SKaiNET's own kernel. Weights are random, since neither
 * kernel's speed depends on their values, and larger than any cache, so reading memory counts.
 */
#define _POSIX_C_SOURCE 200809L
#include "fitq_kernels.h"
#include "skainet_kernels.h"
#include "skainet_row_threads.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LAYERS 28
static const int32_t SHAPES[7][2] = { { 2048, 2048 }, { 1024, 2048 }, { 1024, 2048 }, { 2048, 2048 }, { 6144, 2048 }, { 6144, 2048 }, { 2048, 6144 } };
static uint64_t seed = 88172645463325252ull;
static uint32_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (uint32_t)(seed >> 16); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

typedef struct { const fitq_kernel *k; const fitq_weight *w; const fitq_activation *a; float *y; } job;
static void work(void *p, int32_t from, int32_t to) { const job *j = p; j->k->rows(j->w, j->a, j->y, from / 16, to / 16); }

int main(int argc, char **argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 7;
    size_t weights = 0;
    for (int i = 0; i < 7; i++) weights += (size_t)SHAPES[i][0] * SHAPES[i][1];
    weights *= LAYERS;
    const size_t fitq_bytes = weights / 2, q4k_bytes = weights / 256 * 144;
    uint32_t *fitq = aligned_alloc(64, fitq_bytes);
    uint8_t *q4k = aligned_alloc(64, (q4k_bytes + 63) / 64 * 64);
    if (!fitq || !q4k) { fprintf(stderr, "not enough memory\n"); return 1; }
    for (size_t i = 0; i < fitq_bytes / 4; i++) fitq[i] = rnd();
    for (size_t i = 0; i < q4k_bytes / 4; i++) ((uint32_t *)q4k)[i] = rnd();
    for (size_t i = 0; i < q4k_bytes; i += 144) { q4k[i] = q4k[i + 2] = 0; q4k[i + 1] = q4k[i + 3] = 0x14; } /* scales of about 0.001 */

    static float x[6144], y[6144], scales[6144], rotated[6144], block_scales[384];
    static uint32_t signs[192];
    static int8_t values[6144];
    static int32_t sums[384];
    for (int i = 0; i < 6144; i++) { x[i] = (float)(rnd() % 2001) / 1000.0f - 1.0f; scales[i] = 0.01f; }
    for (int i = 0; i < 192; i++) signs[i] = rnd();
    fitq_activation a = { rotated, values, block_scales, sums };

    const char *names[] = { "avx512vnni", "avx2", "neon", "scalar" };
    const fitq_kernel *kernels[6];
    int n = 0;
    for (int bits = 3; bits <= 4; bits++) {
        const int first = n;
        for (int i = 0; i < 4; i++) {
            const fitq_kernel *k = fitq_select(bits, names[i]);
            if (k && (i < 3 || n == first)) kernels[n++] = k; /* the scalar kernel only where there is no other */
        }
    }
    double *times = malloc(sizeof(double) * (size_t)(n + 1) * (size_t)rounds);
    float sink = 0;
    for (int round = -1; round < rounds; round++) { /* the first round only warms up */
        for (int c = 0; c <= n; c++) {
            const double start = now();
            size_t at = 0;
            for (int l = 0; l < LAYERS; l++) for (int i = 0; i < 7; i++) {
                const int32_t rows = SHAPES[i][0], cols = SHAPES[i][1];
                if (c == n) {
                    skainet_q4k_matmul_rm(x, 0, q4k + at / 256 * 144, 0, cols, rows, y, 0);
                } else {
                    const int32_t bits = kernels[c]->bits;
                    const fitq_weight w = { fitq + at / 32 * (size_t)bits, scales, signs, signs, bits, rows, cols, 128, 128, 128, 0.12f };
                    kernels[c]->prepare(&w, x, &a);
                    job j = { kernels[c], &w, &a, y };
                    skainet_run_rows(work, &j, rows);
                    kernels[c]->finish(&w, y);
                }
                sink += y[7];
                at += (size_t)rows * (size_t)cols;
            }
            if (round >= 0) times[c * rounds + round] = now() - start;
        }
    }
    for (int c = 0; c <= n; c++) qsort(times + c * rounds, (size_t)rounds, sizeof(double), cmp);
    const double base = times[n * rounds + rounds / 2];
    printf("  %-18s %9s %9s %12s %10s\n", "kernel", "median ms", "best ms", "Gweights/s", "vs Q4_K");
    for (int c = 0; c <= n; c++) {
        const double median = times[c * rounds + rounds / 2];
        char name[32];
        if (c == n) snprintf(name, sizeof name, "Q4_K (SKaiNET)");
        else snprintf(name, sizeof name, "fq%d %s", (int)kernels[c]->bits, kernels[c]->name);
        printf("  %-18s %9.1f %9.1f %12.2f %9.0f%%\n", name, median * 1e3, times[c * rounds] * 1e3, (double)weights / median / 1e9, 100 * base / median);
    }
    if (isnan(sink)) printf("unexpected NaN\n");
    return 0;
}
