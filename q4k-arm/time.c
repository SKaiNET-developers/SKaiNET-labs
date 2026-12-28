/* Q4_K on one thread, old against new, GGUF file order. Alternates the two and takes the median. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "skainet_row_threads.h"
typedef void mm(const float*, int32_t, const uint8_t*, int32_t, int32_t, int32_t, float*, int32_t);
mm old_rm, new_rm;
void skainet_run_rows(skainet_row_range_fn fn, void* ctx, int32_t n) { fn(ctx, 0, n); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmp(const void* a, const void* b) { double x = *(const double*) a, y = *(const double*) b; return (x > y) - (x < y); }
int main(int c, char** v) {
    const double secs = c > 1 ? atof(v[1]) : 0.05; int bad = 0;
    const int K[2] = { 2048, 4096 }, R[2] = { 256, 8192 };   /* 0.3 MB: in cache; 19 MB: like a layer */
    for (int s = 0; s < 2; ++s) {
        const int k = K[s], n = R[s]; const size_t nb = (size_t) k / 256 * n;
        uint8_t* w = malloc(nb * 144); float *x = malloc(4 * k), *y[2] = { malloc(4 * n), malloc(4 * n) };
        for (size_t i = 0; i < nb * 144; ++i) w[i] = rand() >> 7;
        for (size_t b = 0; b < nb; ++b) { w[b * 144 + 1] &= 0xBF; w[b * 144 + 3] &= 0xBF; }
        for (int i = 0; i < k; ++i) x[i] = (float) rand() / RAND_MAX - 0.5f;
        mm* f[2] = { old_rm, new_rm }; double r[2][41]; int reps = 1;
        for (;; reps *= 2) { double t = now(); for (int i = 0; i < reps; ++i) f[0](x, 0, w, 0, k, n, y[0], 0); if (now() - t > secs) break; }
        for (int t = 0; t < 41; ++t) for (int j = 0; j < 2; ++j) { const int m = (t + j) & 1; double a = now();
            for (int i = 0; i < reps; ++i) f[m](x, 0, w, 0, k, n, y[m], 0);
            r[m][t] = (double) k * n * reps / (now() - a) * 1e-9; }
        bad |= memcmp(y[0], y[1], 4 * n) != 0;
        for (int m = 0; m < 2; ++m) qsort(r[m], 41, sizeof(double), cmp);
        printf("%d x %d: old %.2f, new %.2f billion weights/s, factor %.3f (quartiles old %.2f-%.2f, new %.2f-%.2f), same bits: %s\n", k, n,
               r[0][20], r[1][20], r[1][20] / r[0][20], r[0][10], r[0][30], r[1][10], r[1][30], memcmp(y[0], y[1], 4 * n) ? "NO" : "yes");
        free(w); free(x); free(y[0]); free(y[1]);
    }
    return bad;
}
