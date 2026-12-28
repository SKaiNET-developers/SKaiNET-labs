/* fq3 and fq4 (FITQ 2.0, 3 and 4 bits per weight) matrix-vector products with INT8 activations. MIT, see ../LICENSE. */
#ifndef FITQ_KERNELS_H
#define FITQ_KERNELS_H
#include <stdint.h>

/* One `packed` weight, [rows, cols]. Everything is borrowed: the parts can point into a mapped file. */
typedef struct {
    const uint32_t *streams;   /* [cols/16, rows/16, 8 * bits], input tile outermost, as on disk */
    const float *row_scales;   /* s_row, [rows] */
    const uint32_t *sign_in;   /* [ceil(cols/32)] */
    const uint32_t *out_signs; /* [ceil(rows/32)], NULL if rot_out == 1 */
    int32_t bits;              /* 3 for fq3, 4 for fq4 */
    int32_t rows, cols;        /* multiples of 16 */
    int32_t rot_in, rot_out;   /* powers of two that divide cols and rows; rot_in > 1 */
    int32_t a8_block;          /* activation block: a power of two >= 16 that divides cols, or cols */
    float unit;                /* the step size stored with the weight */
} fitq_weight;

/* One token after rotation and INT8 quantization. The caller owns the arrays. */
typedef struct {
    float *rotated;  /* scratch, [cols] */
    int8_t *values;  /* [cols] */
    float *scales;   /* [cols / a8_block] */
    int32_t *sums;   /* [cols / a8_block] */
} fitq_activation;

typedef struct {
    const char *name;
    int32_t bits;
    void (*prepare)(const fitq_weight *w, const float *x, fitq_activation *a);
    /* Rows [16 * tile_start, 16 * tile_end) of the rotated output. Ranges are independent, so threads can split them. */
    void (*rows)(const fitq_weight *w, const fitq_activation *a, float *y, int32_t tile_start, int32_t tile_end);
    void (*finish)(const fitq_weight *w, float *y);
    /* The exact integer sums of the specification, [rows, blocks]. For tests. */
    void (*block_dots)(const fitq_weight *w, const fitq_activation *a, int32_t *dots);
} fitq_kernel;

/* The best kernel for this CPU, or the named one (scalar, avx2, avx512vnni, neon). NULL if it cannot run here. */
const fitq_kernel *fitq_select(int32_t bits, const char *name);

/* y = W x on the calling thread. Returns 0, or -1 for an unsupported weight or if memory ran out. */
int fitq_matmul(const fitq_kernel *kernel, const fitq_weight *w, const float *x, float *y);
#endif
