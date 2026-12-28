/*
 * Compiled once per instruction set and code: FITQ_VARIANT names the result, FITQ_BITS is 3 (fq3) or
 * 4 (fq4). A value of fq3 is nibbles(A) + 8 * fine and one of fq4 is nibbles(A) + low(B) + 4 * fine,
 * where A and B are the trellis state times a constant. All variants of a code give the same
 * bits: integer sums are exact and every float operation is written in one fixed order. Build with
 * -ffp-contract=off and without -ffast-math.
 */
#include "fitq_kernels.h"
#include <math.h>
#include <string.h>

#if FITQ_BITS == 4
#define WORDS 32       /* u32 per tile: 16 coarse, 16 fine */
#define CENTRE2 57     /* twice the centre, 28.5 */
#elif FITQ_BITS == 3
#define WORDS 24       /* u32 per tile: 16 coarse, 8 fine */
#define CENTRE2 38     /* twice the centre, 19 */
#else
#error "FITQ_BITS must be 3 or 4"
#endif
#define CHUNK_TILES 16 /* 256 rows: the accumulators stay in L1 */

static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
#if FITQ_BITS == 4
static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };
#endif

/*
 * tile_dot: 16 x 16 codes times 16 activations, added to acc[row][4]. A row is 4 trellis steps of
 * 4 values. The coarse words hold 8 bits per step, most significant first, so the state of a step
 * is 4 neighbouring bytes of the ring, and the ring wraps round at the start.
 */
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
typedef __m512i act_t;
static inline act_t load_act(const int8_t *a) { return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)a)); }
static inline void tile_dot(const uint32_t *w, act_t a, int32_t *acc) {
    const __m512i nib = _mm512_set1_epi32(0x0F0F0F0F), keep = _mm512_set1_epi32(FITQ_BITS == 4 ? 0x0C0C0C0C : 0x08080808);
    const __m512i k0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)K0));
    const __m512i state = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7));
    const __m512i coarse = _mm512_loadu_si512(w);
#if FITQ_BITS == 4
    const __m512i fine = _mm512_loadu_si512(w + 16), rot = _mm512_broadcast_i32x4(_mm_setr_epi32(2, 0, 30, 28));
    const __m512i next = _mm512_set1_epi32(4);
    const __m512i k1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)K1));
    __m512i own = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
#else /* one fine word holds a bit for each value of two rows */
    const __m512i fine = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(w + 16)));
    const __m512i rot = _mm512_setr_epi32(3, 2, 1, 0, 31, 30, 29, 28, 3, 2, 1, 0, 31, 30, 29, 28);
    const __m512i next = _mm512_set1_epi32(2);
    __m512i own = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
#endif
    __m512i pair = _mm512_setr_epi32(15, 0, 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0);
    const __m512i four = _mm512_set1_epi32(4);
    for (int g = 0; g < 4; g++) {
        const __m512i s = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(pair, coarse), state);
        const __m512i A = _mm512_mullo_epi32(s, k0);
        const __m512i f = _mm512_and_si512(_mm512_rolv_epi32(_mm512_permutexvar_epi32(own, fine), rot), keep);
        __m512i q = _mm512_add_epi32(_mm512_add_epi32(_mm512_and_si512(A, nib), _mm512_and_si512(_mm512_srli_epi32(A, 4), nib)), f);
#if FITQ_BITS == 4
        q = _mm512_add_epi32(q, _mm512_and_si512(_mm512_mullo_epi32(s, k1), nib));
#endif
        _mm512_storeu_si512(acc + 16 * g, _mm512_dpbusd_epi32(_mm512_loadu_si512(acc + 16 * g), q, a));
        pair = _mm512_add_epi32(pair, four); /* permutexvar uses the index modulo 16 */
        own = _mm512_add_epi32(own, next);
    }
}
#elif defined(__AVX2__)
#include <immintrin.h>
typedef __m256i act_t;
static inline act_t load_act(const int8_t *a) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)a)); }
static inline void tile_dot(const uint32_t *w, act_t a, int32_t *acc) {
    const __m256i nib = _mm256_set1_epi32(0x0F0F0F0F), one = _mm256_set1_epi16(1);
    const __m256i k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)K0));
    /* Two rows from three neighbouring words: previous, row 0, row 1. */
    const __m256i state = _mm256_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
                                           11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
#if FITQ_BITS == 4
    const __m256i low = _mm256_set1_epi32(0x03030303), shift = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i k1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)K1));
    const __m256i spread = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
                                            4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
#else
    const __m256i low = _mm256_set1_epi32(0x01010101), shift = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
#endif
    for (int g = 0; g < 8; g++) {
        const __m128i ring = g ? _mm_loadu_si128((const __m128i *)(w + 2 * g - 1))
                               : _mm_setr_epi32((int)w[15], (int)w[0], (int)w[1], 0);
        const __m256i s = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ring), state);
        const __m256i A = _mm256_mullo_epi32(s, k0);
        const __m256i nibbles = _mm256_add_epi32(_mm256_and_si256(A, nib), _mm256_and_si256(_mm256_srli_epi32(A, 4), nib));
#if FITQ_BITS == 4
        const __m256i u = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *)(w + 16 + 2 * g))), spread);
        const __m256i f = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(u, shift), low), 2);
        const __m256i q = _mm256_add_epi32(nibbles, _mm256_add_epi32(_mm256_and_si256(_mm256_mullo_epi32(s, k1), nib), f));
#else
        const __m256i u = _mm256_set1_epi32((int)w[16 + g]); /* a bit for each value of two rows */
        const __m256i q = _mm256_add_epi32(nibbles, _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(u, shift), low), 3));
#endif
        /* Codes go up to 57, so the pairs of maddubs cannot saturate: 2 * 57 * 127 < 2^15. */
        __m256i *p = (__m256i *)(acc + 8 * g);
        _mm256_storeu_si256(p, _mm256_add_epi32(_mm256_loadu_si256(p), _mm256_madd_epi16(_mm256_maddubs_epi16(q, a), one)));
    }
}
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define FITQ_OWN_CHUNK
/*
 * Works on four rows at a time and on one step of each, so a vector shares its constant and its four
 * activations, and the sums of a tile stay in four registers. The states of step 3 are the coarse
 * words themselves, the others are bytes of a word and of the word before it.
 */
static inline __attribute__((always_inline)) int32x4_t four_rows(int32x4_t acc, uint32x4_t before, uint32x4_t word, uint8x16_t fine, int8x16_t a) {
    static const uint8_t STATE[3][16] = {
        { 19, 0, 1, 2, 23, 4, 5, 6, 27, 8, 9, 10, 31, 12, 13, 14 },
        { 18, 19, 0, 1, 22, 23, 4, 5, 26, 27, 8, 9, 30, 31, 12, 13 },
        { 17, 18, 19, 0, 21, 22, 23, 4, 25, 26, 27, 8, 29, 30, 31, 12 } };
    const uint8x16_t nib = vdupq_n_u8(15), keep = vdupq_n_u8(FITQ_BITS == 4 ? 12 : 8);
    const uint32x4_t k0 = vld1q_u32(K0);
    const uint8x16x2_t ring = { { vreinterpretq_u8_u32(before), vreinterpretq_u8_u32(word) } };
#if FITQ_BITS == 4
    const uint32x4_t k1 = vld1q_u32(K1);
#define ADD_B(s, p) c = vaddq_u8(c, vandq_u8(vreinterpretq_u8_u32(vmulq_laneq_u32(s, k1, p)), nib));
#else
#define ADD_B(s, p)
#endif
#define STEP(p, state, f) do { \
        const uint32x4_t s = state; \
        const uint8x16_t A = vreinterpretq_u8_u32(vmulq_laneq_u32(s, k0, p)); \
        uint8x16_t c = vsraq_n_u8(vandq_u8(A, nib), A, 4); \
        ADD_B(s, p) \
        c = vaddq_u8(c, vandq_u8(f, keep)); \
        acc = vdotq_laneq_s32(acc, vreinterpretq_s8_u8(c), a, p); \
    } while (0)
#define LOOK(p) vreinterpretq_u32_u8(vqtbl2q_u8(ring, vld1q_u8(STATE[p])))
#if FITQ_BITS == 4 /* two bits of step p at bit 2 * p of every byte, moved to bit 2 */
    STEP(0, LOOK(0), vshlq_n_u8(fine, 2));
    STEP(1, LOOK(1), fine);
    STEP(2, LOOK(2), vshrq_n_u8(fine, 2));
    STEP(3, word, vshrq_n_u8(fine, 4));
#else /* one bit of step p at bit 4 + p of every byte, moved to bit 3 */
    STEP(0, LOOK(0), vshrq_n_u8(fine, 1));
    STEP(1, LOOK(1), vshrq_n_u8(fine, 2));
    STEP(2, LOOK(2), vshrq_n_u8(fine, 3));
    STEP(3, word, vshrq_n_u8(fine, 4));
#endif
    return acc;
}

static void chunk_dots(const fitq_weight *w, const fitq_activation *a, int32_t block, int32_t tile, int32_t tiles, int32_t *dots) {
    const int32_t per = w->a8_block / 16;
    const size_t stride = (size_t)(w->rows / 16) * WORDS;
    const int8_t *values = a->values + (size_t)block * w->a8_block;
    for (int32_t n = 0; n < tiles; n++) {
        const uint32_t *s = w->streams + (size_t)block * per * stride + (size_t)(tile + n) * WORDS;
        int32x4_t r0 = vdupq_n_s32(0), r1 = r0, r2 = r0, r3 = r0;
        for (int32_t k = 0; k < per; k++, s += stride) {
            const int8x16_t v = vld1q_s8(values + 16 * (size_t)k);
            const uint32x4_t c0 = vld1q_u32(s), c3 = vld1q_u32(s + 12);
#if FITQ_BITS == 4
#define FINE(i) vreinterpretq_u8_u32(vld1q_u32(s + 16 + 4 * (i)))
#else /* a word serves two rows: the first uses the low half of every byte */
            static const int32_t HALF[4] = { 4, 0, 4, 0 };
            const int32x4_t half = vld1q_s32(HALF);
            const uint32x4_t f0 = vld1q_u32(s + 16), f1 = vld1q_u32(s + 20);
#define FINE(i) vreinterpretq_u8_u32(vshlq_u32((i) & 1 ? vzip2q_u32((i) < 2 ? f0 : f1, (i) < 2 ? f0 : f1) : vzip1q_u32((i) < 2 ? f0 : f1, (i) < 2 ? f0 : f1), half))
#endif
            r0 = four_rows(r0, vextq_u32(c3, c0, 3), c0, FINE(0), v);
            r1 = four_rows(r1, vld1q_u32(s + 3), vld1q_u32(s + 4), FINE(1), v);
            r2 = four_rows(r2, vld1q_u32(s + 7), vld1q_u32(s + 8), FINE(2), v);
            r3 = four_rows(r3, vld1q_u32(s + 11), c3, FINE(3), v);
        }
        vst1q_s32(dots + 16 * n, r0);
        vst1q_s32(dots + 16 * n + 4, r1);
        vst1q_s32(dots + 16 * n + 8, r2);
        vst1q_s32(dots + 16 * n + 12, r3);
    }
}
#else
typedef const int8_t *act_t;
static inline act_t load_act(const int8_t *a) { return a; }
static inline void tile_dot(const uint32_t *w, act_t a, int32_t *acc) {
    for (int t = 0; t < 64; t++) {
        const int i = t / 4, p = t & 3;
        const uint64_t window = ((uint64_t)w[(i + 15) & 15] << 32) | w[i];
        const uint32_t s = (uint32_t)(window >> (24 - 8 * p));
        const uint32_t A = s * K0[p];
#if FITQ_BITS == 4
        const uint32_t B = s * K1[p], f = w[16 + i] >> (2 * p);
#else
        const uint32_t f = w[16 + t / 8] >> (t & 7);
#endif
        for (int e = 0; e < 4; e++) {
            const uint32_t x = A >> (8 * e), z = f >> (8 * e);
#if FITQ_BITS == 4
            const int32_t q = (int32_t)((x & 15) + ((x >> 4) & 15) + ((B >> (8 * e)) & 15) + 4 * (z & 3));
#else
            const int32_t q = (int32_t)((x & 15) + ((x >> 4) & 15) + 8 * (z & 1));
#endif
            acc[t] += q * a[4 * p + e];
        }
    }
}
#endif

#ifndef FITQ_OWN_CHUNK
/* Row sums of one activation block over a chunk of rows. */
static void chunk_dots(const fitq_weight *w, const fitq_activation *a, int32_t block, int32_t tile, int32_t tiles, int32_t *dots) {
    int32_t acc[CHUNK_TILES * 64];
    memset(acc, 0, (size_t)tiles * 64 * sizeof *acc);
    const int32_t per = w->a8_block / 16, row_tiles = w->rows / 16;
    for (int32_t k = block * per; k < (block + 1) * per; k++) {
        const act_t v = load_act(a->values + 16 * (size_t)k);
        const uint32_t *s = w->streams + ((size_t)k * row_tiles + tile) * WORDS;
        for (int32_t n = 0; n < tiles; n++) tile_dot(s + (size_t)n * WORDS, v, acc + 64 * n);
    }
    for (int32_t r = 0; r < 16 * tiles; r++) dots[r] = acc[4 * r] + acc[4 * r + 1] + acc[4 * r + 2] + acc[4 * r + 3];
}

#endif

/* H / sqrt(n) on consecutive blocks of n. */
static void hadamard(float *v, int32_t size, int32_t n) {
    for (int32_t at = 0; at < size; at += n) {
        float *restrict p = v + at;
        for (int32_t h = 1; h < n; h *= 2) {
            for (int32_t i = 0; i < n; i += 2 * h) {
                float *restrict lo = p + i, *restrict hi = p + i + h;
                for (int32_t j = 0; j < h; j++) {
                    const float x = lo[j], y = hi[j];
                    lo[j] = x + y;
                    hi[j] = x - y;
                }
            }
        }
    }
    const float norm = (float)(1.0 / sqrt((double)n));
    for (int32_t i = 0; i < size; i++) v[i] *= norm;
}

/* Bit i set means a minus sign. */
static void flip_signs(float *restrict v, const uint32_t *signs, int32_t size) {
    for (int32_t at = 0; at < size; at += 32) {
        const uint32_t bits = signs[at / 32];
        const int32_t n = size - at < 32 ? size - at : 32;
        uint32_t u[32];
        memcpy(u, v + at, (size_t)n * 4);
        for (int32_t i = 0; i < n; i++) u[i] ^= ((bits >> i) & 1u) << 31;
        memcpy(v + at, u, (size_t)n * 4);
    }
}

static void prepare(const fitq_weight *w, const float *x, fitq_activation *a) {
    memcpy(a->rotated, x, (size_t)w->cols * sizeof *x);
    if (w->rot_in > 1) {
        flip_signs(a->rotated, w->sign_in, w->cols);
        hadamard(a->rotated, w->cols, w->rot_in);
    }
    const int32_t n = w->a8_block;
    for (int32_t b = 0; b < w->cols / n; b++) {
        const float *restrict v = a->rotated + (size_t)b * n;
        int8_t *restrict q = a->values + (size_t)b * n;
        /* Magnitudes compare like their bit patterns, which vectorizes without -ffast-math. */
        int32_t top = 0;
        for (int32_t i = 0; i < n; i++) {
            int32_t bits;
            memcpy(&bits, v + i, 4);
            bits &= 0x7FFFFFFF;
            top = bits > top ? bits : top;
        }
        float max;
        memcpy(&max, &top, 4);
        if (max < 1e-8f) max = 1e-8f;
        const float inverse = 127.0f / max;
        int32_t sum = 0;
        for (int32_t i = 0; i < n; i++) {
            int32_t r = (int32_t)rintf(v[i] * inverse); /* halves to even */
            r = r > 127 ? 127 : r;
            r = r < -127 ? -127 : r;
            q[i] = (int8_t)r;
            sum += r;
        }
        a->scales[b] = max / 127.0f;
        a->sums[b] = sum;
    }
}

static void rows(const fitq_weight *w, const fitq_activation *a, float *y, int32_t tile_start, int32_t tile_end) {
    int32_t dots[CHUNK_TILES * 16];
    for (int32_t t = tile_start; t < tile_end; t += CHUNK_TILES) {
        const int32_t tiles = tile_end - t < CHUNK_TILES ? tile_end - t : CHUNK_TILES;
        float *restrict out = y + 16 * (size_t)t;
        const float *restrict scales = w->row_scales + 16 * (size_t)t;
        for (int32_t r = 0; r < 16 * tiles; r++) out[r] = 0.0f;
        for (int32_t b = 0; b < w->cols / w->a8_block; b++) {
            chunk_dots(w, a, b, t, tiles, dots);
            /* The centre can be half a step: doubling keeps the subtraction in exact integers. */
            const int32_t centre = CENTRE2 * a->sums[b];
            const float scale = 0.5f * a->scales[b];
            for (int32_t r = 0; r < 16 * tiles; r++) out[r] += scale * (float)(2 * dots[r] - centre);
        }
        for (int32_t r = 0; r < 16 * tiles; r++) out[r] *= w->unit * scales[r];
    }
}

static void finish(const fitq_weight *w, float *y) {
    if (w->rot_out <= 1) return;
    hadamard(y, w->rows, w->rot_out);
    flip_signs(y, w->out_signs, w->rows);
}

static void block_dots(const fitq_weight *w, const fitq_activation *a, int32_t *dots) {
    const int32_t blocks = w->cols / w->a8_block;
    int32_t part[CHUNK_TILES * 16];
    for (int32_t t = 0; t < w->rows / 16; t += CHUNK_TILES) {
        const int32_t tiles = w->rows / 16 - t < CHUNK_TILES ? w->rows / 16 - t : CHUNK_TILES;
        for (int32_t b = 0; b < blocks; b++) {
            chunk_dots(w, a, b, t, tiles, part);
            for (int32_t r = 0; r < 16 * tiles; r++) dots[(16 * (size_t)t + r) * blocks + b] = part[r];
        }
    }
}

#define NAME_(bits, variant) fitq_fq##bits##_##variant
#define NAME(bits, variant) NAME_(bits, variant)
#define STR_(a) #a
#define STR(a) STR_(a)
const fitq_kernel NAME(FITQ_BITS, FITQ_VARIANT) = { STR(FITQ_VARIANT), FITQ_BITS, prepare, rows, finish, block_dots };
