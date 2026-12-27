/*
 * Compiled once per instruction set, with FITQ_VARIANT naming the result. All variants give the same
 * bits: integer sums are exact and every float operation is written in one fixed order. Build with
 * -ffp-contract=off and without -ffast-math.
 */
#include "fitq_fq4.h"
#include <math.h>
#include <string.h>

#define WORDS 32       /* u32 per tile: 16 coarse, 16 fine */
#define CHUNK_TILES 16 /* 256 rows: the accumulators stay in L1 */

static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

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
    const __m512i nib = _mm512_set1_epi32(0x0F0F0F0F), two = _mm512_set1_epi32(0x0C0C0C0C);
    const __m512i k0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)K0));
    const __m512i k1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)K1));
    const __m512i state = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7));
    const __m512i rot = _mm512_broadcast_i32x4(_mm_setr_epi32(2, 0, 30, 28));
    const __m512i coarse = _mm512_loadu_si512(w), fine = _mm512_loadu_si512(w + 16);
    __m512i pair = _mm512_setr_epi32(15, 0, 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0);
    __m512i own = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i four = _mm512_set1_epi32(4);
    for (int g = 0; g < 4; g++) {
        const __m512i s = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(pair, coarse), state);
        const __m512i A = _mm512_mullo_epi32(s, k0), B = _mm512_mullo_epi32(s, k1);
        const __m512i f = _mm512_and_si512(_mm512_rolv_epi32(_mm512_permutexvar_epi32(own, fine), rot), two);
        const __m512i q = _mm512_add_epi32(
            _mm512_add_epi32(_mm512_and_si512(A, nib), _mm512_and_si512(_mm512_srli_epi32(A, 4), nib)),
            _mm512_add_epi32(_mm512_and_si512(B, nib), f));
        _mm512_storeu_si512(acc + 16 * g, _mm512_dpbusd_epi32(_mm512_loadu_si512(acc + 16 * g), q, a));
        pair = _mm512_add_epi32(pair, four); /* permutexvar uses the index modulo 16 */
        own = _mm512_add_epi32(own, four);
    }
}
#elif defined(__AVX2__)
#include <immintrin.h>
typedef __m256i act_t;
static inline act_t load_act(const int8_t *a) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)a)); }
static inline void tile_dot(const uint32_t *w, act_t a, int32_t *acc) {
    const __m256i nib = _mm256_set1_epi32(0x0F0F0F0F), low2 = _mm256_set1_epi32(0x03030303), one = _mm256_set1_epi16(1);
    const __m256i k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)K0));
    const __m256i k1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)K1));
    /* Two rows from three neighbouring words: previous, row 0, row 1. */
    const __m256i state = _mm256_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
                                           11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
    const __m256i spread = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
                                            4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
    const __m256i shift = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    for (int g = 0; g < 8; g++) {
        const __m128i ring = g ? _mm_loadu_si128((const __m128i *)(w + 2 * g - 1))
                               : _mm_setr_epi32((int)w[15], (int)w[0], (int)w[1], 0);
        const __m256i s = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ring), state);
        const __m256i A = _mm256_mullo_epi32(s, k0), B = _mm256_mullo_epi32(s, k1);
        const __m256i u = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *)(w + 16 + 2 * g))), spread);
        const __m256i f = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(u, shift), low2), 2);
        const __m256i q = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_and_si256(A, nib), _mm256_and_si256(_mm256_srli_epi32(A, 4), nib)),
            _mm256_add_epi32(_mm256_and_si256(B, nib), f));
        /* Codes go up to 57, so the pairs of maddubs cannot saturate: 2 * 57 * 127 < 2^15. */
        __m256i *p = (__m256i *)(acc + 8 * g);
        _mm256_storeu_si256(p, _mm256_add_epi32(_mm256_loadu_si256(p), _mm256_madd_epi16(_mm256_maddubs_epi16(q, a), one)));
    }
}
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
typedef int8x16_t act_t;
static inline act_t load_act(const int8_t *a) { return vld1q_s8(a); }
static inline void tile_dot(const uint32_t *w, act_t a, int32_t *acc) {
    static const uint8_t STATE[16] = { 7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7 };
    static const int32_t SHIFT[4] = { 0, -2, -4, -6 };
    const uint8x16_t state = vld1q_u8(STATE), nib = vdupq_n_u8(15), low2 = vdupq_n_u8(3);
    const uint32x4_t k0 = vld1q_u32(K0), k1 = vld1q_u32(K1);
    const int32x4_t shift = vld1q_s32(SHIFT);
    for (int g = 0; g < 16; g++) {
        const uint32x2_t ring = g ? vld1_u32(w + g - 1) : vset_lane_u32(w[0], vdup_n_u32(w[15]), 1);
        const uint32x4_t s = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vcombine_u32(ring, ring)), state));
        const uint8x16_t A = vreinterpretq_u8_u32(vmulq_u32(s, k0)), B = vreinterpretq_u8_u32(vmulq_u32(s, k1));
        const uint8x16_t f = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(vdupq_n_u32(w[16 + g]), shift)), low2);
        const uint8x16_t c = vaddq_u8(vsraq_n_u8(vandq_u8(A, nib), A, 4), vandq_u8(B, nib));
        const int8x16_t q = vreinterpretq_s8_u8(vaddq_u8(c, vshlq_n_u8(f, 2)));
        vst1q_s32(acc + 4 * g, vdotq_s32(vld1q_s32(acc + 4 * g), q, a));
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
        const uint32_t A = s * K0[p], B = s * K1[p], f = w[16 + i] >> (2 * p);
        for (int e = 0; e < 4; e++) {
            const uint32_t x = A >> (8 * e), y = B >> (8 * e), z = f >> (8 * e);
            const int32_t q = (int32_t)((x & 15) + ((x >> 4) & 15) + (y & 15) + 4 * (z & 3));
            acc[t] += q * a[4 * p + e];
        }
    }
}
#endif

/* Row sums of one activation block over a chunk of rows. */
static void chunk_dots(const fitq_fq4 *w, const fitq_activation *a, int32_t block, int32_t tile, int32_t tiles, int32_t *dots) {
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

static void prepare(const fitq_fq4 *w, const float *x, fitq_activation *a) {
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

static void rows(const fitq_fq4 *w, const fitq_activation *a, float *y, int32_t tile_start, int32_t tile_end) {
    int32_t dots[CHUNK_TILES * 16];
    for (int32_t t = tile_start; t < tile_end; t += CHUNK_TILES) {
        const int32_t tiles = tile_end - t < CHUNK_TILES ? tile_end - t : CHUNK_TILES;
        float *restrict out = y + 16 * (size_t)t;
        const float *restrict scales = w->row_scales + 16 * (size_t)t;
        for (int32_t r = 0; r < 16 * tiles; r++) out[r] = 0.0f;
        for (int32_t b = 0; b < w->cols / w->a8_block; b++) {
            chunk_dots(w, a, b, t, tiles, dots);
            /* The centre is 28.5: doubling keeps the subtraction in exact integers. */
            const int32_t centre = 57 * a->sums[b];
            const float scale = 0.5f * a->scales[b];
            for (int32_t r = 0; r < 16 * tiles; r++) out[r] += scale * (float)(2 * dots[r] - centre);
        }
        for (int32_t r = 0; r < 16 * tiles; r++) out[r] *= w->unit * scales[r];
    }
}

static void finish(const fitq_fq4 *w, float *y) {
    if (w->rot_out <= 1) return;
    hadamard(y, w->rows, w->rot_out);
    flip_signs(y, w->out_signs, w->rows);
}

static void block_dots(const fitq_fq4 *w, const fitq_activation *a, int32_t *dots) {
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

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define STR_(a) #a
#define STR(a) STR_(a)
const fitq_fq4_kernel CAT(fitq_fq4_, FITQ_VARIANT) = { STR(FITQ_VARIANT), prepare, rows, finish, block_dots };
