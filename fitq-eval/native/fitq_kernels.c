#include "fitq_kernels.h"
#include <stdlib.h>
#include <string.h>

extern const fitq_kernel fitq_fq3_scalar, fitq_fq4_scalar;
#if defined(__x86_64__)
extern const fitq_kernel fitq_fq3_avx2, fitq_fq4_avx2, fitq_fq3_avx512vnni, fitq_fq4_avx512vnni;
static int has_avx2(void) { return __builtin_cpu_supports("avx2"); }
static int has_vnni(void) { return __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vnni"); }
#elif defined(__aarch64__)
extern const fitq_kernel fitq_fq3_neon, fitq_fq4_neon;
#if defined(__linux__)
#include <sys/auxv.h>
static int has_dotprod(void) { return (getauxval(AT_HWCAP) >> 20) & 1; } /* HWCAP_ASIMDDP */
#elif defined(__APPLE__)
#include <sys/sysctl.h>
static int has_dotprod(void) {
    int value = 0;
    size_t size = sizeof value;
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, NULL, 0) == 0 && value;
}
#else
static int has_dotprod(void) { return 0; }
#endif
#endif

const fitq_kernel *fitq_select(int32_t bits, const char *name) {
    if (bits != 3 && bits != 4) return NULL;
    const fitq_kernel *found[3];
    int n = 0;
#if defined(__x86_64__)
    if (has_vnni()) found[n++] = bits == 3 ? &fitq_fq3_avx512vnni : &fitq_fq4_avx512vnni;
    if (has_avx2()) found[n++] = bits == 3 ? &fitq_fq3_avx2 : &fitq_fq4_avx2;
#elif defined(__aarch64__)
    if (has_dotprod()) found[n++] = bits == 3 ? &fitq_fq3_neon : &fitq_fq4_neon;
#endif
    found[n++] = bits == 3 ? &fitq_fq3_scalar : &fitq_fq4_scalar;
    if (name == NULL) return found[0];
    for (int i = 0; i < n; i++) if (strcmp(found[i]->name, name) == 0) return found[i];
    return NULL;
}

static int power_of_two(int32_t v) { return v > 0 && (v & (v - 1)) == 0; }

int fitq_matmul(const fitq_kernel *kernel, const fitq_weight *w, const float *x, float *y) {
    if (w->bits != kernel->bits) return -1;
    if (w->rows <= 0 || w->cols <= 0 || w->rows % 16 || w->cols % 16) return -1;
    if (w->rot_in == 1) return -1; /* FITQ runs unrotated weights with A16 activations, not with INT8 */
    if (!power_of_two(w->rot_in) || !power_of_two(w->rot_out) || w->cols % w->rot_in || w->rows % w->rot_out) return -1;
    if (w->a8_block < 16 || w->a8_block % 16 || w->cols % w->a8_block) return -1;
    if (!w->sign_in || (w->rot_out > 1 && !w->out_signs)) return -1;
    const size_t cols = (size_t)w->cols, blocks = cols / (size_t)w->a8_block;
    char *memory = malloc(cols * 5 + blocks * 8);
    if (memory == NULL) return -1;
    fitq_activation a;
    a.rotated = (float *)memory;
    a.scales = (float *)(memory + cols * 4);
    a.sums = (int32_t *)(memory + cols * 4 + blocks * 4);
    a.values = (int8_t *)(memory + cols * 4 + blocks * 8);
    kernel->prepare(w, x, &a);
    kernel->rows(w, &a, y, 0, w->rows / 16);
    kernel->finish(w, y);
    free(memory);
    return 0;
}
