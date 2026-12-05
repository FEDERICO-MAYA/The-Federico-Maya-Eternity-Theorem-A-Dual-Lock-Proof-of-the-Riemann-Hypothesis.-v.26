
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuComplex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_W 18
#define MAX_S 64
#define MAX_NFFT 128

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return -10; \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[CUBLAS ERR] %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        return -11; \
    } \
} while (0)

/* Tablas twiddle en memoria constante para Nfft in {32, 64, 128} */
__constant__ double c_tw_re_128[128];
__constant__ double c_tw_im_128[128];
__constant__ int    c_bitrev_128[128];
__constant__ int    c_bitrev_64[64];
__constant__ int    c_bitrev_32[32];

static int g_fft_consts_init = 0;

static int init_fft_constants_gpu(void) {
    if (g_fft_consts_init) return 0;
    double wr[128], wi[128];
    int br128[128], br64[64], br32[32];
    for (int i = 0; i < 128; ++i) { wr[i] = 0.0; wi[i] = 0.0; }
    for (int len = 2; len <= 128; len <<= 1) {
        int half = len >> 1;
        for (int j = 0; j < half; ++j) {
            double ang = -2.0 * 3.141592653589793238462643383279502884 * (double)j / (double)len;
            wr[half + j] = cos(ang);
            wi[half + j] = sin(ang);
        }
    }
    for (int i = 0; i < 128; ++i) {
        int x = i, r = 0;
        for (int b = 1; b < 128; b <<= 1) { r = (r << 1) | (x & 1); x >>= 1; }
        br128[i] = r;
    }
    for (int i = 0; i < 64; ++i) {
        int x = i, r = 0;
        for (int b = 1; b < 64; b <<= 1) { r = (r << 1) | (x & 1); x >>= 1; }
        br64[i] = r;
    }
    for (int i = 0; i < 32; ++i) {
        int x = i, r = 0;
        for (int b = 1; b < 32; b <<= 1) { r = (r << 1) | (x & 1); x >>= 1; }
        br32[i] = r;
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_tw_re_128, wr, sizeof(wr)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_tw_im_128, wi, sizeof(wi)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_bitrev_128, br128, sizeof(br128)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_bitrev_64, br64, sizeof(br64)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_bitrev_32, br32, sizeof(br32)));
    g_fft_consts_init = 1;
    return 0;
}

/* ============================================================================
 * Aritmética de dispositivo: dos-complemento uint64_t (W limbs) y FFT radix-2
 * ============================================================================ */

__device__ __forceinline__ void twos_neg_u64(const uint64_t *in, uint64_t *out, int W) {
    uint64_t carry = 1ULL;
    for (int l = 0; l < W; ++l) {
        uint64_t inv = ~in[l];
        uint64_t sum = inv + carry;
        carry = (sum < inv) ? 1ULL : 0ULL;
        out[l] = sum;
    }
}

/* Producto sin signo de magnitudes: out[0..W-1] = top W limbs de a[0..W-1] * b[0..W-1]
 * con diagonal de guarda s = W - 2 redondeada al más cercano. */
__device__ __forceinline__ void mul_mag_u64(const uint64_t *a, const uint64_t *b, uint64_t *out, int W) {
    uint64_t c0 = 0ULL, c1 = 0ULL, c2 = 0ULL;
    for (int s = W - 2; s <= 2 * W - 2; ++s) {
        int p_lo = (s >= W) ? (s - W + 1) : 0;
        int p_hi = (s < W) ? s : (W - 1);
        for (int p = p_lo; p <= p_hi; ++p) {
            uint64_t ap = a[p];
            uint64_t bq = b[s - p];
            uint64_t lo = ap * bq;
            uint64_t hi = __umul64hi(ap, bq);
            uint64_t s0 = c0 + lo;
            uint64_t k1 = (s0 < c0) ? 1ULL : 0ULL;
            c0 = s0;
            uint64_t h1 = hi + k1;
            uint64_t k2 = (h1 < hi) ? 1ULL : 0ULL;
            uint64_t s1 = c1 + h1;
            k2 += (s1 < c1) ? 1ULL : 0ULL;
            c1 = s1;
            c2 += k2;
        }
        if (s == W - 2) {
            /* Redondeo half-up desde el bit 63 de la diagonal de guarda */
            if (c0 >> 63) {
                c1 += 1ULL;
                if (c1 == 0ULL) c2 += 1ULL;
            }
        } else {
            out[s - (W - 1)] = c0;
        }
        c0 = c1;
        c1 = c2;
        c2 = 0ULL;
    }
}

/*
 * Kernel 1: Recurrencia descendente de Miller en GPU (1 hilo por nodo b in [0, B))
 * Usa W limbs de uint64_t en complemento a dos (hasta 1088 bits fraccionarios!).
 */
__global__ void k_miller_bessel_u64(
    int B,
    int W,
    int k_stride,
    int parity,
    const uint64_t * __restrict__ invx_u64,  /* B * W */
    const int * __restrict__ n_act_arr,      /* B */
    const int * __restrict__ n_top_arr,      /* B */
    uint64_t * __restrict__ raw_j_out,       /* B * k_stride * W */
    int32_t  * __restrict__ raw_shift_out,   /* B * k_stride */
    uint64_t * __restrict__ raw_j0_out,      /* B * W */
    uint64_t * __restrict__ raw_j1_out,      /* B * W */
    int32_t  * __restrict__ shift0_out,      /* B */
    int32_t  * __restrict__ shift1_out       /* B */
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const uint64_t *invx = &invx_u64[(size_t)b * W];
    int n_act = n_act_arr[b];
    int n_top = n_top_arr[b];

    uint64_t j2[MAX_W], j1[MAX_W], j0[MAX_W], ua[MAX_W], prod[MAX_W];
    for (int l = 0; l < W; ++l) {
        j2[l] = 0ULL;
        j1[l] = 0ULL;
    }
    j1[W - 1] = 1ULL; /* +1.0 */
    int32_t cur_shift = 0;

    for (int n = n_top; n >= 1; --n) {
        int neg = (((int64_t)j1[W - 1]) < 0);
        if (neg) {
            twos_neg_u64(j1, ua, W);
        } else {
            for (int l = 0; l < W; ++l) ua[l] = j1[l];
        }

        mul_mag_u64(ua, invx, prod, W);

        /* Multiplicar magnitud prod por fac = 2*n + 1 */
        uint64_t fac = (uint64_t)(2 * n + 1);
        uint64_t carry = 0ULL;
        for (int l = 0; l < W; ++l) {
            uint64_t lo = prod[l] * fac;
            uint64_t hi = __umul64hi(prod[l], fac);
            uint64_t sum = lo + carry;
            hi += (sum < lo) ? 1ULL : 0ULL;
            prod[l] = sum;
            carry = hi;
        }

        if (neg) {
            twos_neg_u64(prod, prod, W);
        }

        /* j0 = prod - j2 */
        uint64_t borrow = 0ULL;
        for (int l = 0; l < W; ++l) {
            uint64_t al = prod[l];
            uint64_t bl = j2[l];
            uint64_t d1 = al - bl;
            uint64_t bw1 = (al < bl) ? 1ULL : 0ULL;
            uint64_t d2 = d1 - borrow;
            uint64_t bw2 = (d1 < borrow) ? 1ULL : 0ULL;
            j0[l] = d2;
            borrow = bw1 + bw2;
        }

        for (int l = 0; l < W; ++l) {
            j2[l] = j1[l];
            j1[l] = j0[l];
        }

        /* Re-escalado exacto por 2^24 en complemento a dos */
        while (((int64_t)j1[W - 1]) > (1LL << 16) || ((int64_t)j1[W - 1]) < -(1LL << 16)) {
            for (int l = 0; l < W - 1; ++l) {
                j1[l] = (j1[l] >> 24) | (j1[l + 1] << 40);
                j2[l] = (j2[l] >> 24) | (j2[l + 1] << 40);
            }
            j1[W - 1] = (uint64_t)(((int64_t)j1[W - 1]) >> 24);
            j2[W - 1] = (uint64_t)(((int64_t)j2[W - 1]) >> 24);
            cur_shift += 24;
        }

        int m_idx = n - 1;
        if (m_idx == 0) {
            for (int l = 0; l < W; ++l) raw_j0_out[(size_t)b * W + l] = j1[l];
            shift0_out[b] = cur_shift;
        } else if (m_idx == 1) {
            for (int l = 0; l < W; ++l) raw_j1_out[(size_t)b * W + l] = j1[l];
            shift1_out[b] = cur_shift;
        }
        if (m_idx <= n_act && ((m_idx & 1) == parity)) {
            int k = (m_idx - parity) >> 1;
            uint64_t *dst = &raw_j_out[((size_t)b * k_stride + k) * W];
            for (int l = 0; l < W; ++l) dst[l] = j1[l];
            raw_shift_out[(size_t)b * k_stride + k] = cur_shift;
        }
    }
}

/*
 * Kernel 2: Escala cada modo (b, k) con mant_scale[b] * fac[k] * 2^{tot_exp}
 * y lo empaqueta directamente en S limbs balanceados base 2^16 (int32_t en [-32768, 32767]).
 */
__global__ void k_scale_and_pack_phi_s16(
    int B,
    int W,
    int S,
    int k_stride,
    const int * __restrict__ k_act_arr,          /* B */
    const uint64_t * __restrict__ raw_j,         /* B * k_stride * W */
    const int32_t  * __restrict__ raw_shift,     /* B * k_stride */
    const uint64_t * __restrict__ mant_scale,    /* B * W (magnitud) */
    const int8_t   * __restrict__ mant_neg,      /* B */
    const int32_t  * __restrict__ e_sc_m_ref,    /* B */
    const uint64_t * __restrict__ fac_u64,       /* N_modes * W (positivo) */
    int32_t * __restrict__ Phi_s16               /* B * k_stride * S */
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * k_stride;
    if (idx >= total) return;

    int b = (int)(idx / k_stride);
    int k = (int)(idx - (size_t)b * k_stride);
    int32_t *dst = &Phi_s16[idx * S];

    if (k >= k_act_arr[b]) {
        for (int s = 0; s < S; ++s) dst[s] = 0;
        return;
    }

    int32_t tot_exp = e_sc_m_ref[b] + raw_shift[idx];
    if (tot_exp < -(16 * S + 32)) {
        for (int s = 0; s < S; ++s) dst[s] = 0;
        return;
    }

    const uint64_t *rj = &raw_j[idx * W];
    uint64_t ua[MAX_W], t1[MAX_W], t2[MAX_W], sh[MAX_W];

    int neg_j = (((int64_t)rj[W - 1]) < 0);
    if (neg_j) {
        twos_neg_u64(rj, ua, W);
    } else {
        for (int l = 0; l < W; ++l) ua[l] = rj[l];
    }
    int neg_tot = neg_j ^ ((int)mant_neg[b]);

    mul_mag_u64(ua, &mant_scale[(size_t)b * W], t1, W);
    mul_mag_u64(t1, &fac_u64[(size_t)k * W], t2, W);

    /* Desplazamiento binario exacto de la magnitud t2 por tot_exp */
    for (int l = 0; l < W; ++l) sh[l] = 0ULL;
    if (tot_exp == 0) {
        for (int l = 0; l < W; ++l) sh[l] = t2[l];
    } else if (tot_exp < 0) {
        int rsh = -tot_exp;
        int wsh = rsh >> 6;
        int bsh = rsh & 63;
        for (int l = 0; l < W; ++l) {
            int src = l + wsh;
            uint64_t v = 0ULL;
            if (src < W) {
                v = t2[src] >> bsh;
                if (bsh > 0 && src + 1 < W) {
                    v |= (t2[src + 1] << (64 - bsh));
                }
            }
            sh[l] = v;
        }
    } else {
        int lsh = tot_exp;
        int wsh = lsh >> 6;
        int bsh = lsh & 63;
        for (int l = W - 1; l >= 0; --l) {
            int src = l - wsh;
            uint64_t v = 0ULL;
            if (src >= 0) {
                v = t2[src] << bsh;
                if (bsh > 0 && src - 1 >= 0) {
                    v |= (t2[src - 1] >> (64 - bsh));
                }
            }
            sh[l] = v;
        }
    }

    /* Desempaquetar magnitud sh[W-1..0] en S limbs de 16 bits + redondeo del siguiente chunk */
    int32_t d[MAX_S];
    d[0] = (int32_t)(sh[W - 1] & 0xFFFFFFFFULL);
    for (int s = 1; s < S; ++s) {
        int w_idx = (W - 2) - ((s - 1) >> 2);
        int bit_off = 48 - 16 * ((s - 1) & 3);
        if (w_idx >= 0) {
            d[s] = (int32_t)((sh[w_idx] >> bit_off) & 0xFFFFULL);
        } else {
            d[s] = 0;
        }
    }
    /* Bit de redondeo en posición S */
    int w_rnd = (W - 2) - ((S - 1) >> 2);
    int b_rnd = 48 - 16 * ((S - 1) & 3);
    if (w_rnd >= 0 && ((sh[w_rnd] >> (b_rnd + 15)) & 1ULL)) {
        d[S - 1] += 1;
    }

    /* Aplicar signo y normalizar a base balanceada 2^16: d[s] in [-32768, 32767] para s >= 1 */
    if (neg_tot) {
        for (int s = 0; s < S; ++s) d[s] = -d[s];
    }
    int32_t carry = 0;
    for (int s = S - 1; s >= 1; --s) {
        int32_t v = d[s] + carry;
        int32_t q = v >> 16;
        int32_t r = v - (q << 16);
        if (r > 32767) { r -= 65536; q += 1; }
        else if (r < -32768) { r += 65536; q -= 1; }
        dst[s] = r;
        carry = q;
    }
    dst[0] = d[0] + carry;
}

/* ============================================================================
 * FFT radix-2 en dispositivo (Nfft in {32, 64, 128})
 * ============================================================================ */

__device__ __forceinline__ void fft_exec_dev(int N, double *re, double *im, int dir) {
    const int *br = (N == 128) ? c_bitrev_128 : ((N == 64) ? c_bitrev_64 : c_bitrev_32);
    for (int i = 0; i < N; ++i) {
        int j = br[i];
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        const double *twr = &c_tw_re_128[half];
        const double *twi = &c_tw_im_128[half];
        for (int i = 0; i < N; i += len) {
            for (int j = 0; j < half; ++j) {
                int u = i + j, v = u + half;
                double wr = twr[j];
                double wi = (dir > 0) ? twi[j] : -twi[j];
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
        }
    }
    if (dir < 0) {
        double invN = 1.0 / (double)N;
        for (int i = 0; i < N; ++i) { re[i] *= invN; im[i] *= invN; }
    }
}

/* Empaqueta 2 vectores reales consecutivos de un bloque 2D (rows x cols, row_stride) en 1 FFT compleja */
__global__ void k_rfft_pack_2d(
    int rows,
    int cols,
    int row_stride,
    int col_offset,
    int S_src,
    int S_use,
    int Nfft,
    const int32_t * __restrict__ src,   /* (rows x row_stride) x S_src */
    cuDoubleComplex * __restrict__ dst  /* NF x (rows * cols) */
) {
    size_t pair_id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    size_t idx0 = pair_id << 1;
    if (idx0 >= total) return;
    size_t idx1 = idx0 + 1;
    int has1 = (idx1 < total);

    int r0 = (int)(idx0 / cols), c0 = (int)(idx0 - (size_t)r0 * cols);
    const int32_t *v0 = &src[((size_t)r0 * row_stride + (col_offset + c0)) * S_src];
    const int32_t *v1 = NULL;
    if (has1) {
        int r1 = (int)(idx1 / cols), c1 = (int)(idx1 - (size_t)r1 * cols);
        v1 = &src[((size_t)r1 * row_stride + (col_offset + c1)) * S_src];
    }

    double re[MAX_NFFT], im[MAX_NFFT];
    for (int s = 0; s < S_use; ++s) {
        re[s] = (double)v0[s];
        im[s] = has1 ? (double)v1[s] : 0.0;
    }
    for (int s = S_use; s < Nfft; ++s) { re[s] = 0.0; im[s] = 0.0; }

    fft_exec_dev(Nfft, re, im, +1);

    int half = Nfft >> 1;
    dst[idx0] = make_cuDoubleComplex(re[0], 0.0);
    dst[(size_t)half * total + idx0] = make_cuDoubleComplex(re[half], 0.0);
    if (has1) {
        dst[idx1] = make_cuDoubleComplex(im[0], 0.0);
        dst[(size_t)half * total + idx1] = make_cuDoubleComplex(im[half], 0.0);
    }
    for (int f = 1; f < half; ++f) {
        double rp = re[f], ip = im[f];
        double rm = re[Nfft - f], imm = im[Nfft - f];
        dst[(size_t)f * total + idx0] = make_cuDoubleComplex(0.5 * (rp + rm), 0.5 * (ip - imm));
        if (has1) {
            dst[(size_t)f * total + idx1] = make_cuDoubleComplex(0.5 * (ip + imm), 0.5 * (rm - rp));
        }
    }
}

/* IFFT de cada entrada de la matriz compleja (NF x total) + redondeo entero + atomicMax(frac_err) */
__global__ void k_irfft_round_add_i64(
    int total,
    int S_out_plus1,   /* número de limbs a acumular (S + 1) */
    int Nfft,
    size_t dst_row_offset, /* desplazamiento en filas de elementos (e.g., k0 * K_cols) */
    const cuDoubleComplex * __restrict__ src_f, /* NF x total */
    int64_t * __restrict__ dst_acc,             /* (total_full) * S_out_plus1 */
    unsigned long long * __restrict__ d_max_frac_bits
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int half = Nfft >> 1;
    double re[MAX_NFFT], im[MAX_NFFT];
    for (int f = 0; f <= half; ++f) {
        cuDoubleComplex z = src_f[(size_t)f * total + idx];
        re[f] = z.x;
        im[f] = z.y;
    }
    for (int f = 1; f < half; ++f) {
        re[Nfft - f] = re[f];
        im[Nfft - f] = -im[f];
    }

    fft_exec_dev(Nfft, re, im, -1);

    int64_t *dst = &dst_acc[(dst_row_offset + (size_t)idx) * S_out_plus1];
    double max_fe = 0.0;
    for (int s = 0; s < S_out_plus1; ++s) {
        double rv = rint(re[s]);
        double fe = fabs(re[s] - rv);
        if (fe > max_fe) max_fe = fe;
        dst[s] += (int64_t)llround(rv);
    }
    /* Para double >= 0.0, el orden de bits uint64 coincide estrictamente con el orden real */
    unsigned long long bits = (unsigned long long)__double_as_longlong(max_fe);
    atomicMax(d_max_frac_bits, bits);
}

/* Normaliza u_acc[b, c, 0..S] y multiplica por w_s16[b, 0..S-1] -> wu_s16[b, c, 0..S-1] */
__global__ void k_norm_u_and_mul_w_s16(
    int B,
    int K_cols,
    int S,
    const int64_t * __restrict__ u_acc,   /* B * K_cols * (S + 1) */
    const int32_t * __restrict__ w_s16,   /* B * S */
    int32_t * __restrict__ wu_s16         /* B * K_cols * S */
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * K_cols) return;
    int b = idx / K_cols;

    const int64_t *ua = &u_acc[(size_t)idx * (S + 1)];
    int32_t u_norm[MAX_S];

    /* 1. Carry-normalizar u_acc[0..S] -> u_norm[0..S-1] (redondeando limb guarda S) */
    int64_t g_val = ua[S];
    int64_t carry = (g_val + (g_val >= 0 ? 32768LL : -32768LL)) >> 16;
    for (int s = S - 1; s >= 1; --s) {
        int64_t v = ua[s] + carry;
        int64_t q = v >> 16;
        int64_t r = v - (q << 16);
        if (r > 32767) { r -= 65536; q += 1; }
        else if (r < -32768) { r += 65536; q -= 1; }
        u_norm[s] = (int32_t)r;
        carry = q;
    }
    u_norm[0] = (int32_t)(ua[0] + carry);

    /* 2. Multiplicar w_s16[b] * u_norm en int64_t (triángulo superior s <= S) */
    const int32_t *wb = &w_s16[(size_t)b * S];
    int64_t acc[MAX_S + 1];
    for (int s = 0; s <= S; ++s) acc[s] = 0;
    for (int p = 0; p < S; ++p) {
        int64_t wp = (int64_t)wb[p];
        if (wp == 0) continue;
        int qmax = (S + 1) - p;
        if (qmax > S) qmax = S;
        for (int q = 0; q < qmax; ++q) {
            acc[p + q] += wp * (int64_t)u_norm[q];
        }
    }

    int32_t *dst = &wu_s16[(size_t)idx * S];
    int64_t cw = (acc[S] + (acc[S] >= 0 ? 32768LL : -32768LL)) >> 16;
    for (int s = S - 1; s >= 1; --s) {
        int64_t v = acc[s] + cw;
        int64_t q = v >> 16;
        int64_t r = v - (q << 16);
        if (r > 32767) { r -= 65536; q += 1; }
        else if (r < -32768) { r += 65536; q -= 1; }
        dst[s] = (int32_t)r;
        cw = q;
    }
    dst[0] = (int32_t)(acc[0] + cw);
}

/* Normalización periódica de Z_acc[total, S + 1] en base balanceada 2^16 */
__global__ void k_normalize_acc_s16(int total, int S_plus1, int64_t *acc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t *a = &acc[(size_t)idx * S_plus1];
    int64_t carry = 0;
    for (int s = S_plus1 - 1; s >= 1; --s) {
        int64_t v = a[s] + carry;
        int64_t q = v >> 16;
        int64_t r = v - (q << 16);
        if (r > 32767) { r -= 65536; q += 1; }
        else if (r < -32768) { r += 65536; q -= 1; }
        a[s] = r;
        carry = q;
    }
    a[0] += carry;
}

/* Normalización final Z_acc[total, S + 1] -> Z_out[total, S] (int32_t balanceado) */
__global__ void k_finalize_Z_s16(int total, int S, const int64_t *acc, int32_t *out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t *a = &acc[(size_t)idx * (S + 1)];
    int32_t *dst = &out[(size_t)idx * S];
    int64_t g_val = a[S];
    int64_t carry = (g_val + (g_val >= 0 ? 32768LL : -32768LL)) >> 16;
    for (int s = S - 1; s >= 1; --s) {
        int64_t v = a[s] + carry;
        int64_t q = v >> 16;
        int64_t r = v - (q << 16);
        if (r > 32767) { r -= 65536; q += 1; }
        else if (r < -32768) { r += 65536; q -= 1; }
        dst[s] = (int32_t)r;
        carry = q;
    }
    dst[0] = (int32_t)(a[0] + carry);
}

/* ============================================================================
 * Interfaz C exportada para host_arb.c (gestor de contexto GPU persistente)
 * ============================================================================ */
extern "C" {

typedef struct {
    cublasHandle_t cublas;
    int max_B;
    int max_N;
    int max_K;
    int max_W;
    int max_S;
    int k_blk;

    uint64_t *d_invx;
    int      *d_n_act;
    int      *d_n_top;
    int      *d_k_act;
    uint64_t *d_raw_j;
    int32_t  *d_raw_shift;
    uint64_t *d_raw_j0;
    uint64_t *d_raw_j1;
    int32_t  *d_shift0;
    int32_t  *d_shift1;

    uint64_t *d_mant_scale;
    int8_t   *d_mant_neg;
    int32_t  *d_e_sc_m_ref;
    uint64_t *d_fac_u64;
    int32_t  *d_Phi_s16;

    int32_t  *d_Y_s16;
    int32_t  *d_w_s16;
    int64_t  *d_u_acc;
    int32_t  *d_wu_s16;
    int64_t  *d_Z_acc;
    int32_t  *d_Z_out;

    cuDoubleComplex *d_Af;
    cuDoubleComplex *d_Yf;
    cuDoubleComplex *d_Uf;
    cuDoubleComplex *d_Wf;
    cuDoubleComplex *d_Ztf;

    unsigned long long *d_max_frac_bits;
} GpuCtx;

static GpuCtx g_ctx = {0};

int gpu_ctx_init(int max_B, int max_N, int max_K, int max_W, int max_S, int k_blk) {
    if (init_fft_constants_gpu() != 0) return -1;
    if (g_ctx.cublas != NULL) {
        /* Liberar previo si cambian dimensiones */
        if (g_ctx.max_B >= max_B && g_ctx.max_N >= max_N && g_ctx.max_K >= max_K &&
            g_ctx.max_W >= max_W && g_ctx.max_S >= max_S && g_ctx.k_blk == k_blk) {
            return 0;
        }
        cublasDestroy(g_ctx.cublas);
        cudaFree(g_ctx.d_invx); cudaFree(g_ctx.d_n_act); cudaFree(g_ctx.d_n_top); cudaFree(g_ctx.d_k_act);
        cudaFree(g_ctx.d_raw_j); cudaFree(g_ctx.d_raw_shift);
        cudaFree(g_ctx.d_raw_j0); cudaFree(g_ctx.d_raw_j1);
        cudaFree(g_ctx.d_shift0); cudaFree(g_ctx.d_shift1);
        cudaFree(g_ctx.d_mant_scale); cudaFree(g_ctx.d_mant_neg); cudaFree(g_ctx.d_e_sc_m_ref);
        cudaFree(g_ctx.d_fac_u64); cudaFree(g_ctx.d_Phi_s16);
        cudaFree(g_ctx.d_Y_s16); cudaFree(g_ctx.d_w_s16);
        cudaFree(g_ctx.d_u_acc); cudaFree(g_ctx.d_wu_s16);
        cudaFree(g_ctx.d_Z_acc); cudaFree(g_ctx.d_Z_out);
        cudaFree(g_ctx.d_Af); cudaFree(g_ctx.d_Yf); cudaFree(g_ctx.d_Uf);
        cudaFree(g_ctx.d_Wf); cudaFree(g_ctx.d_Ztf);
        cudaFree(g_ctx.d_max_frac_bits);
        memset(&g_ctx, 0, sizeof(g_ctx));
    }

    CUBLAS_CHECK(cublasCreate(&g_ctx.cublas));
    CUBLAS_CHECK(cublasSetMathMode(g_ctx.cublas, CUBLAS_DEFAULT_MATH));

    g_ctx.max_B = max_B;
    g_ctx.max_N = max_N;
    g_ctx.max_K = max_K;
    g_ctx.max_W = max_W;
    g_ctx.max_S = max_S;
    g_ctx.k_blk = k_blk;

    int max_NF = MAX_NFFT / 2 + 1;
    CUDA_CHECK(cudaMalloc(&g_ctx.d_invx, sizeof(uint64_t) * (size_t)max_B * max_W));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_n_act, sizeof(int) * max_B));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_n_top, sizeof(int) * max_B));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_k_act, sizeof(int) * max_B));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_raw_j, sizeof(uint64_t) * (size_t)max_B * max_N * max_W));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_raw_shift, sizeof(int32_t) * (size_t)max_B * max_N));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_raw_j0, sizeof(uint64_t) * (size_t)max_B * max_W));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_raw_j1, sizeof(uint64_t) * (size_t)max_B * max_W));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_shift0, sizeof(int32_t) * max_B));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_shift1, sizeof(int32_t) * max_B));

    CUDA_CHECK(cudaMalloc(&g_ctx.d_mant_scale, sizeof(uint64_t) * (size_t)max_B * max_W));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_mant_neg, sizeof(int8_t) * max_B));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_e_sc_m_ref, sizeof(int32_t) * max_B));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_fac_u64, sizeof(uint64_t) * (size_t)max_N * max_W));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_Phi_s16, sizeof(int32_t) * (size_t)max_B * max_N * max_S));

    CUDA_CHECK(cudaMalloc(&g_ctx.d_Y_s16, sizeof(int32_t) * (size_t)max_N * max_K * max_S));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_w_s16, sizeof(int32_t) * (size_t)max_B * max_S));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_u_acc, sizeof(int64_t) * (size_t)max_B * max_K * (max_S + 1)));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_wu_s16, sizeof(int32_t) * (size_t)max_B * max_K * max_S));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_Z_acc, sizeof(int64_t) * (size_t)max_N * max_K * (max_S + 1)));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_Z_out, sizeof(int32_t) * (size_t)max_N * max_K * max_S));

    CUDA_CHECK(cudaMalloc(&g_ctx.d_Af, sizeof(cuDoubleComplex) * (size_t)max_NF * max_B * k_blk));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_Yf, sizeof(cuDoubleComplex) * (size_t)max_NF * k_blk * max_K));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_Uf, sizeof(cuDoubleComplex) * (size_t)max_NF * max_B * max_K));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_Wf, sizeof(cuDoubleComplex) * (size_t)max_NF * max_B * max_K));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_Ztf, sizeof(cuDoubleComplex) * (size_t)max_NF * k_blk * max_K));
    CUDA_CHECK(cudaMalloc(&g_ctx.d_max_frac_bits, sizeof(unsigned long long)));
    return 0;
}

int gpu_prepare_pass(
    int N_modes, int K_cols, int W, int S, int S_y,
    const uint64_t *h_fac_u64,
    const int32_t  *h_Y_s16
) {
    CUDA_CHECK(cudaMemcpy(g_ctx.d_fac_u64, h_fac_u64, sizeof(uint64_t) * (size_t)N_modes * W, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ctx.d_Y_s16, h_Y_s16, sizeof(int32_t) * (size_t)N_modes * K_cols * S_y, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(g_ctx.d_Z_acc, 0, sizeof(int64_t) * (size_t)N_modes * K_cols * (S + 1)));
    unsigned long long zero_u = 0ULL;
    CUDA_CHECK(cudaMemcpy(g_ctx.d_max_frac_bits, &zero_u, sizeof(unsigned long long), cudaMemcpyHostToDevice));
    return 0;
}

int gpu_run_miller_batch(
    int B, int W, int k_stride, int parity,
    const uint64_t *h_invx,
    const int *h_n_act,
    const int *h_n_top,
    const int *h_k_act,
    uint64_t *h_raw_j0,
    uint64_t *h_raw_j1,
    int32_t  *h_shift0,
    int32_t  *h_shift1
) {
    CUDA_CHECK(cudaMemcpy(g_ctx.d_invx, h_invx, sizeof(uint64_t) * (size_t)B * W, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ctx.d_n_act, h_n_act, sizeof(int) * B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ctx.d_n_top, h_n_top, sizeof(int) * B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ctx.d_k_act, h_k_act, sizeof(int) * B, cudaMemcpyHostToDevice));

    int tpb = 32;
    int blocks = (B + tpb - 1) / tpb;
    k_miller_bessel_u64<<<blocks, tpb>>>(
        B, W, k_stride, parity,
        g_ctx.d_invx, g_ctx.d_n_act, g_ctx.d_n_top,
        g_ctx.d_raw_j, g_ctx.d_raw_shift,
        g_ctx.d_raw_j0, g_ctx.d_raw_j1, g_ctx.d_shift0, g_ctx.d_shift1
    );
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_raw_j0, g_ctx.d_raw_j0, sizeof(uint64_t) * (size_t)B * W, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_raw_j1, g_ctx.d_raw_j1, sizeof(uint64_t) * (size_t)B * W, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_shift0, g_ctx.d_shift0, sizeof(int32_t) * B, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_shift1, g_ctx.d_shift1, sizeof(int32_t) * B, cudaMemcpyDeviceToHost));
    return 0;
}

int gpu_accumulate_batch_fft_zgemm(
    int B, int k_stride, int K_cols, int W, int S, int S_y, int Nfft,
    const uint64_t *h_mant_scale,
    const int8_t   *h_mant_neg,
    const int32_t  *h_e_sc_m_ref,
    const int32_t  *h_w_s16,
    int do_norm_Z,
    int N_modes
) {
    CUDA_CHECK(cudaMemcpy(g_ctx.d_mant_scale, h_mant_scale, sizeof(uint64_t) * (size_t)B * W, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ctx.d_mant_neg, h_mant_neg, sizeof(int8_t) * B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ctx.d_e_sc_m_ref, h_e_sc_m_ref, sizeof(int32_t) * B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ctx.d_w_s16, h_w_s16, sizeof(int32_t) * (size_t)B * S, cudaMemcpyHostToDevice));

    /* 1. Escalar y empaquetar Phi_s16[B, k_stride, S] */
    size_t tot_phi = (size_t)B * k_stride;
    int tpb = 256;
    k_scale_and_pack_phi_s16<<<(int)((tot_phi + tpb - 1) / tpb), tpb>>>(
        B, W, S, k_stride,
        g_ctx.d_k_act, g_ctx.d_raw_j, g_ctx.d_raw_shift,
        g_ctx.d_mant_scale, g_ctx.d_mant_neg, g_ctx.d_e_sc_m_ref,
        g_ctx.d_fac_u64, g_ctx.d_Phi_s16
    );
    CUDA_CHECK(cudaGetLastError());

    int NF = Nfft / 2 + 1;
    int k_blk = g_ctx.k_blk;
    cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
    cuDoubleComplex zero_z = make_cuDoubleComplex(0.0, 0.0);

    /* 2. Forward: u_acc[B, K_cols, S+1] = sum_tiles Phi_tile * Y_tile */
    CUDA_CHECK(cudaMemset(g_ctx.d_u_acc, 0, sizeof(int64_t) * (size_t)B * K_cols * (S + 1)));

    for (int k0 = 0; k0 < k_stride; k0 += k_blk) {
        int kk = (k0 + k_blk <= k_stride) ? k_blk : (k_stride - k0);
        size_t n_pairs_phi = ((size_t)B * kk + 1) >> 1;
        k_rfft_pack_2d<<<(int)((n_pairs_phi + tpb - 1) / tpb), tpb>>>(
            B, kk, k_stride, k0, S, S, Nfft, g_ctx.d_Phi_s16, g_ctx.d_Af
        );
        size_t n_pairs_y = ((size_t)kk * K_cols + 1) >> 1;
        k_rfft_pack_2d<<<(int)((n_pairs_y + tpb - 1) / tpb), tpb>>>(
            kk, K_cols, K_cols, 0, S_y, S_y, Nfft,
            &g_ctx.d_Y_s16[(size_t)k0 * K_cols * S_y], g_ctx.d_Yf
        );
        /* Row-Major U(B x K) = Phi(B x kk) * Y(kk x K)  <=> Col-Major U^T(K x B) = Y^T(K x kk) * Phi^T(kk x B) */
        CUBLAS_CHECK(cublasZgemmStridedBatched(
            g_ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            K_cols, B, kk,
            &alpha,
            g_ctx.d_Yf, K_cols, (long long)kk * K_cols,
            g_ctx.d_Af, kk, (long long)B * kk,
            &zero_z,
            g_ctx.d_Uf, K_cols, (long long)B * K_cols,
            NF
        ));
        int tot_u = B * K_cols;
        k_irfft_round_add_i64<<<(tot_u + tpb - 1) / tpb, tpb>>>(
            tot_u, S + 1, Nfft, 0, g_ctx.d_Uf, g_ctx.d_u_acc, g_ctx.d_max_frac_bits
        );
    }

    /* 3. Normalizar u_acc y multiplicar por w_s16[b] -> wu_s16[B, K_cols, S] + RFFT(WU) */
    int tot_u = B * K_cols;
    k_norm_u_and_mul_w_s16<<<(tot_u + tpb - 1) / tpb, tpb>>>(
        B, K_cols, S, g_ctx.d_u_acc, g_ctx.d_w_s16, g_ctx.d_wu_s16
    );
    size_t n_pairs_wu = ((size_t)B * K_cols + 1) >> 1;
    k_rfft_pack_2d<<<(int)((n_pairs_wu + tpb - 1) / tpb), tpb>>>(
        B, K_cols, K_cols, 0, S, S, Nfft, g_ctx.d_wu_s16, g_ctx.d_Wf
    );

    /* 4. Backward: Z_acc[k0..k0+kk, K_cols, S+1] += Phi_tile^T * WU */
    for (int k0 = 0; k0 < k_stride; k0 += k_blk) {
        int kk = (k0 + k_blk <= k_stride) ? k_blk : (k_stride - k0);
        size_t n_pairs_phi = ((size_t)B * kk + 1) >> 1;
        k_rfft_pack_2d<<<(int)((n_pairs_phi + tpb - 1) / tpb), tpb>>>(
            B, kk, k_stride, k0, S, S, Nfft, g_ctx.d_Phi_s16, g_ctx.d_Af
        );
        /* Row-Major Z(kk x K) = Phi^T(kk x B) * WU(B x K)
         * <=> Col-Major Z^T(K x kk) = WU^T(K x B) * (Phi^T)^T(B x kk)
         * IMPORTANTE: CUBLAS_OP_T (transpuesta algebraica SIN conjugar!) */
        CUBLAS_CHECK(cublasZgemmStridedBatched(
            g_ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            K_cols, kk, B,
            &alpha,
            g_ctx.d_Wf, K_cols, (long long)B * K_cols,
            g_ctx.d_Af, kk, (long long)B * kk,
            &zero_z,
            g_ctx.d_Ztf, K_cols, (long long)kk * K_cols,
            NF
        ));
        int tot_zt = kk * K_cols;
        k_irfft_round_add_i64<<<(tot_zt + tpb - 1) / tpb, tpb>>>(
            tot_zt, S + 1, Nfft, (size_t)k0 * K_cols, g_ctx.d_Ztf, g_ctx.d_Z_acc, g_ctx.d_max_frac_bits
        );
    }

    if (do_norm_Z) {
        int tot_z = N_modes * K_cols;
        k_normalize_acc_s16<<<(tot_z + tpb - 1) / tpb, tpb>>>(tot_z, S + 1, g_ctx.d_Z_acc);
    }
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

int gpu_finalize_pass(int N_modes, int K_cols, int S, int32_t *h_Z_out, double *out_max_frac) {
    int tot_z = N_modes * K_cols;
    int tpb = 256;
    k_finalize_Z_s16<<<(tot_z + tpb - 1) / tpb, tpb>>>(tot_z, S, g_ctx.d_Z_acc, g_ctx.d_Z_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_Z_out, g_ctx.d_Z_out, sizeof(int32_t) * (size_t)tot_z * S, cudaMemcpyDeviceToHost));
    unsigned long long bits = 0ULL;
    CUDA_CHECK(cudaMemcpy(&bits, g_ctx.d_max_frac_bits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    union { unsigned long long u; double d; } conv;
    conv.u = bits;
    *out_max_frac = conv.d;
    return 0;
}

/* Auto-test rápido bit-a-bit del kernel GPU FFT-128 + ZGEMM en base 2^16 */
int gpu_self_test_fft_zgemm(double *out_max_frac) {
    const int B = 64, kk = 128, K_cols = 16, S = 56, Nfft = 128;
    if (gpu_ctx_init(B, kk, K_cols, 16, S, kk) != 0) return -1;

    int32_t *hA = (int32_t *)malloc(sizeof(int32_t) * (size_t)B * kk * S);
    int32_t *hY = (int32_t *)malloc(sizeof(int32_t) * (size_t)kk * K_cols * S);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < (size_t)B * kk * S; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        hA[i] = (int32_t)((uint32_t)(rng >> 48) - 32768);
    }
    for (size_t i = 0; i < (size_t)kk * K_cols * S; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        hY[i] = (int32_t)((uint32_t)(rng >> 48) - 32768);
    }

    CUDA_CHECK(cudaMemcpy(g_ctx.d_Phi_s16, hA, sizeof(int32_t) * (size_t)B * kk * S, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ctx.d_Y_s16, hY, sizeof(int32_t) * (size_t)kk * K_cols * S, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(g_ctx.d_u_acc, 0, sizeof(int64_t) * (size_t)B * K_cols * (S + 1)));
    unsigned long long z0 = 0ULL;
    CUDA_CHECK(cudaMemcpy(g_ctx.d_max_frac_bits, &z0, sizeof(unsigned long long), cudaMemcpyHostToDevice));

    int NF = Nfft / 2 + 1, tpb = 256;
    k_rfft_pack_2d<<<(int)(((size_t)B * kk + 1) / 2 + tpb - 1) / tpb, tpb>>>(B, kk, kk, 0, S, S, Nfft, g_ctx.d_Phi_s16, g_ctx.d_Af);
    k_rfft_pack_2d<<<(int)(((size_t)kk * K_cols + 1) / 2 + tpb - 1) / tpb, tpb>>>(kk, K_cols, K_cols, 0, S, S, Nfft, g_ctx.d_Y_s16, g_ctx.d_Yf);
    cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0), zero_z = make_cuDoubleComplex(0.0, 0.0);
    CUBLAS_CHECK(cublasZgemmStridedBatched(
        g_ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N, K_cols, B, kk, &alpha,
        g_ctx.d_Yf, K_cols, (long long)kk * K_cols,
        g_ctx.d_Af, kk, (long long)B * kk,
        &zero_z, g_ctx.d_Uf, K_cols, (long long)B * K_cols, NF
    ));
    k_irfft_round_add_i64<<<(B * K_cols + tpb - 1) / tpb, tpb>>>(B * K_cols, S + 1, Nfft, 0, g_ctx.d_Uf, g_ctx.d_u_acc, g_ctx.d_max_frac_bits);

    int64_t *hU = (int64_t *)malloc(sizeof(int64_t) * (size_t)B * K_cols * (S + 1));
    CUDA_CHECK(cudaMemcpy(hU, g_ctx.d_u_acc, sizeof(int64_t) * (size_t)B * K_cols * (S + 1), cudaMemcpyDeviceToHost));
    unsigned long long bits = 0ULL;
    CUDA_CHECK(cudaMemcpy(&bits, g_ctx.d_max_frac_bits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    union { unsigned long long u; double d; } conv;
    conv.u = bits;
    *out_max_frac = conv.d;

    int mism = 0;
    for (int i = 0; i < 4; ++i) {
        for (int c = 0; c < 4; ++c) {
            for (int s = 0; s <= S; ++s) {
                int64_t ex = 0;
                int p0 = (s >= S ? s - S + 1 : 0);
                int p1 = (s < S ? s : S - 1);
                for (int k = 0; k < kk; ++k) {
                    const int32_t *ak = &hA[((size_t)i * kk + k) * S];
                    const int32_t *yk = &hY[((size_t)k * K_cols + c) * S];
                    for (int p = p0; p <= p1; ++p) ex += (int64_t)ak[p] * (int64_t)yk[s - p];
                }
                if (hU[((size_t)i * K_cols + c) * (S + 1) + s] != ex) mism++;
            }
        }
    }
    free(hU); free(hY); free(hA);
    return mism;
}

} /* extern "C" */
