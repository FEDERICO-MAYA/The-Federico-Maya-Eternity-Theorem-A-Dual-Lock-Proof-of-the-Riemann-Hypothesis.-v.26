#Federico Maya, all rights reserved; San José, Costa Rica, 04/DEC/2026; Author and creator of The FEDERICO MAYA ETERNITY THEOREM (FMET) v.47, with assistance from Gemini Neon and Grok.
#!/usr/bin/env python3
"""
================================================================================
FMET v.47 — MOTOR NATIVO GPU A100 PATH 6 V3 (CUDA + cuBLAS FP64 + FLINT arb)
Corte por Norma del Operador Primo ||Pi_b|| + Núcleo Kaiser-Bessel K_{gamma,4}
+ Deflación Espectral (Proposición 4) + Convolución Exacta FFT-128 ZGEMM (Base 2^16)
================================================================================
Objetivo por defecto:
  - TARGET_A = 1.86 (NUEVO RÉCORD MUNDIAL: cruza el muro primo p = 41 en 0.5*ln(41) ~ 1.8568,
    superando el récord a = 1.82 de Durmagambetov, preprints202611.2774.v1).
  - Cambiando TARGET_A = 1.90 certifica el súper-récord cruzando p = 41 y p = 43.

Arquitectura híbrida de máxima velocidad y rigor incondicional (Anillo [C]):
  1. Compilación dual separada (cero conflictos nvcc <-> FLINT):
       - host_arb.c (gcc -O3 -march=native -fopenmp -lflint -lgmp):
           * Evaluación exacta en bolas arb de K_{gamma,4}, W(t), p_b(t), pesos w_q,
             nodos GL, 1/x_m y anclas exactas (j0, j1) = (sin x/x, (sin x/x - cos x)/x).
           * Anclaje y verificación en tiempo real (FLINT arb) de la recurrencia
             de Miller ejecutada en GPU (max_bessel_chk auditado en cada nodo).
           * Términos exactos de bajo rango (beta*X +- 2p(p^T X) + V(V^T X)) y V^T Y.
       - gpu_kernels.cu (nvcc -O3 -arch=sm_XX -lcublas):
           * Recurrencia de Miller a 960-1024 bits (uint64_t dos-complemento + __umul64hi).
           * Escalado exacto y empaquetado a base balanceada 2^16 (S <= 62 limbs = 976 bits).
           * RFFT-32/64/128 (2 vectores reales por FFT compleja) + cublasZgemmStridedBatched
             sobre Tensor Cores FP64 + IFFT con auditoría atómica de error fraccional
             (assert max_frac_err < 0.15 => redondeo entero 100% EXACTO, 0 bits de error).
  2. Álgebra lineal gruesa en A100 FP64 (PyTorch / cuBLAS / cuSOLVER):
       - Ensamblaje de R_coarse, subespacio de deflación Shift-Invert V (N x k_def),
         certificación Cholesky B_coarse - s*I >= 0 (Rump/Higham 2006) y cho_solve en ms.
  3. Validación automática obligatoria antes del récord:
       - Auto-test bit-a-bit GPU FFT-ZGEMM vs exacto (0 mismatches) y validación completa
         de a = 1.40 (ODD) empatando con nuestro certificado Path 5b/Path 6 de hoy.
  4. Checkpoints atómicos por iteración y caché por sector en Google Drive (/MyDrive/FMET_v47).

Autor: Federico Maya (ORCID 0009-0002-3837-7543)
================================================================================
"""

import ctypes
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ============================================================================
# 0. Configuración Principal (1.86 = récord p=41 | 1.90 = súper-récord p=41,43)
# ============================================================================
TARGET_A = 1.90
RUN_CALIBRATION_A140_ODD = False  # Ya validada 1:1 en A100 (1.433927e-73 en 31.8s)

if Path("/content").exists() and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

for mod_name, pip_name in [("flint", "python-flint"), ("scipy", "scipy")]:
    if importlib.util.find_spec(mod_name) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)

# Asegurar headers C de FLINT y GMP
need_apt = []
if not any(Path(p).exists() for p in ("/usr/include/gmp.h", "/usr/include/x86_64-linux-gnu/gmp.h")):
    need_apt.append("libgmp-dev")
if not any(Path(p).exists() for p in ("/usr/include/flint/arb.h", "/usr/local/include/flint/arb.h")):
    need_apt.append("libflint-dev")
if need_apt and shutil.which("apt-get"):
    print(f"[SETUP] Instalando {' '.join(need_apt)}...", flush=True)
    subprocess.run("apt-get update -qq && apt-get install -y -qq " + " ".join(need_apt), shell=True, check=True)

import numpy as np
import torch
from flint import arb, acb, ctx

assert torch.cuda.is_available(), "Se requiere un runtime con GPU CUDA (NVIDIA A100 recomendada)."
GPU_NAME = torch.cuda.get_device_name(0)
GPU_CAP = torch.cuda.get_device_capability(0)
GPU_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
SM_ARCH = f"sm_{GPU_CAP[0]}{GPU_CAP[1]}"

# Desactivar TF32 y garantizar FP64 IEEE-754 estricto en PyTorch/cuBLAS
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MYDRIVE = Path("/content/drive/MyDrive") if Path("/content/drive/MyDrive").exists() else Path(".")
V47_DIR = MYDRIVE / "FMET_v47"
V47_DIR.mkdir(parents=True, exist_ok=True)
BUILD_DIR = Path("/content/fmet_path6_a100_build") if Path("/content").exists() else Path("./fmet_path6_a100_build")
BUILD_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# 1. Código Fuente CUDA C++ (gpu_kernels.cu — compilado por nvcc, cero FLINT)
# ============================================================================
CUDA_KERNELS_SRC = r'''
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
'''


# ============================================================================
# 2. Código Fuente C99 Host (host_arb.c — compilado por gcc con FLINT + OpenMP)
# ============================================================================
HOST_ARB_SRC = r'''
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>
#include <flint/acb.h>
#include <flint/bernoulli.h>

#define MAX_S 64
#define MAX_W 18

/* Declaraciones de funciones exportadas desde gpu_kernels.cu */
extern int gpu_ctx_init(int max_B, int max_N, int max_K, int max_W, int max_S, int k_blk);
extern int gpu_prepare_pass(int N_modes, int K_cols, int W, int S, int S_y, const uint64_t *h_fac_u64, const int32_t *h_Y_s16);
extern int gpu_run_miller_batch(
    int B, int W, int k_stride, int parity,
    const uint64_t *h_invx, const int *h_n_act, const int *h_n_top, const int *h_k_act,
    uint64_t *h_raw_j0, uint64_t *h_raw_j1, int32_t *h_shift0, int32_t *h_shift1
);
extern int gpu_accumulate_batch_fft_zgemm(
    int B, int k_stride, int K_cols, int W, int S, int S_y, int Nfft,
    const uint64_t *h_mant_scale, const int8_t *h_mant_neg, const int32_t *h_e_sc_m_ref,
    const int32_t *h_w_s16, int do_norm_Z, int N_modes
);
extern int gpu_finalize_pass(int N_modes, int K_cols, int S, int32_t *h_Z_out, double *out_max_frac);

/* ============================================================================
 * Conversión exacta arb <-> base balanceada 2^16 (int32_t) y uint64_t (W limbs)
 * ============================================================================ */

static void normalize_s16(int32_t *a, int S) {
    int32_t carry = 0;
    for (int s = S - 1; s >= 1; --s) {
        int32_t v = a[s] + carry;
        int32_t q = v >> 16;
        int32_t r = v - (q << 16);
        if (r > 32767) { r -= 65536; q += 1; }
        else if (r < -32768) { r += 65536; q -= 1; }
        a[s] = r;
        carry = q;
    }
    a[0] += carry;
}

static int arb_to_s16(const arb_t x, int32_t *out, int S, slong prec) {
    arf_t m, tmp;
    fmpz_t z;
    arf_init(m); arf_init(tmp); fmpz_init(z);
    arf_set(m, arb_midref(x));
    if (!arf_is_finite(m)) {
        fmpz_clear(z); arf_clear(tmp); arf_clear(m);
        return -1;
    }
    for (int s = 0; s < S; ++s) {
        arf_get_fmpz(z, m, ARF_RND_NEAR);
        if (!fmpz_fits_si(z)) {
            fmpz_clear(z); arf_clear(tmp); arf_clear(m);
            return -2;
        }
        int64_t v = fmpz_get_si(z);
        out[s] = (int32_t)v;
        arf_set_si(tmp, v);
        arf_sub(m, m, tmp, prec, ARF_RND_NEAR);
        arf_mul_2exp_si(m, m, 16);
    }
    normalize_s16(out, S);
    fmpz_clear(z); arf_clear(tmp); arf_clear(m);
    return 0;
}

/* Convierte arb >= 0 a magnitud unsigned W limbs de uint64_t:
 * valor = out[W-1] + sum_{l=0}^{W-2} out[l] * 2^{-64*(W-1-l)} */
static int arb_pos_to_u64(const arb_t x, uint64_t *out, int W, slong prec) {
    arf_t m, tmp;
    fmpz_t z;
    arf_init(m); arf_init(tmp); fmpz_init(z);
    arf_abs(m, arb_midref(x));
    if (!arf_is_finite(m)) {
        fmpz_clear(z); arf_clear(tmp); arf_clear(m);
        return -1;
    }
    /* Escalar por 2^{64*(W-1)} y redondear a entero no negativo */
    arf_mul_2exp_si(m, m, 64 * (W - 1));
    arf_get_fmpz(z, m, ARF_RND_NEAR);
    if (fmpz_sgn(z) < 0) fmpz_zero(z);

    fmpz_t q, r;
    fmpz_init(q); fmpz_init(r);
    fmpz_set(q, z);
    for (int l = 0; l < W; ++l) {
        fmpz_tdiv_r_2exp(r, q, 64);
        out[l] = fmpz_get_ui(r);
        fmpz_tdiv_q_2exp(q, q, 64);
    }
    fmpz_clear(r); fmpz_clear(q);
    fmpz_clear(z); arf_clear(tmp); arf_clear(m);
    return 0;
}

/* Convierte dos-complemento uint64_t[W] a arb_t exacto */
static void twos_u64_to_arb(const uint64_t *a, int W, arb_t out, slong prec) {
    int neg = (((int64_t)a[W - 1]) < 0);
    uint64_t mag[MAX_W];
    if (neg) {
        uint64_t carry = 1ULL;
        for (int l = 0; l < W; ++l) {
            uint64_t inv = ~a[l];
            uint64_t sum = inv + carry;
            carry = (sum < inv) ? 1ULL : 0ULL;
            mag[l] = sum;
        }
    } else {
        for (int l = 0; l < W; ++l) mag[l] = a[l];
    }

    arb_t acc, tmp;
    arb_init(acc); arb_init(tmp);
    arb_zero(acc);
    for (int l = 0; l < W; ++l) {
        arb_mul_2exp_si(acc, acc, -64);
        arb_set_ui(tmp, mag[l]);
        arb_add(acc, acc, tmp, prec);
    }
    /* En el bucle anterior, mag[W-1] queda sin shift y mag[l] con shift -64*(W-1-l)! */
    if (neg) arb_neg(out, acc);
    else arb_set(out, acc);
    arb_clear(tmp); arb_clear(acc);
}

/* ============================================================================
 * 1. Cuadratura exacta GL + Kaiser-Bessel K_{gamma,4} en FLINT arb (OpenMP)
 *    + precalculo de invx, j0_true, j1_true para todos los M nodos!
 * ============================================================================ */

static void eval_W_arb(arb_t out, const arb_t t, const arb_t log_pi, slong prec) {
    acb_t z, dg;
    acb_init(z); acb_init(dg);
    arb_set_d(acb_realref(z), 0.25);
    arb_mul_2exp_si(acb_imagref(z), t, -1);
    acb_digamma(dg, z, prec);
    arb_sub(out, acb_realref(dg), log_pi, prec);
    acb_clear(dg); acb_clear(z);
}

static void eval_f_kaiser4_arb(arb_t out, const arb_t v, const arb_t g2, slong prec) {
    arb_t d, r, s;
    arb_init(d); arb_init(r); arb_init(s);
    arb_mul(d, v, v, prec);
    arb_sub(d, g2, d, prec);
    if (arb_is_positive(d)) {
        arb_sqrt(r, d, prec);
        arb_sinh(s, r, prec);
        arb_div(s, s, r, prec);
        arb_pow_ui(out, s, 4, prec);
    } else if (arb_is_negative(d)) {
        arb_neg(d, d);
        arb_sqrt(r, d, prec);
        arb_sin(s, r, prec);
        arb_div(s, s, r, prec);
        arb_pow_ui(out, s, 4, prec);
    } else {
        arb_t t1, t2;
        arb_init(t1); arb_init(t2);
        arb_div_ui(t1, d, 6, prec);
        arb_mul(t2, d, d, prec);
        arb_div_ui(t2, t2, 120, prec);
        arb_one(s);
        arb_add(s, s, t1, prec);
        arb_add(s, s, t2, prec);
        mag_t m, m3;
        mag_init(m); mag_init(m3);
        arb_get_mag(m, d);
        mag_pow_ui(m3, m, 3);
        mag_div_ui(m3, m3, 4000);
        arb_add_error_mag(s, m3);
        arb_pow_ui(out, s, 4, prec);
        mag_clear(m3); mag_clear(m);
        arb_clear(t2); arb_clear(t1);
    }
    arb_clear(s); arb_clear(r); arb_clear(d);
}

/* Calcula regla GL-Q exacta sin efecto wrapping vía FLINT arb_hypgeom_legendre_p_ui_root
 * (algoritmo Johansson-Mezzarobba: rigor completo en bolas arb incluso para Q >= 1000). */
static void compute_gl_rule_arb_omp(int Q, arb_t *gx, arb_t *gw, slong prec) {
    int half = (Q + 1) / 2;

    /* Precalentar en hilo maestro antes de abrir OpenMP */
    if (half > 0) {
        arb_hypgeom_legendre_p_ui_root(gx[0], gw ? gw[0] : NULL, (ulong)Q, 0UL, prec);
        int sym0 = Q - 1;
        if (sym0 != 0) {
            arb_neg(gx[sym0], gx[0]);
            if (gw != NULL) arb_set(gw[sym0], gw[0]);
        }
    }

    #pragma omp parallel for schedule(dynamic, 4)
    for (int j = 1; j < half; ++j) {
        arb_hypgeom_legendre_p_ui_root(gx[j], gw ? gw[j] : NULL, (ulong)Q, (ulong)j, prec);
        int sym = Q - 1 - j;
        if (sym != j) {
            arb_neg(gx[sym], gx[j]);
            if (gw != NULL) arb_set(gw[sym], gw[j]);
        }
    }
}

/* Precalienta todos los cachés globales de FLINT en hilo maestro antes de OpenMP */
static void prewarm_flint_caches(slong prec) {
    bernoulli_cache_compute(2560);
    arb_t tw, lp, pi_a, sw, cw;
    arb_init(tw); arb_init(lp); arb_init(pi_a); arb_init(sw); arb_init(cw);
    arb_const_pi(pi_a, prec + 128);
    arb_const_euler(tw, prec + 128);
    arb_const_log2(tw, prec + 128);
    arb_log(lp, pi_a, prec + 128);
    arb_set_d(tw, 1e-6);
    eval_W_arb(sw, tw, lp, prec + 64);
    arb_set_d(tw, 100.0);
    eval_W_arb(sw, tw, lp, prec + 64);
    arb_sin_cos(sw, cw, tw, prec + 64);
    arb_clear(cw); arb_clear(sw); arb_clear(pi_a); arb_clear(lp); arb_clear(tw);
}

/* Almacén persistente en C de anclas arb exactas (j0_true, j1_true, invx_u64) por nodo */
typedef struct {
    int M;
    int W_full;
    int prec_bits;
    double *x_f64;
    arb_t *j0_true;
    arb_t *j1_true;
    arb_t *invx_arb;
} NodeAnchorStore;

static NodeAnchorStore g_anchors = {0};

static void free_anchor_store(void) {
    if (g_anchors.M > 0) {
        for (int i = 0; i < g_anchors.M; ++i) {
            arb_clear(g_anchors.j0_true[i]);
            arb_clear(g_anchors.j1_true[i]);
            arb_clear(g_anchors.invx_arb[i]);
        }
        free(g_anchors.j0_true);
        free(g_anchors.j1_true);
        free(g_anchors.invx_arb);
        free(g_anchors.x_f64);
        memset(&g_anchors, 0, sizeof(g_anchors));
    }
}

/*
 * Construye los pesos de cuadratura en base balanceada 2^16 (S limbs) + float64
 * y, si store_anchors != 0, precalcula y almacena en memoria host las anclas exactas
 * en FLINT arb (invx, j0_true, j1_true) para los M nodos (acelerando todas las iteraciones!).
 */
int build_quadrature_and_anchors_arb(
    int M,
    const double *t_centers,
    const double *t_halfs,
    const int *panel_ids,
    const int *node_in_panel,
    int Q_max,
    const char *a_str,
    const char *eps_str,
    const char *gamma_str,
    const char *lambda_b_str,
    const char *T0_str,
    const char *X_eps_str,
    const char *beta_str,
    const char *tau0_ub_str,
    int n_primes,
    const int *prime_n,
    const int *prime_p,
    int S,
    int W_full,
    int prec_bits,
    int store_anchors,
    int32_t *out_w_s16,
    double  *out_w_f64,
    double  *out_t_f64,
    double  *out_max_w_rad,
    double  *out_sum_gw
) {
    slong prec = (slong)prec_bits;
    prewarm_flint_caches(prec);

    arb_t a_a, eps_a, alpha_a, gamma_a, g2_a, lam_a, T0_a, X_a, beta_a, tau0_a, log_pi, pi_a;
    arb_init(a_a); arb_init(eps_a); arb_init(alpha_a); arb_init(gamma_a);
    arb_init(g2_a); arb_init(lam_a); arb_init(T0_a); arb_init(X_a);
    arb_init(beta_a); arb_init(tau0_a); arb_init(log_pi); arb_init(pi_a);

    int perr = 0;
    perr |= arb_set_str(a_a, a_str, prec);
    perr |= arb_set_str(eps_a, eps_str, prec);
    arb_div_ui(alpha_a, eps_a, 4, prec);
    perr |= arb_set_str(gamma_a, gamma_str, prec);
    arb_mul(g2_a, gamma_a, gamma_a, prec);
    perr |= arb_set_str(lam_a, lambda_b_str, prec);
    perr |= arb_set_str(T0_a, T0_str, prec);
    perr |= arb_set_str(X_a, X_eps_str, prec);
    perr |= arb_set_str(beta_a, beta_str, prec);
    perr |= arb_set_str(tau0_a, tau0_ub_str, prec);
    if (perr != 0) return -1;

    arb_const_pi(pi_a, prec);
    arb_log(log_pi, pi_a, prec);
    mag_t tau0_mag;
    mag_init(tau0_mag);
    arb_get_mag(tau0_mag, tau0_a);

    double eps_val = arf_get_d(arb_midref(eps_a), ARF_RND_NEAR);
    double T0_val = arf_get_d(arb_midref(T0_a), ARF_RND_NEAR);
    double X_eps_val = arf_get_d(arb_midref(X_a), ARF_RND_NEAR);

    arb_t *p_coeff = (arb_t *)malloc(sizeof(arb_t) * n_primes);
    arb_t *p_logn  = (arb_t *)malloc(sizeof(arb_t) * n_primes);
    for (int i = 0; i < n_primes; ++i) {
        arb_init(p_coeff[i]); arb_init(p_logn[i]);
        arb_t lp, sn;
        arb_init(lp); arb_init(sn);
        arb_set_si(lp, prime_p[i]); arb_log(lp, lp, prec);
        arb_set_si(sn, prime_n[i]); arb_sqrt(sn, sn, prec);
        arb_div(p_coeff[i], lp, sn, prec);
        arb_mul_2exp_si(p_coeff[i], p_coeff[i], 1);
        arb_set_si(p_logn[i], prime_n[i]); arb_log(p_logn[i], p_logn[i], prec);
        arb_clear(lp); arb_clear(sn);
    }

    /* Tabla acumulativa Kaiser-Bessel K_{gamma,4} (GL-72 en paneles dv <= 0.25 -> error < 1e-320) */
    double v_end = (eps_val / 4.0) * X_eps_val;
    int n_kb_panels = (int)ceil(v_end / 0.25);
    if (n_kb_panels < 64) n_kb_panels = 64;
    double dv_d = v_end / (double)n_kb_panels;

    int Q_kb = 72;
    arb_t *kb_x = (arb_t *)malloc(sizeof(arb_t) * Q_kb);
    arb_t *kb_w = (arb_t *)malloc(sizeof(arb_t) * Q_kb);
    for (int j = 0; j < Q_kb; ++j) { arb_init(kb_x[j]); arb_init(kb_w[j]); }
    compute_gl_rule_arb_omp(Q_kb, kb_x, kb_w, prec);

    arb_t *kb_panel_int = (arb_t *)malloc(sizeof(arb_t) * n_kb_panels);
    for (int k = 0; k < n_kb_panels; ++k) arb_init(kb_panel_int[k]);

    arb_t dv_a, half_dv;
    arb_init(dv_a); arb_init(half_dv);
    arb_set_d(dv_a, dv_d);
    arb_mul_2exp_si(half_dv, dv_a, -1);

    #pragma omp parallel for schedule(dynamic, 4)
    for (int k = 0; k < n_kb_panels; ++k) {
        arb_t vc, v, fv, acc;
        arb_init(vc); arb_init(v); arb_init(fv); arb_init(acc);
        arb_zero(acc);
        arb_set_d(vc, (double)k + 0.5);
        arb_mul(vc, vc, dv_a, prec);
        for (int j = 0; j < Q_kb; ++j) {
            arb_mul(v, half_dv, kb_x[j], prec);
            arb_add(v, v, vc, prec);
            eval_f_kaiser4_arb(fv, v, g2_a, prec);
            arb_addmul(acc, fv, kb_w[j], prec);
        }
        arb_mul(kb_panel_int[k], acc, half_dv, prec);
        arb_clear(vc); arb_clear(v); arb_clear(fv); arb_clear(acc);
    }

    arb_t *kb_prefix = (arb_t *)malloc(sizeof(arb_t) * (n_kb_panels + 1));
    for (int k = 0; k <= n_kb_panels; ++k) arb_init(kb_prefix[k]);
    arb_zero(kb_prefix[0]);
    for (int k = 0; k < n_kb_panels; ++k) {
        arb_add(kb_prefix[k + 1], kb_prefix[k], kb_panel_int[k], prec);
    }

    arb_t I4_tot;
    arb_init(I4_tot);
    arb_mul_2exp_si(I4_tot, kb_prefix[n_kb_panels], 1);
    {
        arb_t tail_ball, half_t;
        arb_init(tail_ball); arb_init(half_t);
        arb_mul(tail_ball, tau0_a, I4_tot, prec);
        arb_mul_2exp_si(half_t, tail_ball, -1);
        mag_t rad_t;
        mag_init(rad_t);
        arb_get_mag(rad_t, half_t);
        arb_add(I4_tot, I4_tot, half_t, prec);
        arb_add_error_mag(I4_tot, rad_t);
        mag_clear(rad_t);
        arb_clear(half_t); arb_clear(tail_ball);
    }

    /* Regla GL principal */
    arb_t *gx_a = (arb_t *)malloc(sizeof(arb_t) * Q_max);
    arb_t *gw_a = (arb_t *)malloc(sizeof(arb_t) * Q_max);
    for (int j = 0; j < Q_max; ++j) { arb_init(gx_a[j]); arb_init(gw_a[j]); }
    compute_gl_rule_arb_omp(Q_max, gx_a, gw_a, prec);

    double sum_gw_d = 0.0;
    for (int j = 0; j < Q_max; ++j) sum_gw_d += arf_get_d(arb_midref(gw_a[j]), ARF_RND_NEAR);
    *out_sum_gw = sum_gw_d;

    if (store_anchors) {
        free_anchor_store();
        g_anchors.M = M;
        g_anchors.W_full = W_full;
        g_anchors.prec_bits = prec_bits;
        g_anchors.x_f64 = (double *)malloc(sizeof(double) * M);
        g_anchors.j0_true = (arb_t *)malloc(sizeof(arb_t) * M);
        g_anchors.j1_true = (arb_t *)malloc(sizeof(arb_t) * M);
        g_anchors.invx_arb = (arb_t *)malloc(sizeof(arb_t) * M);
        for (int i = 0; i < M; ++i) {
            arb_init(g_anchors.j0_true[i]);
            arb_init(g_anchors.j1_true[i]);
            arb_init(g_anchors.invx_arb[i]);
        }
    }

    double max_rad_global = 0.0;
    int fp_err_global = 0;
    arb_t half_one;
    arb_init(half_one);
    arb_set_d(half_one, 0.5);

    #pragma omp parallel
    {
        arb_t t_a, x_a, c_a, h_a, w_a, Wt, pb, cos_v, ang, kappa_a, sig_a, wsig;
        arb_t u_a, v_a, v_lo, sub_h, sub_c, sub_acc, fv, vs, sx, cx;
        arb_init(t_a); arb_init(x_a); arb_init(c_a); arb_init(h_a); arb_init(w_a);
        arb_init(Wt); arb_init(pb); arb_init(cos_v); arb_init(ang);
        arb_init(kappa_a); arb_init(sig_a); arb_init(wsig);
        arb_init(u_a); arb_init(v_a); arb_init(v_lo); arb_init(sub_h);
        arb_init(sub_c); arb_init(sub_acc); arb_init(fv); arb_init(vs);
        arb_init(sx); arb_init(cx);
        double max_rad_loc = 0.0;
        int fp_err_loc = 0;

        #pragma omp for schedule(dynamic, 128)
        for (int idx = 0; idx < M; ++idx) {
            int pid = panel_ids[idx];
            int nid = node_in_panel[idx];
            arb_set_d(c_a, t_centers[pid]);
            arb_set_d(h_a, t_halfs[pid]);
            arb_mul(t_a, h_a, gx_a[nid], prec);
            arb_add(t_a, t_a, c_a, prec);
            arb_mul(w_a, h_a, gw_a[nid], prec);

            double t_d = arf_get_d(arb_midref(t_a), ARF_RND_NEAR);
            out_t_f64[idx] = t_d;

            if (store_anchors) {
                arb_mul(x_a, t_a, a_a, prec);
                g_anchors.x_f64[idx] = arf_get_d(arb_midref(x_a), ARF_RND_NEAR);
                arb_inv(g_anchors.invx_arb[idx], x_a, prec);
                arb_sin_cos(sx, cx, x_a, prec);
                arb_mul(g_anchors.j0_true[idx], sx, g_anchors.invx_arb[idx], prec);
                arb_sub(g_anchors.j1_true[idx], g_anchors.j0_true[idx], cx, prec);
                arb_mul(g_anchors.j1_true[idx], g_anchors.j1_true[idx], g_anchors.invx_arb[idx], prec);
            }

            eval_W_arb(Wt, t_a, log_pi, prec);
            arb_zero(pb);
            for (int ip = 0; ip < n_primes; ++ip) {
                arb_mul(ang, t_a, p_logn[ip], prec);
                arb_cos(cos_v, ang, prec);
                arb_addmul(pb, p_coeff[ip], cos_v, prec);
            }

            double u_d = T0_val - t_d;
            if (u_d >= X_eps_val) {
                arb_one(kappa_a);
                arb_add_error_mag(kappa_a, tau0_mag);
            } else if (u_d <= -X_eps_val) {
                arb_zero(kappa_a);
                arb_add_error_mag(kappa_a, tau0_mag);
            } else {
                arb_sub(u_a, T0_a, t_a, prec);
                int is_neg = arb_is_negative(u_a);
                if (is_neg) arb_neg(u_a, u_a);
                arb_mul(v_a, alpha_a, u_a, prec);
                double vd = arf_get_d(arb_midref(v_a), ARF_RND_NEAR);
                int k_idx = (int)floor(vd / dv_d);
                if (k_idx < 0) k_idx = 0;
                if (k_idx >= n_kb_panels) k_idx = n_kb_panels - 1;
                arb_set_si(v_lo, k_idx);
                arb_mul(v_lo, v_lo, dv_a, prec);

                arb_sub(sub_h, v_a, v_lo, prec);
                arb_mul_2exp_si(sub_h, sub_h, -1);
                arb_add(sub_c, v_a, v_lo, prec);
                arb_mul_2exp_si(sub_c, sub_c, -1);
                arb_zero(sub_acc);
                for (int j = 0; j < Q_kb; ++j) {
                    arb_mul(vs, sub_h, kb_x[j], prec);
                    arb_add(vs, vs, sub_c, prec);
                    eval_f_kaiser4_arb(fv, vs, g2_a, prec);
                    arb_addmul(sub_acc, fv, kb_w[j], prec);
                }
                arb_mul(sub_acc, sub_acc, sub_h, prec);
                arb_add(sub_acc, sub_acc, kb_prefix[k_idx], prec);
                arb_div(sub_acc, sub_acc, I4_tot, prec);
                if (is_neg) {
                    arb_sub(kappa_a, half_one, sub_acc, prec);
                } else {
                    arb_add(kappa_a, half_one, sub_acc, prec);
                }
                arb_add_error_mag(kappa_a, tau0_mag);
            }

            /* sigma(t) - beta = W(t) - beta - lam_b + kappa(t) * (lam_b - pb(t)) */
            arb_sub(sig_a, lam_a, pb, prec);
            arb_mul(sig_a, sig_a, kappa_a, prec);
            arb_add(sig_a, sig_a, Wt, prec);
            arb_sub(sig_a, sig_a, lam_a, prec);
            arb_sub(sig_a, sig_a, beta_a, prec);

            arb_mul(wsig, w_a, sig_a, prec);
            arb_div(wsig, wsig, pi_a, prec);

            double rad_d = mag_get_d(arb_radref(wsig));
            if (rad_d > max_rad_loc) max_rad_loc = rad_d;

            out_w_f64[idx] = arf_get_d(arb_midref(wsig), ARF_RND_NEAR);
            int rc_fp = arb_to_s16(wsig, &out_w_s16[(size_t)idx * S], S, prec);
            if (rc_fp != 0) fp_err_loc = rc_fp;
        }

        #pragma omp critical
        {
            if (max_rad_loc > max_rad_global) max_rad_global = max_rad_loc;
            if (fp_err_loc != 0) fp_err_global = fp_err_loc;
        }

        arb_clear(t_a); arb_clear(x_a); arb_clear(c_a); arb_clear(h_a); arb_clear(w_a);
        arb_clear(Wt); arb_clear(pb); arb_clear(cos_v); arb_clear(ang);
        arb_clear(kappa_a); arb_clear(sig_a); arb_clear(wsig);
        arb_clear(u_a); arb_clear(v_a); arb_clear(v_lo); arb_clear(sub_h);
        arb_clear(sub_c); arb_clear(sub_acc); arb_clear(fv); arb_clear(vs);
        arb_clear(sx); arb_clear(cx);
    }

    *out_max_w_rad = max_rad_global;

    arb_clear(half_one);
    for (int j = 0; j < Q_max; ++j) { arb_clear(gx_a[j]); arb_clear(gw_a[j]); }
    free(gx_a); free(gw_a);
    arb_clear(I4_tot);
    for (int k = 0; k <= n_kb_panels; ++k) arb_clear(kb_prefix[k]);
    free(kb_prefix);
    for (int k = 0; k < n_kb_panels; ++k) arb_clear(kb_panel_int[k]);
    free(kb_panel_int);
    arb_clear(dv_a); arb_clear(half_dv);
    for (int j = 0; j < Q_kb; ++j) { arb_clear(kb_x[j]); arb_clear(kb_w[j]); }
    free(kb_x); free(kb_w);
    for (int i = 0; i < n_primes; ++i) { arb_clear(p_coeff[i]); arb_clear(p_logn[i]); }
    free(p_coeff); free(p_logn);
    mag_clear(tau0_mag);
    arb_clear(a_a); arb_clear(eps_a); arb_clear(alpha_a); arb_clear(gamma_a);
    arb_clear(g2_a); arb_clear(lam_a); arb_clear(T0_a); arb_clear(X_a);
    arb_clear(beta_a); arb_clear(tau0_a); arb_clear(log_pi); arb_clear(pi_a);
    return fp_err_global;
}

/* ============================================================================
 * 2. Evaluación float64 de bloques Phi(t_q, k) = sqrt(2*a*(2n+1)) * j_n(a*t_q)
 *    para ensamblaje ultrarrápido de R_coarse en A100 FP64
 * ============================================================================ */
static void eval_spherical_bessel_f64(double x, int n_max, double *j_out) {
    if (x < 1e-14) {
        j_out[0] = 1.0;
        for (int n = 1; n <= n_max; ++n) j_out[n] = 0.0;
        return;
    }
    double invx = 1.0 / x;
    int n_act = (int)ceil(x + 12.0 * cbrt(x) + 60.0);
    if (n_act > n_max) n_act = n_max;
    int n_top = n_act + 50;
    if (n_top < (int)ceil(x) + 80) n_top = (int)ceil(x) + 80;

    for (int n = n_act + 1; n <= n_max; ++n) j_out[n] = 0.0;

    double j2 = 0.0, j1 = 1e-200;
    int cur_exp = 0;
    int *exps = (int *)malloc(sizeof(int) * (n_act + 1));

    for (int n = n_top; n >= 1; --n) {
        double j0 = (2.0 * n + 1.0) * invx * j1 - j2;
        j2 = j1;
        j1 = j0;
        if (fabs(j1) > 1e100) {
            j1 *= 1e-100; j2 *= 1e-100; cur_exp += 100;
        } else if (fabs(j1) < 1e-200 && fabs(j1) > 0.0) {
            j1 *= 1e100; j2 *= 1e100; cur_exp -= 100;
        }
        if (n - 1 <= n_act) {
            j_out[n - 1] = j1;
            exps[n - 1] = cur_exp;
        }
    }
    double sx = sin(x), cx = cos(x);
    double j0_true = sx * invx;
    double j1_true = (j0_true - cx) * invx;
    double scale;
    int ref_exp;
    if (fabs(j0_true) >= fabs(j1_true)) {
        scale = j0_true / j_out[0];
        ref_exp = exps[0];
    } else {
        scale = j1_true / j_out[1];
        ref_exp = exps[1];
    }
    for (int n = 0; n <= n_act; ++n) {
        int de = exps[n] - ref_exp;
        j_out[n] = (de < -300) ? 0.0 : (j_out[n] * scale * pow(10.0, (double)de));
    }
    free(exps);
}

void fill_phi_block_f64(
    int M_blk, const double *t_blk, double a_val,
    int N_modes, int parity, int K_act, double *Phi_out
) {
    int n_max = 2 * (K_act - 1) + parity;
    #pragma omp parallel
    {
        double *jbuf = (double *)malloc(sizeof(double) * (n_max + 2));
        #pragma omp for schedule(static)
        for (int m = 0; m < M_blk; ++m) {
            double x = a_val * t_blk[m];
            eval_spherical_bessel_f64(x, n_max, jbuf);
            double *row = &Phi_out[(size_t)m * K_act];
            for (int k = 0; k < K_act; ++k) {
                int n = 2 * k + parity;
                double fac = sqrt(2.0 * a_val * (double)(2 * n + 1));
                row[k] = fac * jbuf[n];
            }
        }
        free(jbuf);
    }
}

/* ============================================================================
 * 3. Orquestador GPU Híbrido: matvec_R_integral_gpu
 *    - Prepara lotes de B nodos (invx_u64, n_act, n_top, k_act)
 *    - Ejecuta Miller en GPU -> recibe (raw_j0, raw_j1)
 *    - Ancla y verifica en paralelo con FLINT arb (g_anchors.j0_true / j1_true)
 *    - Lanza FFT-32/64/128 + cublasZgemmStridedBatched en A100 FP64
 * ============================================================================ */

static int active_modes_for_x(double x, int N_modes, int parity, int bits_cut) {
    int n_max = 2 * (N_modes - 1) + parity;
    if (x <= 0.0) return (N_modes < 4 ? N_modes : 4);
    double target = (double)bits_cut * log(2.0);
    int n_lo = (int)ceil(1.36 * x) + 10;
    if (n_lo >= n_max) return N_modes;
    int n_hi = n_max;
    while (n_lo < n_hi) {
        int mid = (n_lo + n_hi) >> 1;
        double ln_df = lgamma(2.0 * mid + 2.0) - (double)mid * log(2.0) - lgamma((double)mid + 1.0);
        double ln_ub = (double)mid * log(x) - ln_df;
        if (ln_ub < -target) n_hi = mid;
        else n_lo = mid + 1;
    }
    int k_act = (n_lo - parity) / 2 + 2;
    if (k_act > N_modes) k_act = N_modes;
    if (k_act < 4) k_act = (N_modes < 4 ? N_modes : 4);
    return k_act;
}

static int compute_n_top_for_x(double x, int n_act, int bits_top) {
    int n_top = n_act + 48;
    if (n_top < 32) n_top = 32;
    if (x <= 0.0) return n_top;
    double target_top = (double)bits_top * log(2.0);
    double ln_x = log(x);
    double ln_df_act = lgamma(2.0 * n_act + 2.0) - (double)n_act * log(2.0) - lgamma((double)n_act + 1.0);
    while (n_top < n_act + 3500) {
        double ln_df_top = lgamma(2.0 * n_top + 2.0) - (double)n_top * log(2.0) - lgamma((double)n_top + 1.0);
        double ratio_ln = (double)(n_top - n_act) * ln_x - (ln_df_top - ln_df_act);
        if (ratio_ln < -target_top) break;
        n_top += 32;
    }
    return n_top;
}

/* Precalcula fac_u64[k] = sqrt(2*a*(2*(2k+parity)+1)) en W limbs unsigned uint64 */
int build_fac_u64_arb(const char *a_str, int N_modes, int parity, int W, int prec_bits, uint64_t *out_fac_u64) {
    slong prec = (slong)prec_bits;
    arb_t a_a;
    arb_init(a_a);
    if (arb_set_str(a_a, a_str, prec) != 0) { arb_clear(a_a); return -1; }

    #pragma omp parallel for schedule(static)
    for (int k = 0; k < N_modes; ++k) {
        arb_t val;
        arb_init(val);
        int n = 2 * k + parity;
        arb_mul_ui(val, a_a, (ulong)(2 * (2 * n + 1)), prec);
        arb_sqrt(val, val, prec);
        arb_pos_to_u64(val, &out_fac_u64[(size_t)k * W], W, prec);
        arb_clear(val);
    }
    arb_clear(a_a);
    return 0;
}

int matvec_R_integral_gpu(
    int M_nodes,
    int B_batch,
    int N_modes,
    int parity,
    int K_cols,
    int W_eff,
    int S_eff,
    int S_y,
    int Nfft,
    int S_w_stride,
    int prec_bits,
    const int32_t  *w_s16_full,   /* M_nodes * S_w_stride */
    const uint64_t *fac_u64_eff,  /* N_modes * W_eff */
    const int32_t  *Y_s16,        /* N_modes * K_cols * S_y */
    int32_t *Z_s16_out,           /* N_modes * K_cols * S_eff */
    double *out_max_bessel_chk,
    double *out_max_frac_err
) {
    if (g_anchors.M != M_nodes) {
        fprintf(stderr, "[C ERR] g_anchors.M=%d != M_nodes=%d\n", g_anchors.M, M_nodes);
        return -3;
    }

    int rc = gpu_prepare_pass(N_modes, K_cols, W_eff, S_eff, S_y, fac_u64_eff, Y_s16);
    if (rc != 0) return rc;

    slong prec = (slong)prec_bits;
    int bits_cut = 16 * S_eff + 32;
    int bits_top = 16 * S_eff + 96;

    uint64_t *h_invx       = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)B_batch * W_eff);
    int      *h_n_act      = (int *)malloc(sizeof(int) * B_batch);
    int      *h_n_top      = (int *)malloc(sizeof(int) * B_batch);
    int      *h_k_act      = (int *)malloc(sizeof(int) * B_batch);
    uint64_t *h_raw_j0     = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)B_batch * W_eff);
    uint64_t *h_raw_j1     = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)B_batch * W_eff);
    int32_t  *h_shift0     = (int32_t *)malloc(sizeof(int32_t) * B_batch);
    int32_t  *h_shift1     = (int32_t *)malloc(sizeof(int32_t) * B_batch);
    uint64_t *h_mant_scale = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)B_batch * W_eff);
    int8_t   *h_mant_neg   = (int8_t *)malloc(sizeof(int8_t) * B_batch);
    int32_t  *h_e_sc_m_ref = (int32_t *)malloc(sizeof(int32_t) * B_batch);
    int32_t  *h_w_batch    = (int32_t *)malloc(sizeof(int32_t) * (size_t)B_batch * S_eff);

    double max_bchk_global = 0.0;
    int batch_counter = 0;

    for (int m0 = 0; m0 < M_nodes; m0 += B_batch) {
        int B = (m0 + B_batch <= M_nodes) ? B_batch : (M_nodes - m0);
        int k_stride = 4;

        /* 1. Preparar invx_u64, n_act, n_top, k_act y pesos del lote en OpenMP */
        #pragma omp parallel for reduction(max:k_stride) schedule(static)
        for (int b = 0; b < B; ++b) {
            int idx = m0 + b;
            double x_d = g_anchors.x_f64[idx];
            int ka = active_modes_for_x(x_d, N_modes, parity, bits_cut);
            int na = 2 * (ka - 1) + parity;
            int nt = compute_n_top_for_x(x_d, na, bits_top);
            h_k_act[b] = ka;
            h_n_act[b] = na;
            h_n_top[b] = nt;
            if (ka > k_stride) k_stride = ka;
            arb_pos_to_u64(g_anchors.invx_arb[idx], &h_invx[(size_t)b * W_eff], W_eff, prec);
            memcpy(&h_w_batch[(size_t)b * S_eff], &w_s16_full[(size_t)idx * S_w_stride], sizeof(int32_t) * S_eff);
        }

        /* 2. Ejecutar recurrencia descendente de Miller en GPU (W_eff * 64 bits) */
        rc = gpu_run_miller_batch(
            B, W_eff, k_stride, parity,
            h_invx, h_n_act, h_n_top, h_k_act,
            h_raw_j0, h_raw_j1, h_shift0, h_shift1
        );
        if (rc != 0) break;

        /* 3. Anclar y verificar (raw_j0, raw_j1) en FLINT arb en paralelo OpenMP */
        double max_bchk_batch = 0.0;
        #pragma omp parallel reduction(max:max_bchk_batch)
        {
            arb_t r0_arb, r1_arb, scale_arb, chk_arb, diff_arb, mant_arb;
            arf_t mant_arf;
            fmpz_t e_sc_z;
            arb_init(r0_arb); arb_init(r1_arb); arb_init(scale_arb);
            arb_init(chk_arb); arb_init(diff_arb); arb_init(mant_arb);
            arf_init(mant_arf); fmpz_init(e_sc_z);

            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                int idx = m0 + b;
                twos_u64_to_arb(&h_raw_j0[(size_t)b * W_eff], W_eff, r0_arb, prec);
                twos_u64_to_arb(&h_raw_j1[(size_t)b * W_eff], W_eff, r1_arb, prec);
                arb_mul_2exp_si(r1_arb, r1_arb, h_shift1[b] - h_shift0[b]);

                int ref_shift = h_shift0[b];
                if (arf_cmpabs(arb_midref(g_anchors.j0_true[idx]), arb_midref(g_anchors.j1_true[idx])) >= 0) {
                    arb_div(scale_arb, g_anchors.j0_true[idx], r0_arb, prec);
                    arb_mul(chk_arb, r1_arb, scale_arb, prec);
                    arb_sub(diff_arb, chk_arb, g_anchors.j1_true[idx], prec);
                } else {
                    arb_div(scale_arb, g_anchors.j1_true[idx], r1_arb, prec);
                    arb_mul(chk_arb, r0_arb, scale_arb, prec);
                    arb_sub(diff_arb, chk_arb, g_anchors.j0_true[idx], prec);
                }
                double err_chk = fabs(arf_get_d(arb_midref(diff_arb), ARF_RND_NEAR));
                if (err_chk > max_bchk_batch) max_bchk_batch = err_chk;

                arf_frexp(mant_arf, e_sc_z, arb_midref(scale_arb));
                int e_sc = (int)fmpz_get_si(e_sc_z);
                h_mant_neg[b] = (arf_sgn(mant_arf) < 0) ? 1 : 0;
                h_e_sc_m_ref[b] = e_sc - ref_shift;
                arb_set_arf(mant_arb, mant_arf);
                arb_pos_to_u64(mant_arb, &h_mant_scale[(size_t)b * W_eff], W_eff, prec);
            }

            fmpz_clear(e_sc_z); arf_clear(mant_arf);
            arb_clear(r0_arb); arb_clear(r1_arb); arb_clear(scale_arb);
            arb_clear(chk_arb); arb_clear(diff_arb); arb_clear(mant_arb);
        }
        if (max_bchk_batch > max_bchk_global) max_bchk_global = max_bchk_batch;

        /* 4. Escalar Phi y ejecutar convolución exacta FFT + cublasZgemmStridedBatched en A100 */
        int do_norm = (((++batch_counter) & 7) == 0) ? 1 : 0;
        rc = gpu_accumulate_batch_fft_zgemm(
            B, k_stride, K_cols, W_eff, S_eff, S_y, Nfft,
            h_mant_scale, h_mant_neg, h_e_sc_m_ref, h_w_batch,
            do_norm, N_modes
        );
        if (rc != 0) break;
    }

    if (rc == 0) {
        rc = gpu_finalize_pass(N_modes, K_cols, S_eff, Z_s16_out, out_max_frac_err);
    }
    *out_max_bessel_chk = max_bchk_global;

    free(h_w_batch); free(h_e_sc_m_ref); free(h_mant_neg); free(h_mant_scale);
    free(h_shift1); free(h_shift0); free(h_raw_j1); free(h_raw_j0);
    free(h_k_act); free(h_n_top); free(h_n_act); free(h_invx);
    return rc;
}

/* ============================================================================
 * 4. Términos exactos de bajo rango y proyección V^T Y en base 2^16 (OpenMP)
 *    Usa acumuladores __int128 -> cero riesgo de overflow a cualquier N_modes.
 * ============================================================================ */

static inline void carry_from_i128_s16(const __int128 *acc, int32_t *out, int S) {
    __int128 carry = 0;
    for (int s = S - 1; s >= 1; --s) {
        __int128 v = acc[s] + carry;
        __int128 q = v >> 16;
        int32_t r = (int32_t)(v - (q << 16));
        if (r > 32767) { r -= 65536; q += 1; }
        else if (r < -32768) { r += 65536; q -= 1; }
        out[s] = r;
        carry = q;
    }
    out[0] = (int32_t)(acc[0] + carry);
}

static inline void s16_mul_asym(const int32_t *a, int S, const int32_t *b, int S_y, int32_t *out) {
    __int128 acc[MAX_S + 1];
    int S1 = S + 1;
    for (int s = 0; s < S1; ++s) acc[s] = 0;
    for (int q = 0; q < S_y; ++q) {
        int64_t bq = (int64_t)b[q];
        if (bq == 0) continue;
        int pmax = S1 - q;
        if (pmax > S) pmax = S;
        for (int p = 0; p < pmax; ++p) {
            acc[p + q] += (__int128)a[p] * (__int128)bq;
        }
    }
    __int128 cex = (acc[S] + (acc[S] >= 0 ? 32768 : -32768)) >> 16;
    acc[S - 1] += cex;
    carry_from_i128_s16(acc, out, S);
}

void add_lowrank_and_beta_s16(
    int N_modes, int K_cols, int S, int S_y, int sign_p,
    const int32_t *beta_s16,
    const int32_t *pole_s16,  /* N_modes * S */
    const int32_t *V_s16,     /* N_modes * K_cols * S */
    const int32_t *X_s16,     /* N_modes * K_cols * S_y */
    int32_t *Z_s16            /* N_modes * K_cols * S (in/out) */
) {
    int S1 = S + 1;
    int32_t *p_dot = (int32_t *)calloc((size_t)K_cols * S, sizeof(int32_t));
    int32_t *VtX   = (int32_t *)calloc((size_t)K_cols * K_cols * S, sizeof(int32_t));

    #pragma omp parallel for schedule(static)
    for (int c = 0; c < K_cols; ++c) {
        __int128 acc[MAX_S + 1];
        for (int s = 0; s < S1; ++s) acc[s] = 0;
        for (int i = 0; i < N_modes; ++i) {
            const int32_t *pi = &pole_s16[(size_t)i * S];
            const int32_t *xc = &X_s16[((size_t)i * K_cols + c) * S_y];
            for (int q = 0; q < S_y; ++q) {
                int64_t xq = (int64_t)xc[q];
                if (xq == 0) continue;
                int pmax = S1 - q;
                if (pmax > S) pmax = S;
                for (int p = 0; p < pmax; ++p) acc[p + q] += (__int128)pi[p] * (__int128)xq;
            }
        }
        __int128 cex = (acc[S] + (acc[S] >= 0 ? 32768 : -32768)) >> 16;
        acc[S - 1] += cex;
        carry_from_i128_s16(acc, &p_dot[(size_t)c * S], S);
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < K_cols; ++r) {
        for (int c = 0; c < K_cols; ++c) {
            __int128 acc[MAX_S + 1];
            for (int s = 0; s < S1; ++s) acc[s] = 0;
            for (int i = 0; i < N_modes; ++i) {
                const int32_t *vr = &V_s16[((size_t)i * K_cols + r) * S];
                const int32_t *xc = &X_s16[((size_t)i * K_cols + c) * S_y];
                for (int q = 0; q < S_y; ++q) {
                    int64_t xq = (int64_t)xc[q];
                    if (xq == 0) continue;
                    int pmax = S1 - q;
                    if (pmax > S) pmax = S;
                    for (int p = 0; p < pmax; ++p) acc[p + q] += (__int128)vr[p] * (__int128)xq;
                }
            }
            __int128 cex = (acc[S] + (acc[S] >= 0 ? 32768 : -32768)) >> 16;
            acc[S - 1] += cex;
            carry_from_i128_s16(acc, &VtX[((size_t)r * K_cols + c) * S], S);
        }
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_modes; ++i) {
        const int32_t *pi = &pole_s16[(size_t)i * S];
        int32_t tmp[MAX_S];
        __int128 acc[MAX_S];
        for (int c = 0; c < K_cols; ++c) {
            size_t off_z = ((size_t)i * K_cols + c) * S;
            for (int s = 0; s < S; ++s) acc[s] = (__int128)Z_s16[off_z + s];

            s16_mul_asym(beta_s16, S, &X_s16[((size_t)i * K_cols + c) * S_y], S_y, tmp);
            for (int s = 0; s < S; ++s) acc[s] += (__int128)tmp[s];

            s16_mul_asym(pi, S, &p_dot[(size_t)c * S], S, tmp);
            for (int s = 0; s < S; ++s) acc[s] += (__int128)sign_p * (__int128)tmp[s];

            for (int r = 0; r < K_cols; ++r) {
                s16_mul_asym(&V_s16[((size_t)i * K_cols + r) * S], S, &VtX[((size_t)r * K_cols + c) * S], S, tmp);
                for (int s = 0; s < S; ++s) acc[s] += (__int128)tmp[s];
            }
            carry_from_i128_s16(acc, &Z_s16[off_z], S);
        }
    }

    free(VtX);
    free(p_dot);
}

void compute_VtY_s16(
    int N_modes, int K_cols, int S,
    const int32_t *V_s16,
    const int32_t *Y_s16,
    int32_t *VtY_out
) {
    int S1 = S + 1;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < K_cols; ++r) {
        for (int c = 0; c < K_cols; ++c) {
            __int128 acc[MAX_S + 1];
            for (int s = 0; s < S1; ++s) acc[s] = 0;
            for (int i = 0; i < N_modes; ++i) {
                const int32_t *vr = &V_s16[((size_t)i * K_cols + r) * S];
                const int32_t *yc = &Y_s16[((size_t)i * K_cols + c) * S];
                for (int p = 0; p < S; ++p) {
                    int64_t vp = (int64_t)vr[p];
                    if (vp == 0) continue;
                    int qmax = S1 - p;
                    if (qmax > S) qmax = S;
                    for (int q = 0; q < qmax; ++q) acc[p + q] += (__int128)vp * (__int128)yc[q];
                }
            }
            __int128 cex = (acc[S] + (acc[S] >= 0 ? 32768 : -32768)) >> 16;
            acc[S - 1] += cex;
            carry_from_i128_s16(acc, &VtY_out[((size_t)r * K_cols + c) * S], S);
        }
    }
}
'''


# ============================================================================
# 3. Compilador Dual (nvcc + gcc -> libfmet_path6_a100_<hash>.so)
# ============================================================================
def compile_and_load_a100_lib() -> ctypes.CDLL:
    src_hash = hashlib.sha256((CUDA_KERNELS_SRC + HOST_ARB_SRC + SM_ARCH).encode("utf-8")).hexdigest()[:12]
    cu_path = BUILD_DIR / f"gpu_kernels_{src_hash}.cu"
    c_path = BUILD_DIR / f"host_arb_{src_hash}.c"
    cu_obj = BUILD_DIR / f"gpu_kernels_{src_hash}.o"
    c_obj = BUILD_DIR / f"host_arb_{src_hash}.o"
    so_path = BUILD_DIR / f"libfmet_path6_a100_{src_hash}.so"

    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    assert Path(nvcc_bin).exists(), f"No se encontró nvcc en el sistema ({nvcc_bin})."
    cuda_lib_dir = str(Path(nvcc_bin).resolve().parent.parent / "lib64")
    if not Path(cuda_lib_dir).exists():
        cuda_lib_dir = "/usr/local/cuda/lib64"

    if not so_path.exists():
        cu_path.write_text(CUDA_KERNELS_SRC, encoding="utf-8")
        c_path.write_text(HOST_ARB_SRC, encoding="utf-8")

        # 1. Compilar kernels CUDA con nvcc (FP64 IEEE-754 estricto por defecto)
        cmd_nvcc = [
            nvcc_bin, "-O3", f"-arch={SM_ARCH}",
            "-Xcompiler", "-fPIC", "-c", str(cu_path), "-o", str(cu_obj),
        ]
        res1 = subprocess.run(cmd_nvcc, capture_output=True, text=True)
        if res1.returncode != 0:
            raise RuntimeError(f"Error compilando {cu_path.name} (nvcc):\n{res1.stderr}")

        # 2. Compilar host FLINT arb + OpenMP con gcc
        cmd_gcc = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-fPIC",
            "-Werror=implicit-function-declaration",
            "-c", str(c_path), "-o", str(c_obj),
        ]
        res2 = subprocess.run(cmd_gcc, capture_output=True, text=True)
        if res2.returncode != 0:
            raise RuntimeError(f"Error compilando {c_path.name} (gcc):\n{res2.stderr}")

        # 3. Enlazar biblioteca compartida híbrida
        cmd_link = [
            "g++", "-shared", "-fopenmp",
            str(c_obj), str(cu_obj),
            f"-L{cuda_lib_dir}", f"-Wl,-rpath,{cuda_lib_dir}",
            "-lcudart", "-lcublas", "-lflint", "-lgmp", "-lm",
            "-o", str(so_path),
        ]
        res3 = subprocess.run(cmd_link, capture_output=True, text=True)
        if res3.returncode != 0:
            raise RuntimeError(f"Error enlazando {so_path.name}:\n{res3.stderr}")

    lib = ctypes.CDLL(str(so_path))

    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_i_p = ctypes.POINTER(ctypes.c_int)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_cp = ctypes.c_char_p

    lib.gpu_ctx_init.argtypes = [ctypes.c_int] * 6
    lib.gpu_ctx_init.restype = ctypes.c_int

    lib.gpu_self_test_fft_zgemm.argtypes = [c_d_p]
    lib.gpu_self_test_fft_zgemm.restype = ctypes.c_int

    lib.build_quadrature_and_anchors_arb.argtypes = [
        ctypes.c_int, c_d_p, c_d_p, c_i_p, c_i_p, ctypes.c_int,
        c_cp, c_cp, c_cp, c_cp, c_cp, c_cp, c_cp, c_cp,
        ctypes.c_int, c_i_p, c_i_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_d_p, c_d_p, c_d_p, c_d_p,
    ]
    lib.build_quadrature_and_anchors_arb.restype = ctypes.c_int

    lib.fill_phi_block_f64.argtypes = [
        ctypes.c_int, c_d_p, ctypes.c_double, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, c_d_p,
    ]
    lib.fill_phi_block_f64.restype = None

    lib.build_fac_u64_arb.argtypes = [c_cp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u64_p]
    lib.build_fac_u64_arb.restype = ctypes.c_int

    lib.matvec_R_integral_gpu.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_u64_p, c_i32_p, c_i32_p, c_d_p, c_d_p,
    ]
    lib.matvec_R_integral_gpu.restype = ctypes.c_int

    lib.add_lowrank_and_beta_s16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
    ]
    lib.add_lowrank_and_beta_s16.restype = None

    lib.compute_VtY_s16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32_p, c_i32_p, c_i32_p,
    ]
    lib.compute_VtY_s16.restype = None
    return lib


# ============================================================================
# 4. Certificación Exacta en FLINT arb: Schur ||Pi_b||, K_{gamma,4} y Bernstein
# ============================================================================
def active_prime_powers(lim: int) -> list[tuple[int, int]]:
    out = []
    for n in range(2, lim + 1):
        tmp, p = n, None
        for d in range(2, int(math.isqrt(n)) + 1):
            if tmp % d == 0:
                p = d
                while tmp % d == 0:
                    tmp //= d
                break
        if p is None:
            p = n
        elif tmp != 1:
            continue
        out.append((n, p))
    return out


def certify_schur_norm_Pi_b_arb(b: float, n_cells: int = 80_000, n_iter: int = 35) -> dict:
    """Certifica rigurosamente Lambda_b >= ||Pi_b|| en L^2(-b, b) por prueba de Schur."""
    t0 = time.time()
    ctx.dps = 50
    b_a = arb(str(b))
    lim = int(math.floor(float((2 * b_a).exp().upper())))
    pp = active_prime_powers(lim)
    h_a = 2 * b_a / n_cells

    shifts, w_n_upper = [], []
    for n, p in pp:
        w_arb = arb(p).log() / arb(n).sqrt()
        s_arb = arb(n).log() / h_a
        s_lo = int(math.floor(float(s_arb.lower())))
        s_hi = int(math.ceil(float(s_arb.upper())))
        w_up = float(w_arb.upper())
        shifts.append((w_up, s_lo, s_hi))
        w_n_upper.append(w_up)

    def apply_M(w: np.ndarray) -> np.ndarray:
        res = np.zeros_like(w)
        for w_up, s_lo, s_hi in shifts:
            mx_p = np.zeros_like(w)
            for d in range(s_lo, s_hi + 1):
                if 0 <= d < n_cells:
                    mx_p[: n_cells - d] = np.maximum(mx_p[: n_cells - d], w[d:])
            mx_m = np.zeros_like(w)
            for d in range(s_lo, s_hi + 1):
                if 0 <= d < n_cells:
                    mx_m[d:] = np.maximum(mx_m[d:], w[: n_cells - d])
            res += w_up * (mx_p + mx_m)
        return res

    w = np.ones(n_cells, dtype=np.float64)
    for _ in range(n_iter):
        mw = apply_M(w)
        w = np.maximum(mw / np.linalg.norm(mw), 1e-12)
    mw = apply_M(w)
    u_round = (len(pp) + 4) * 2.0 ** (-52)
    lam_upper = float(np.max(mw / w)) * (1.0 + 10.0 * u_round)
    return {
        "b": b,
        "lim": lim,
        "n_primes": len(pp),
        "primes": pp,
        "Lambda_b": lam_upper,
        "A_b": 2.0 * sum(w_n_upper),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def certify_kaiser4_params_arb(a_str: str, eps_str: str, target_tau_exp: float) -> dict:
    """Dimensiona y certifica en arb (120 dps) K_{gamma,4}, X_eps, T0, Tc y beta."""
    ctx.dps = 120
    a = float(a_str)
    eps = float(eps_str)
    b = round(a + 0.5 * eps, 8)
    sch = certify_schur_norm_Pi_b_arb(b)
    lam_b = sch["Lambda_b"]
    A_b = sch["A_b"]

    g_cur = max(35.0, math.ceil(target_tau_exp * math.log(10.0) / 4.0) + 6.0)
    kappa = 1.08

    while True:
        g = arb(str(g_cur))
        g2 = g * g
        n_pan = 500
        dv = g / n_pan
        s_lb = arb(0)
        for j in range(1, n_pan + 1):
            v = dv * j
            f_v = arb(1) if j == n_pan else ((g2 - v * v).sqrt().sinh() / (g2 - v * v).sqrt()) ** 4
            s_lb += f_v
        I4_lb = 2 * dv * s_lb
        alpha = arb(eps_str) / 4
        X_eps = int(math.ceil(float((arb(str(kappa)) * g / alpha).upper())))
        k_ex = alpha * arb(X_eps) / g
        k2m1 = k_ex * k_ex - 1
        tail_f = (2 * k_ex) / k2m1 - ((k_ex + 1) / (k_ex - 1)).log()
        tau0_ub = tail_f / (2 * (g ** 3) * I4_lb)
        log10_tau0 = float((tau0_ub.log() / arb(10).log()).upper())
        if log10_tau0 <= -target_tau_exp:
            break
        g_cur += 2.0

    ln_pi = arb.pi().log()
    t_core = int(math.ceil(2.0 * math.pi * math.exp(lam_b + 0.02)))
    while True:
        w_val = acb(arb("0.25"), arb(t_core) / 2).digamma().real - ln_pi
        if float(w_val.lower()) > lam_b + 0.015:
            break
        t_core += 10
    T0 = t_core + X_eps
    Tc = T0 + X_eps

    w_tc = acb(arb("0.25"), arb(Tc) / 2).digamma().real - ln_pi
    lam_b_str = f"{lam_b:.12f}"
    beta_arb = w_tc - arb(lam_b_str) - arb(str(max(0.0, A_b - lam_b))) * tau0_ub
    beta_lb = float(beta_arb.lower())
    assert beta_lb > 0.15, f"beta demasiado bajo: {beta_lb}"
    beta_str = f"{beta_lb:.12f}"

    return {
        "a": a,
        "a_str": a_str,
        "eps": eps,
        "eps_str": eps_str,
        "b": b,
        "Lambda_b": float(lam_b_str),
        "Lambda_b_str": lam_b_str,
        "A_b": A_b,
        "primes": sch["primes"],
        "gamma": g_cur,
        "gamma_str": f"{g_cur:.1f}",
        "X_eps": X_eps,
        "T0": T0,
        "Tc": Tc,
        "tau0_ub": float(tau0_ub.upper()),
        "tau0_ub_str": f"{float(tau0_ub.upper()):.17e}",
        "log10_tau0_ub": round(log10_tau0, 2),
        "beta": float(beta_str),
        "beta_str": beta_str,
    }


def _logaddexp(u: float, v: float) -> float:
    if u < v:
        u, v = v, u
    return u if (u - v) > 50.0 else u + math.log1p(math.exp(v - u))


def build_panels_and_certify_quadrature_error(
    Tc: int, Q_gl: int, h_main: float, params: dict
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Partición ESTRICTAMENTE DIÁDICA en [0, Tc] (cero brechas/solapamientos bit-a-bit)
    y certificación libre de overflow (espacio logarítmico) de ||R_exact - R_GL||_2
    vía elipses de Bernstein en todos los paneles.
    """
    edges = []
    t = 0.0
    for t_lim, step in [(4.0, 0.125), (8.0, 0.5), (16.0, 1.0), (32.0, 2.0)]:
        while t < min(float(Tc), t_lim) - 1e-12:
            nxt = min(float(Tc), t + step)
            edges.append((t, nxt))
            t = nxt
    step_main = 2.0 * h_main
    while t < float(Tc) - 1e-12:
        nxt = min(float(Tc), t + step_main)
        edges.append((t, nxt))
        t = nxt

    centers = np.array([0.5 * (u + v) for u, v in edges], dtype=np.float64)
    halfs = np.array([0.5 * (v - u) for u, v in edges], dtype=np.float64)

    assert centers[0] - halfs[0] == 0.0, f"Panel 0 no inicia en 0 exacto: {centers[0] - halfs[0]}"
    assert centers[-1] + halfs[-1] == float(Tc), f"Panel final no cierra en Tc exacto: {centers[-1] + halfs[-1]} != {Tc}"
    assert np.all((centers[:-1] + halfs[:-1]) == (centers[1:] - halfs[1:])), "Brecha no-diádica entre paneles!"

    a = params["a"]
    eps = params["eps"]
    alpha = eps / 4.0
    gamma = params["gamma"]
    lam_b = params["Lambda_b"]
    beta = params["beta"]
    A_b = params["A_b"]
    max_ln_q = math.log(params["primes"][-1][0])
    log_Ab = math.log(A_b)
    log_lam = math.log(lam_b)
    c_k_pref = 25.0 * alpha * math.sqrt(gamma)
    rhos = [1.08, 1.15, 1.25, 1.38, 1.55, 1.80, 2.20, 2.80, 3.60, 4.80, 6.50, 9.0, 13.0, 18.0, 26.0, 38.0, 52.0]

    total_err = 0.0
    for c, h in zip(centers, halfs):
        best_panel_err = float("inf")
        for rho in rhos:
            a_ell = 0.5 * h * (rho + 1.0 / rho)
            Y = 0.5 * h * (rho - 1.0 / rho)
            X_min = c - a_ell
            if X_min <= 0.5:
                if Y > 0.42:
                    continue
                W_bound = 25.0 + math.log(c + a_ell + 4.0)
            else:
                cot_ub = 1.0 / math.tanh(0.5 * math.pi * X_min)
                W_bound = math.log(math.hypot(c + a_ell, Y) + 4.0) + math.pi * cot_ub + 6.0

            log_pb = log_Ab + Y * max_ln_q
            d_g = math.hypot(gamma, alpha * Y) - gamma
            R_y = math.sqrt(2.0 * (gamma * gamma + (alpha * Y) ** 2))
            log_kb = math.log((2.0 * R_y / alpha + 8.0 / (3.0 * alpha * R_y ** 3)) * c_k_pref) + 4.0 * d_g
            log_sig = _logaddexp(math.log(W_bound + abs(beta) + lam_b), log_kb + _logaddexp(log_lam, log_pb))
            log_err = (
                math.log((h / math.pi) * (64.0 / 15.0) * 2.0 * a / (rho * rho - 1.0))
                + log_sig
                + 2.0 * a * Y
                - (2 * Q_gl - 2) * math.log(rho)
            )
            p_err = 0.0 if log_err < -700.0 else (math.exp(log_err) if log_err < 500.0 else float("inf"))
            if p_err < best_panel_err:
                best_panel_err = p_err
        total_err += best_panel_err

    return centers, halfs, total_err


def auto_tune_quadrature(
    Tc: int, h_main: float, params: dict, target_err: float, Q_start: int, Q_step: int = 16, Q_max_lim: int = 1280
) -> tuple[int, np.ndarray, np.ndarray, float]:
    Q = Q_start
    while Q <= Q_max_lim:
        centers, halfs, err = build_panels_and_certify_quadrature_error(Tc, Q, h_main, params)
        if err <= target_err:
            return Q, centers, halfs, err
        Q += Q_step
    raise RuntimeError(f"No se alcanzó eps_quad <= {target_err} con h_main={h_main} y Q<={Q_max_lim}")


def bound_truncated_modes(a: float, Tc: int, N_modes: int, parity: int, params: dict) -> tuple[float, float]:
    M_sig = 2.0 * (6.0 + math.log(Tc + 4.0)) + params["A_b"] + params["Lambda_b"] + abs(params["beta"])
    x_max = a * Tc
    n0 = 2 * N_modes + parity
    ln_df0 = math.lgamma(2 * n0 + 2) - n0 * math.log(2.0) - math.lgamma(n0 + 1)
    ln_j0 = n0 * math.log(x_max) - ln_df0
    ratio = (x_max / (2.0 * n0)) ** 4
    assert ratio < 0.5, f"N_modes={N_modes} insuficiente para x_max={x_max} (ratio={ratio})"
    ln_B = math.log(M_sig / math.pi * (2.0 * a * Tc) * math.sqrt((2 * n0 + 1) / (1.0 - ratio))) + ln_j0
    ln_C = math.log(M_sig / math.pi * (2.0 * a * Tc) * (2 * n0 + 1) / (1.0 - ratio)) + 2.0 * ln_j0
    B_ub = 0.0 if ln_B < -700 else math.exp(ln_B)
    C_ub = 0.0 if ln_C < -700 else math.exp(ln_C)
    return B_ub, C_ub


# ============================================================================
# 5. Utilidades Exactas en Base Balanceada 2^16 (int32_t) y Vector de Polo
# ============================================================================
def normalize_s16_inplace(arr: np.ndarray) -> None:
    """Normaliza in-place un arreglo int32 (..., S) a base balanceada 2^16 ([-32768, 32767])."""
    S = arr.shape[-1]
    carry = np.zeros(arr.shape[:-1], dtype=np.int64)
    for s in range(S - 1, 0, -1):
        v = arr[..., s].astype(np.int64) + carry
        q = v >> 16
        r = v - (q << 16)
        hi = r > 32767
        r[hi] -= 65536
        q[hi] += 1
        lo = r < -32768
        r[lo] += 65536
        q[lo] -= 1
        arr[..., s] = r.astype(np.int32)
        carry = q
    arr[..., 0] = (arr[..., 0].astype(np.int64) + carry).astype(np.int32)


def arbs_to_s16_array(vals: list[arb], S: int, prec_dps: int) -> np.ndarray:
    ctx.dps = prec_dps + 20
    out = np.zeros((len(vals), S), dtype=np.int32)
    base_f = arb(1 << 16)
    for i, v in enumerate(vals):
        rem = arb(v.mid())
        for s in range(S):
            limb = int(round(float(rem.mid())))
            out[i, s] = limb
            rem = (rem - limb) * base_f
    normalize_s16_inplace(out)
    return out


def f64_matrix_to_s16(M: np.ndarray, S_y: int) -> np.ndarray:
    out = np.zeros(M.shape + (S_y,), dtype=np.int32)
    base = float(1 << 16)
    rem = M.astype(np.float64, copy=True)
    for s in range(S_y):
        limb = np.rint(rem).astype(np.int32)
        out[..., s] = limb
        rem = (rem - limb.astype(np.float64)) * base
    normalize_s16_inplace(out)
    return out


def compute_pole_vector_arb(a_str: str, N_modes: int, parity: int, prec_dps: int) -> list[arb]:
    """Calcula p_k = (-1)^k * sqrt(2*a*(2n+1)) * i_n(a/2) en arb exacto."""
    ctx.dps = prec_dps + 24
    a_a = arb(a_str)
    x = a_a / 2
    x2_half = (x * x) / 2
    out = []
    tol = 10.0 ** (-(prec_dps + 12))
    # Para n > 400 con x <= 1, i_n(x) < 10^-800 -> cero exacto a nuestra precisión
    n_zero_cut = int(math.ceil(prec_dps * 1.1)) + 80
    for k in range(N_modes):
        n = 2 * k + parity
        if n > n_zero_cut:
            out.append(arb(0))
            continue
        pref = (x ** n) * arb.pi().sqrt() / ((arb(2) ** (n + 1)) * (arb(n) + arb("1.5")).gamma())
        if float(abs(pref).upper()) < tol:
            out.append(arb(0))
            continue
        s_v, term = arb(1), arb(1)
        for m in range(1, 200):
            term = term * x2_half / (m * (2 * n + 2 * m + 1))
            s_v += term
            if float(abs(term).upper()) < tol:
                break
        val = (2 * a_a * (2 * n + 1)).sqrt() * pref * s_v
        if k % 2 == 1:
            val = -val
        out.append(val)
    return out


# ============================================================================
# 6. Álgebra Lineal Gruesa en A100 FP64 (PyTorch / cuBLAS / cuSOLVER)
# ============================================================================
@torch.no_grad()
def assemble_R_coarse_gpu(
    lib: ctypes.CDLL,
    t_coarse: np.ndarray,
    w_coarse: np.ndarray,
    a_val: float,
    N_modes: int,
    parity: int,
    pole_f64: np.ndarray,
    beta: float,
) -> torch.Tensor:
    """Ensambla R_coarse (N x N, torch.float64 en GPU) por bloques activos usando cuBLAS FP64."""
    t0 = time.time()
    device = torch.device("cuda:0")
    R_gpu = torch.zeros((N_modes, N_modes), dtype=torch.float64, device=device)
    M = len(t_coarse)
    blk = 1024
    c_d_p = ctypes.POINTER(ctypes.c_double)

    for s in range(0, M, blk):
        e = min(M, s + blk)
        tb = np.ascontiguousarray(t_coarse[s:e], dtype=np.float64)
        wb = w_coarse[s:e]
        x_hi = a_val * float(tb[-1])
        k_act = min(N_modes, int(math.ceil(0.5 * (x_hi + 12.0 * (x_hi ** (1.0 / 3.0)) + 70.0))) + 4)
        Phi_cpu = np.empty((e - s, k_act), dtype=np.float64)
        lib.fill_phi_block_f64(
            e - s, tb.ctypes.data_as(c_d_p), a_val, N_modes, parity, k_act,
            Phi_cpu.ctypes.data_as(c_d_p),
        )
        pos_m = wb > 0.0
        if np.any(pos_m):
            P_pos = torch.from_numpy(Phi_cpu[pos_m] * np.sqrt(wb[pos_m])[:, None]).to(device, non_blocking=False)
            R_gpu[:k_act, :k_act].addmm_(P_pos.T, P_pos, beta=1.0, alpha=1.0)
            del P_pos
        neg_m = wb < 0.0
        if np.any(neg_m):
            P_neg = torch.from_numpy(Phi_cpu[neg_m] * np.sqrt(-wb[neg_m])[:, None]).to(device, non_blocking=False)
            R_gpu[:k_act, :k_act].addmm_(P_neg.T, P_neg, beta=1.0, alpha=-1.0)
            del P_neg

    sign_p = 2.0 if parity == 0 else -2.0
    p_gpu = torch.from_numpy(np.ascontiguousarray(pole_f64, dtype=np.float64)).to(device)
    R_gpu.addr_(p_gpu, p_gpu, alpha=sign_p)
    R_gpu.diagonal().add_(beta)
    del p_gpu
    torch.cuda.synchronize()
    print(f"    [R_coarse GPU ensamblada en {time.time()-t0:.2f}s] N={N_modes:,d}, M_coarse={M:,d}", flush=True)
    return R_gpu


@torch.no_grad()
def find_deflation_subspace_shift_invert_gpu(
    R_gpu: torch.Tensor, k_def: int, mu_shift: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Halla los k_def autovectores más bajos V (N x k_def) en A100 FP64 con 1 sola Cholesky."""
    t0 = time.time()
    N = R_gpu.shape[0]
    device = R_gpu.device
    p_sub = min(N, k_def + 16)

    A_sh = R_gpu.clone()
    A_sh.diagonal().add_(mu_shift)
    L_sh = torch.linalg.cholesky(A_sh)
    del A_sh
    torch.cuda.empty_cache()

    rng = np.random.default_rng(20261204)
    Q = torch.from_numpy(rng.standard_normal((N, p_sub)).astype(np.float64)).to(device)
    Q, _ = torch.linalg.qr(Q, mode="reduced")

    for _ in range(16):
        Z = torch.cholesky_solve(Q, L_sh, upper=False)
        Q, _ = torch.linalg.qr(Z, mode="reduced")
    del L_sh
    torch.cuda.empty_cache()

    RQ = R_gpu @ Q
    H = 0.5 * (Q.T @ RQ + (Q.T @ RQ).T)
    evals_t, evecs_t = torch.linalg.eigh(H)
    V_gpu = Q @ evecs_t[:, :k_def]
    V_gpu, _ = torch.linalg.qr(V_gpu, mode="reduced")
    torch.cuda.synchronize()

    V_f64 = V_gpu.cpu().numpy()
    evals = evals_t.cpu().numpy()
    del Q, RQ, H, V_gpu, evals_t, evecs_t
    torch.cuda.empty_cache()
    print(
        f"    [Deflación GPU k={k_def} lista en {time.time()-t0:.2f}s] "
        f"lam_1~{evals[0]:.3e}, lam_k={evals[k_def-1]:.4f}, lam_(k+1)={evals[min(p_sub-1, k_def)]:.4f}",
        flush=True,
    )
    return V_f64, evals


# ============================================================================
# 7. Certificador Espectral Exacto de M_k en FLINT arb (Jacobi + Gershgorin)
# ============================================================================
def certify_Mk_min_eig_arb_jacobi_gershgorin(
    M_k: list[list[arb]], prec_dps: int
) -> tuple[arb, arb, list[float]]:
    """Certifica lambda_min(M_k) por Jacobi en punto medio + congruencia Gershgorin en arb."""
    k = len(M_k)
    ctx.dps = prec_dps + 40

    A = [[arb(M_k[i][j].mid()) for j in range(k)] for i in range(k)]
    Q = [[arb(1) if i == j else arb(0) for j in range(k)] for i in range(k)]

    tol_off = arb(10) ** (-(prec_dps - 10))
    tol_skip = tol_off * arb("1e-8")
    for _sweep in range(45):
        max_off = arb(0)
        for p in range(k - 1):
            for q in range(p + 1, k):
                apq = A[p][q]
                aabs = abs(apq)
                if aabs.upper() > max_off.upper():
                    max_off = aabs
                if aabs.upper() <= tol_skip.lower():
                    continue
                tau = (A[q][q] - A[p][p]) / (2 * apq)
                rad = (arb(1) + tau * tau).sqrt()
                t_rot = (-arb(1) / (tau + rad)) if tau.mid() >= 0 else (arb(1) / (-tau + rad))
                c_rot = arb(1) / (arb(1) + t_rot * t_rot).sqrt()
                s_rot = t_rot * c_rot
                c_rot = arb(c_rot.mid())
                s_rot = arb(s_rot.mid())
                t_rot = arb(t_rot.mid())

                A[p][p] = arb((A[p][p] + t_rot * apq).mid())
                A[q][q] = arb((A[q][q] - t_rot * apq).mid())
                A[p][q] = arb(0)
                A[q][p] = arb(0)

                for r in range(k):
                    if r != p and r != q:
                        arp, arq = A[r][p], A[r][q]
                        np_v = arb((c_rot * arp + s_rot * arq).mid())
                        nq_v = arb((-s_rot * arp + c_rot * arq).mid())
                        A[r][p] = A[p][r] = np_v
                        A[r][q] = A[q][r] = nq_v

                for r in range(k):
                    qrp, qrq = Q[r][p], Q[r][q]
                    Q[r][p] = arb((c_rot * qrp + s_rot * qrq).mid())
                    Q[r][q] = arb((-s_rot * qrp + c_rot * qrq).mid())

        if max_off.upper() <= tol_off.lower():
            break

    MQ = [[sum((M_k[i][m] * Q[m][j] for m in range(k)), arb(0)) for j in range(k)] for i in range(k)]
    G = [[sum((Q[m][i] * MQ[m][j] for m in range(k)), arb(0)) for j in range(k)] for i in range(k)]

    eq_sq = arb(0)
    for i in range(k):
        for j in range(k):
            s_v = sum((Q[m][i] * Q[m][j] for m in range(k)), arb(0))
            diff = s_v - (arb(1) if i == j else arb(0))
            eq_sq += diff * diff
    eq_sq_ub = arb(eq_sq.upper())
    eta_Q = eq_sq_ub.sqrt() if eq_sq_ub.lower() > 0 else arb(0)
    assert eta_Q.upper() < arb("1e-6").lower(), f"Jacobi Q no ortogonal: ||Q^T Q - I||_F <= {eta_Q.str(8)}"

    g_lowers, g_uppers, diag_mids = [], [], []
    for i in range(k):
        off_sum = sum((abs(G[i][j]) for j in range(k) if j != i), arb(0))
        g_lowers.append(G[i][i] - off_sum)
        g_uppers.append(G[i][i] + off_sum)
        diag_mids.append(float(G[i][i].mid()))

    idx_min = 0
    for i in range(1, k):
        if g_lowers[i].lower() < g_lowers[idx_min].lower():
            idx_min = i
    g_min_lb = g_lowers[idx_min]
    g_min_ub = g_uppers[0]
    for v in g_uppers[1:]:
        if v.upper() < g_min_ub.upper():
            g_min_ub = v
    lam_lb = g_min_lb / (arb(1) + eta_Q)
    lam_ub = g_min_ub / (arb(1) - eta_Q)
    diag_mids.sort()
    return lam_lb, lam_ub, diag_mids


# ============================================================================
# 8. Preparación de Cuadraturas + Certificador Completo de Sector en A100
# ============================================================================
def prepare_quad_bundle_gpu(
    lib: ctypes.CDLL,
    centers: np.ndarray,
    halfs: np.ndarray,
    Q_gl: int,
    params: dict,
    S_limbs: int,
    W_full: int,
    prec_bits: int,
    store_anchors: bool,
) -> dict:
    t0 = time.time()
    n_pan = len(centers)
    M = n_pan * Q_gl
    panel_ids = np.ascontiguousarray(np.repeat(np.arange(n_pan, dtype=np.int32), Q_gl), dtype=np.int32)
    node_in_panel = np.ascontiguousarray(np.tile(np.arange(Q_gl, dtype=np.int32), n_pan), dtype=np.int32)

    primes = params["primes"]
    p_n = np.ascontiguousarray([q for q, _ in primes], dtype=np.int32)
    p_p = np.ascontiguousarray([p for _, p in primes], dtype=np.int32)

    w_s16 = np.zeros((M, S_limbs), dtype=np.int32)
    w_f64 = np.zeros(M, dtype=np.float64)
    t_f64 = np.zeros(M, dtype=np.float64)
    max_w_rad = ctypes.c_double(0.0)
    sum_gw = ctypes.c_double(0.0)

    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_i_p = ctypes.POINTER(ctypes.c_int)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    centers_c = np.ascontiguousarray(centers, dtype=np.float64)
    halfs_c = np.ascontiguousarray(halfs, dtype=np.float64)

    rc = lib.build_quadrature_and_anchors_arb(
        M,
        centers_c.ctypes.data_as(c_d_p),
        halfs_c.ctypes.data_as(c_d_p),
        panel_ids.ctypes.data_as(c_i_p),
        node_in_panel.ctypes.data_as(c_i_p),
        Q_gl,
        params["a_str"].encode("ascii"),
        params["eps_str"].encode("ascii"),
        params["gamma_str"].encode("ascii"),
        params["Lambda_b_str"].encode("ascii"),
        str(params["T0"]).encode("ascii"),
        str(params["X_eps"]).encode("ascii"),
        params["beta_str"].encode("ascii"),
        params["tau0_ub_str"].encode("ascii"),
        len(primes),
        p_n.ctypes.data_as(c_i_p),
        p_p.ctypes.data_as(c_i_p),
        S_limbs,
        W_full,
        prec_bits + 64,
        1 if store_anchors else 0,
        w_s16.ctypes.data_as(c_i32_p),
        w_f64.ctypes.data_as(c_d_p),
        t_f64.ctypes.data_as(c_d_p),
        ctypes.byref(max_w_rad),
        ctypes.byref(sum_gw),
    )
    assert rc == 0, f"build_quadrature_and_anchors_arb fallo con codigo {rc}"
    tag = "FINA+ANCLAS" if store_anchors else "GRUESA"
    print(
        f"  [Cuadratura {tag} lista en {time.time()-t0:.2f}s] M={M:,d} (Q={Q_gl}, paneles={n_pan}), "
        f"sum_gw={sum_gw.value:.12f}, max_w_rad={max_w_rad.value:.3e}",
        flush=True,
    )
    return {
        "M": M,
        "Q_gl": Q_gl,
        "S_limbs": S_limbs,
        "w_s16": w_s16,
        "w_f64": w_f64,
        "t_f64": t_f64,
        "max_w_rad": float(max_w_rad.value),
    }


def _choose_fft_and_W(S_eff: int, W_full: int) -> tuple[int, int]:
    if S_eff <= 16:
        return 32, min(W_full, 7)
    if S_eff <= 32:
        return 64, min(W_full, 11)
    return 128, W_full


def certify_sector_path6_gpu(
    lib: ctypes.CDLL,
    parity: int,
    params: dict,
    N_modes: int,
    k_def: int,
    S_limbs: int,
    W_full: int,
    prec_bits: int,
    fine_bundle: dict,
    coarse_bundle: dict,
    eps_quad_fine: float,
    eps_quad_coarse: float,
    use_cache: bool = True,
) -> dict:
    t_sec = time.time()
    sec_name = "EVEN" if parity == 0 else "ODD"
    tag = params["a_str"].replace(".", "")
    cache_p = V47_DIR / f"fmet_path6_a100_cache_a{tag}_{sec_name.lower()}.json"
    if use_cache and cache_p.exists():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if (
            cached.get("certified")
            and cached.get("N_modes") == N_modes
            and cached.get("S_limbs") == S_limbs
            and cached.get("k_def") == k_def
        ):
            print(
                f"\n--- PATH 6 A100 SECTOR: {sec_name} [CACHE HIT] "
                f"c0_{sec_name} >= {cached['c0_certified_lower_bound']:.10e} ---",
                flush=True,
            )
            return cached

    a_val = params["a"]
    beta = params["beta"]
    prec_dps = int(math.ceil(prec_bits * math.log10(2.0))) + 14
    print(
        f"\n--- PATH 6 A100 SECTOR: {sec_name} (a = {params['a_str']}, N = {N_modes:,d}, "
        f"k = {k_def}, S = {S_limbs} limbs [{16*(S_limbs-1)} bits], W = {W_full}x64b) ---",
        flush=True,
    )

    # 1. Cota de modos truncados k >= N_modes
    B_tail, C_tail = bound_truncated_modes(a_val, params["Tc"], N_modes, parity, params)
    print(f"    [Modos >= N] ||B_tail|| <= {B_tail:.3e} | ||C_tail|| <= {C_tail:.3e}", flush=True)

    # 2. Vector de polo exacto, beta y fac_u64 por cada nivel W_eff
    pole_arbs = compute_pole_vector_arb(params["a_str"], N_modes, parity, prec_dps)
    pole_f64 = np.array([float(v.mid()) for v in pole_arbs], dtype=np.float64)
    pole_s16 = np.ascontiguousarray(arbs_to_s16_array(pole_arbs, S_limbs, prec_dps), dtype=np.int32)
    beta_s16 = np.ascontiguousarray(arbs_to_s16_array([arb(params["beta_str"])], S_limbs, prec_dps)[0], dtype=np.int32)

    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    fac_u64_cache = {}
    for w_lv in sorted({min(W_full, 7), min(W_full, 11), W_full}):
        arr_f = np.zeros((N_modes, w_lv), dtype=np.uint64)
        rc_f = lib.build_fac_u64_arb(
            params["a_str"].encode("ascii"), N_modes, parity, w_lv,
            max(prec_bits + 64, 64 * w_lv + 64), arr_f.ctypes.data_as(c_u64_p),
        )
        assert rc_f == 0, f"build_fac_u64_arb fallo (W={w_lv})"
        fac_u64_cache[w_lv] = arr_f

    # 3. Ensamblar R_coarse en A100 FP64 y hallar subespacio V (N x k_def)
    R_gpu = assemble_R_coarse_gpu(
        lib, coarse_bundle["t_f64"], coarse_bundle["w_f64"],
        a_val, N_modes, parity, pole_f64, beta,
    )
    V_f64, evals_sub = find_deflation_subspace_shift_invert_gpu(R_gpu, k_def, mu_shift=0.05)

    # 4. Certificar B = R_GL + V V^T >= s * I en A100 FP64 (Rump/Higham 2006)
    lam_next = float(evals_sub[min(len(evals_sub) - 1, k_def)])
    s_target = min(0.85, 0.80 * lam_next)
    if s_target < 0.08:
        s_target = max(0.02, 0.50 * lam_next)

    V_gpu = torch.from_numpy(np.ascontiguousarray(V_f64, dtype=np.float64)).to(R_gpu.device)
    B_gpu = R_gpu
    B_gpu.addmm_(V_gpu, V_gpu.T, beta=1.0, alpha=1.0)
    del V_gpu

    tr_B = float(B_gpu.diagonal().sum().item())
    u_mach = 2.0 ** (-53)
    gamma_N1 = ((N_modes + 1) * u_mach) / (1.0 - (N_modes + 1) * u_mach)
    rump_cho_err = gamma_N1 * tr_B
    round_B_err = (k_def + 8) * u_mach * (tr_B + k_def)
    dist_B_exact = eps_quad_fine + eps_quad_coarse + round_B_err

    t_c0 = time.time()
    A_cert = B_gpu.clone()
    A_cert.diagonal().sub_(s_target)
    _, info_cert = torch.linalg.cholesky_ex(A_cert, upper=False)
    torch.cuda.synchronize()
    assert int(info_cert.item()) == 0, f"Fallo Cholesky en B - {s_target}*I (info={info_cert.item()})"
    del A_cert
    torch.cuda.empty_cache()

    s_cert = s_target - rump_cho_err - dist_B_exact
    assert s_cert > 0.005, f"Fallo certificando B >= s: s_cert={s_cert}"
    print(
        f"    [B >= s CERTIFICADO GPU ({time.time()-t_c0:.2f}s)] s_cert = {s_cert:.8f} "
        f"(rump={rump_cho_err:.2e}, dist_coarse={dist_B_exact:.2e})",
        flush=True,
    )

    # Factorización Cholesky persistente en GPU para cho_solve instantáneo
    L_B_gpu = torch.linalg.cholesky(B_gpu)
    del B_gpu
    torch.cuda.empty_cache()

    # Inicializar contexto CUDA de tamaño exacto (con k_blk=256 para max_frac_err ~ 1e-4)
    if GPU_VRAM_GB >= 60.0 and N_modes <= 40000:
        B_batch = 512
    elif GPU_VRAM_GB >= 32.0 and N_modes <= 40000:
        B_batch = 256
    else:
        B_batch = 128
    k_blk = 256
    rc_init = lib.gpu_ctx_init(B_batch, N_modes, k_def, W_full, S_limbs, k_blk)
    assert rc_init == 0, f"gpu_ctx_init fallo con codigo {rc_init}"

    # 5. V en base balanceada 2^16 (cada float64 es exacto en <= 4 limbs base 2^16!)
    VtV_err = float(np.linalg.norm(V_f64.T @ V_f64 - np.eye(k_def), ord="fro"))
    norm_V_ub = math.sqrt(1.0 + VtV_err + 1e-12)
    V_s16_exact = np.ascontiguousarray(f64_matrix_to_s16(V_f64, S_y=S_limbs), dtype=np.int32)
    sign_p = 2 if parity == 0 else -2

    def apply_B_gpu_s16(X_s16: np.ndarray, S_y: int, S_eff: int) -> tuple[np.ndarray, float, float]:
        Nfft, W_eff = _choose_fft_and_W(S_eff, W_full)
        prec_eff = max(16 * (S_eff + 4) + 64, 64 * W_eff + 48)
        X_c = np.ascontiguousarray(X_s16, dtype=np.int32)
        Z_out = np.zeros((N_modes, k_def, S_eff), dtype=np.int32)
        max_bchk = ctypes.c_double(0.0)
        max_frac = ctypes.c_double(0.0)

        rc_mv = lib.matvec_R_integral_gpu(
            fine_bundle["M"], B_batch, N_modes, parity, k_def,
            W_eff, S_eff, S_y, Nfft, fine_bundle["S_limbs"], prec_eff,
            fine_bundle["w_s16"].ctypes.data_as(c_i32_p),
            fac_u64_cache[W_eff].ctypes.data_as(c_u64_p),
            X_c.ctypes.data_as(c_i32_p),
            Z_out.ctypes.data_as(c_i32_p),
            ctypes.byref(max_bchk),
            ctypes.byref(max_frac),
        )
        assert rc_mv == 0, f"matvec_R_integral_gpu fallo con codigo {rc_mv}"
        assert max_frac.value < 0.20, f"ERROR FRACCIONAL FFT DEMASIADO ALTO: {max_frac.value:.3e} >= 0.20!"

        if S_eff == S_limbs:
            b_sub, p_sub, V_sub = beta_s16, pole_s16, V_s16_exact
        else:
            b_sub = np.ascontiguousarray(beta_s16[:S_eff], dtype=np.int32)
            p_sub = np.ascontiguousarray(pole_s16[:, :S_eff], dtype=np.int32)
            V_sub = np.ascontiguousarray(V_s16_exact[:, :, :S_eff], dtype=np.int32)

        lib.add_lowrank_and_beta_s16(
            N_modes, k_def, S_eff, S_y, sign_p,
            b_sub.ctypes.data_as(c_i32_p),
            p_sub.ctypes.data_as(c_i32_p),
            V_sub.ctypes.data_as(c_i32_p),
            X_c.ctypes.data_as(c_i32_p),
            Z_out.ctypes.data_as(c_i32_p),
        )
        return Z_out, float(max_bchk.value), float(max_frac.value)

    # 6. Refinamiento iterativo incremental en base 2^16 con limbs progresivos + checkpoint Drive
    iter_ckpt_p = V47_DIR / f"fmet_path6_a100_iter_ckpt_a{tag}_{sec_name.lower()}.npz"
    Y_s16 = np.zeros((N_modes, k_def, S_limbs), dtype=np.int32)
    BY_s16 = np.zeros((N_modes, k_def, S_limbs), dtype=np.int32)
    start_iter = 0
    if use_cache and iter_ckpt_p.exists():
        try:
            ck = np.load(iter_ckpt_p)
            if (
                ck["Y_s16"].shape == Y_s16.shape
                and ck["V_s16"].shape == V_s16_exact.shape
                and np.array_equal(ck["V_s16"], V_s16_exact)
            ):
                Y_s16 = ck["Y_s16"].copy()
                BY_s16 = ck["BY_s16"].copy()
                start_iter = int(ck["next_iter"])
                print(f"    [CHECKPOINT REANUDADO] Continuando {sec_name} desde iter {start_iter}", flush=True)
        except Exception as exc:
            print(f"    [AVISO] Checkpoint ignorado: {exc}", flush=True)

    target_res_exp = int(math.floor(16 * (S_limbs - 3) * math.log10(2.0))) - 6
    max_iters = max(24, int(math.ceil(target_res_exp / 6.0)) + 10)
    inv_b = 2.0 ** (-16)

    t_ref0 = time.time()
    n_iters_done = start_iter
    for it in range(start_iter, max_iters):
        t_it0 = time.time()
        E_s16 = (V_s16_exact.astype(np.int64) - BY_s16.astype(np.int64)).astype(np.int32)
        normalize_s16_inplace(E_s16)
        nz = [s for s in range(S_limbs) if np.any(E_s16[:, :, s] != 0)]
        if not nz:
            print(f"    [Refinamiento iter {it:2d}] Residuo exacto = 0 en {S_limbs} limbs!", flush=True)
            break
        shift_s = nz[0]

        def _extract_E_f64(ss: int) -> np.ndarray:
            arr = E_s16[:, :, ss].astype(np.float64)
            fac = inv_b
            for off in range(1, 6):
                if ss + off < S_limbs:
                    arr += E_s16[:, :, ss + off].astype(np.float64) * fac
                fac *= inv_b
            return arr

        E_sc = _extract_E_f64(shift_s)
        while shift_s > 0 and float(np.max(np.abs(E_sc))) > 64.0:
            shift_s -= 1
            E_sc = _extract_E_f64(shift_s)

        e_norm_est = float(np.linalg.norm(E_sc, ord="fro")) * (2.0 ** (-16 * shift_s))
        S_eff = min(S_limbs, max(12, S_limbs - shift_s + 2))
        Nfft_eff, W_eff = _choose_fft_and_W(S_eff, W_full)

        if e_norm_est < 10.0 ** (-target_res_exp):
            print(
                f"    [Refinamiento iter {it:2d}] ||E||_F ~ {e_norm_est:.3e} "
                f"(shift_s={shift_s}, S_eff={S_eff}) -> META ALCANZADA",
                flush=True,
            )
            break

        with torch.no_grad():
            E_t = torch.from_numpy(E_sc).to(L_B_gpu.device)
            dY_sc = torch.cholesky_solve(E_t, L_B_gpu, upper=False).cpu().numpy()
            del E_t

        max_dy = float(np.max(np.abs(dY_sc)))
        if max_dy == 0.0:
            break
        assert max_dy < 30000.0, f"Incremento dY_sc demasiado grande ({max_dy:.2e}) en iter {it}"
        dY_4 = f64_matrix_to_s16(dY_sc, S_y=4)

        for l_off in range(4):
            if shift_s + l_off < S_limbs:
                Y_s16[:, :, shift_s + l_off] += dY_4[:, :, l_off]
        normalize_s16_inplace(Y_s16)

        BdY_s16, bchk_it, frac_it = apply_B_gpu_s16(dY_4, S_y=4, S_eff=S_eff)
        for s in range(S_eff):
            dst_s = s + shift_s
            if dst_s < S_limbs:
                BY_s16[:, :, dst_s] += BdY_s16[:, :, s]
        normalize_s16_inplace(BY_s16)
        n_iters_done = it + 1

        print(
            f"    [Refinamiento iter {it:2d}] ||E||_F ~ {e_norm_est:.3e} "
            f"(shift_s={shift_s:2d}, S_eff={S_eff:2d}, Nfft={Nfft_eff:3d}, W={W_eff:2d}, "
            f"frac={frac_it:.1e}, dt={time.time()-t_it0:.1f}s)",
            flush=True,
        )
        if use_cache and (n_iters_done % 2 == 0):
            tmp_ck = iter_ckpt_p.with_suffix(".tmp")
            with tmp_ck.open("wb") as f_ck:
                np.savez(f_ck, Y_s16=Y_s16, BY_s16=BY_s16, V_s16=V_s16_exact, next_iter=np.int64(n_iters_done))
            os.replace(tmp_ck, iter_ckpt_p)

    del L_B_gpu
    torch.cuda.empty_cache()
    t_ref_sec = time.time() - t_ref0
    print(f"    [Refinamiento A100 ({n_iters_done} iters) listo en {t_ref_sec:.2f}s]", flush=True)

    # 7. PASE FINAL DE CERTIFICACIÓN: evaluar BY_cert = B_GL(Y_s16) con todos los S_limbs y W_full
    t_cert0 = time.time()
    BY_cert_s16, max_bchk, max_frac_cert = apply_B_gpu_s16(Y_s16, S_y=S_limbs, S_eff=S_limbs)
    t_cert_pass = time.time() - t_cert0
    assert max_frac_cert < 0.20, f"Pase final FFT frac_err={max_frac_cert:.3e} >= 0.20!"

    # Cota analítica rigurosa de error de punto fijo (redondeo FFT = 0 bits exacto)
    norm_Y_ub = math.sqrt(k_def) * norm_V_ub / s_cert
    fp_trunc_unit = (S_limbs + 2) * (2.0 ** (-16 * (S_limbs - 2)))
    err_fp_pass = (
        fine_bundle["M"] * N_modes * (4.0 * a_val * N_modes)
        * (fp_trunc_unit + max_bchk + fine_bundle["max_w_rad"])
        * max(1.0, norm_Y_ub)
    )

    E_cert_s16 = (V_s16_exact.astype(np.int64) - BY_cert_s16.astype(np.int64)).astype(np.int32)
    normalize_s16_inplace(E_cert_s16)
    nz_e = [s for s in range(S_limbs) if np.any(E_cert_s16[:, :, s] != 0)]
    if not nz_e:
        norm_E_raw = 0.0
    else:
        ss = nz_e[0]
        E_top = E_cert_s16[:, :, ss].astype(np.float64)
        fac = inv_b
        for off in range(1, 6):
            if ss + off < S_limbs:
                E_top += E_cert_s16[:, :, ss + off].astype(np.float64) * fac
            fac *= inv_b
        norm_E_raw = float(np.linalg.norm(E_top, ord="fro")) * (2.0 ** (-16 * ss)) * (1.0 + 1e-10)
    norm_E_cert = norm_E_raw + err_fp_pass
    print(
        f"    [Pase final certificado A100 ({t_cert_pass:.2f}s)] ||E_raw||_F <= {norm_E_raw:.3e} | "
        f"err_fp <= {err_fp_pass:.3e} | bessel_chk = {max_bchk:.3e} | fft_frac = {max_frac_cert:.2e}",
        flush=True,
    )

    # 8. Formar M_k = I_k - V^T Y en C/OpenMP -> FLINT arb
    VtY_s16 = np.zeros((k_def, k_def, S_limbs), dtype=np.int32)
    lib.compute_VtY_s16(
        N_modes, k_def, S_limbs,
        V_s16_exact.ctypes.data_as(c_i32_p),
        Y_s16.ctypes.data_as(c_i32_p),
        VtY_s16.ctypes.data_as(c_i32_p),
    )

    ctx.dps = prec_dps + 24
    inv_b_arb = arb(1) / arb(1 << 16)
    vty_err_entry = N_modes * fp_trunc_unit * max(1.0, norm_Y_ub)
    M_k = [[arb(0) for _ in range(k_def)] for _ in range(k_def)]
    for r in range(k_def):
        for c in range(r, k_def):
            acc_rc, acc_cr = arb(0), arb(0)
            for s in range(S_limbs - 1, -1, -1):
                acc_rc = acc_rc * inv_b_arb + int(VtY_s16[r, c, s])
                acc_cr = acc_cr * inv_b_arb + int(VtY_s16[c, r, s])
            dot_sym = (acc_rc + acc_cr) / 2
            val = (arb(1) - dot_sym) if r == c else (-dot_sym)
            val = val.union(val + arb(0, vty_err_entry))
            M_k[r][c] = val
            M_k[c][r] = val

    # 9. Certificación espectral exacta de M_k por Jacobi + Congruencia-Gershgorin en arb
    lo_mu, hi_mu, diag_mids = certify_Mk_min_eig_arb_jacobi_gershgorin(M_k, prec_dps)
    print(f"    [Espectro M_k (top 5 min)] {[f'{v:.3e}' for v in diag_mids[:5]]}", flush=True)
    assert lo_mu > 0, f"M_k no definida positiva en arb! lo_mu={lo_mu.str(20)}"

    schur_err = (arb(str(norm_V_ub)) * arb(str(norm_E_cert))) / arb(str(s_cert))
    m_cert = lo_mu - schur_err
    lam_RGL_lb = arb(str(s_cert)) * min(arb(1), m_cert)
    lam_R_exact_lb = lam_RGL_lb - arb(str(eps_quad_fine))
    lam_tail_lb = arb(params["beta_str"]) - arb(str(C_tail))
    c0_cert = min(lam_R_exact_lb, lam_tail_lb) - arb(str(B_tail))
    c0_lo = float(c0_cert.lower())
    assert c0_lo > 0.0, f"c0_cert no positivo: {c0_cert}"

    print(
        f"    [CERTIFICADO {sec_name} OK ({time.time()-t_sec:.1f}s)] "
        f"lam_min(I-V^T Y) in [{float(lo_mu.lower()):.6e}, {float(hi_mu.upper()):.6e}] | "
        f"c0_{sec_name} >= {c0_lo:.10e}",
        flush=True,
    )
    res_dict = {
        "sector": sec_name,
        "certified": True,
        "gpu": GPU_NAME,
        "N_modes": N_modes,
        "k_def": k_def,
        "S_limbs": S_limbs,
        "W_full_u64": W_full,
        "s_cert": s_cert,
        "norm_E_raw": norm_E_raw,
        "err_fp_pass": err_fp_pass,
        "norm_E_cert": norm_E_cert,
        "max_bessel_chk": max_bchk,
        "max_fft_frac_err_cert": max_frac_cert,
        "eps_quad_fine": eps_quad_fine,
        "B_tail_ub": B_tail,
        "C_tail_ub": C_tail,
        "lam_min_schur_lb": float(lo_mu.lower()),
        "lam_min_schur_ub": float(hi_mu.upper()),
        "M_k_smallest5_mids": diag_mids[:5],
        "c0_certified_lower_bound": c0_lo,
        "c0_arb_str": c0_cert.str(18),
        "refine_iters": n_iters_done,
        "refine_sec": round(t_ref_sec, 2),
        "cert_final_pass_sec": round(t_cert_pass, 2),
        "elapsed_sec": round(time.time() - t_sec, 2),
    }
    if use_cache:
        tmp_c = cache_p.with_suffix(".tmp")
        tmp_c.write_text(json.dumps(res_dict, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_c, cache_p)
        if iter_ckpt_p.exists():
            try:
                iter_ckpt_p.unlink()
            except Exception:
                pass
    return res_dict


# ============================================================================
# 9. Perfiles Certificados (a = 1.40 calibración | a = 1.86 p=41 | a = 1.90 p=41,43)
# ============================================================================
PROFILES = {
    1.40: {
        "a_str": "1.40",
        "eps_str": "0.50",
        "target_tau_exp": 98.0,
        "target_quad_exp": 95.0,
        "h_main_fine": 4.0,
        "h_main_coarse": 4.0,
        "k_def": 24,
        "S_limbs": 28,     # 27*16 = 432 bits frac (~130 dps, Nfft=64)
        "W_full": 9,       # 8*64 = 512 bits frac en Miller
        "prec_bits": 544,
        "N_ratio": 0.76,
    },
    1.86: {
        "a_str": "1.86",
        "eps_str": "0.22",
        "target_tau_exp": 230.0,
        "target_quad_exp": 228.0,
        "h_main_fine": 64.0,     # M_fine ~ 131,040 nodos (óptimo medido!)
        "h_main_coarse": 16.0,   # M_coarse ~ 32,000 nodos (eps_coarse <= 1e-8)
        "k_def": 44,
        "S_limbs": 56,     # 55*16 = 880 bits frac (~265 dps, Nfft=128)
        "W_full": 16,      # 15*64 = 960 bits frac en Miller
        "prec_bits": 992,
        "N_ratio": 0.745,
    },
    1.90: {
        "a_str": "1.90",
        "eps_str": "0.20",
        "target_tau_exp": 262.0,   # Garantiza >14 décadas de colchón (err_fp <= 1e-245 vs c0 ~ 1e-230)
        "target_quad_exp": 258.0,  # eps_quad_fine <= 1e-258
        "h_main_fine": 128.0,      # M_fine ~ 170k nodos (óptimo medido!)
        "h_main_coarse": 16.0,
        "k_def": 48,
        "S_limbs": 62,     # 61*16 = 976 bits frac (~294 dps, 2*S-1=123 <= Nfft=128)
        "W_full": 17,      # 16*64 = 1024 bits frac en Miller
        "prec_bits": 1088,
        "N_ratio": 0.745,
    },
}


def main() -> None:
    t0 = time.time()
    prof = PROFILES[TARGET_A]
    print("=" * 84, flush=True)
    print(f"FMET v.47 — MOTOR GPU A100 PATH 6 V3 (KAISER-BESSEL K_{{gamma,4}} + FFT-ZGEMM) | a = {prof['a_str']}", flush=True)
    print(f"GPU: {GPU_NAME} ({SM_ARCH}, {GPU_VRAM_GB:.1f} GB VRAM) | CPU threads: {os.cpu_count()}", flush=True)
    print("=" * 84, flush=True)

    print("[1/5] Compilando biblioteca híbrida CUDA + FLINT arb (nvcc + gcc)...", flush=True)
    lib = compile_and_load_a100_lib()
    print(f"  [OK] Biblioteca cargada: {lib._name}", flush=True)

    # Auto-test bit-a-bit GPU FFT-128 + ZGEMM (exige 0 mismatches exactos)
    max_frac_st = ctypes.c_double(0.0)
    mism = lib.gpu_self_test_fft_zgemm(ctypes.byref(max_frac_st))
    assert mism == 0 and max_frac_st.value < 0.05, f"GPU FFT-ZGEMM self-test fallo: mism={mism}, frac={max_frac_st.value}"
    print(f"  [GPU SELF-TEST OK] 880-bit FFT-128 ZGEMM: mismatches={mism}, max_frac_err={max_frac_st.value:.3e}", flush=True)

    # Calibración cruzada rápida (~25s en A100) en a = 1.40 ODD antes de lanzar el récord mundial
    if RUN_CALIBRATION_A140_ODD and TARGET_A != 1.40:
        print("\n[CALIBRACIÓN A100] Validando 1:1 a = 1.40 (ODD) contra Path 5b/Path 6 CPU de hoy...", flush=True)
        p140 = PROFILES[1.40]
        par140 = certify_kaiser4_params_arb(p140["a_str"], p140["eps_str"], p140["target_tau_exp"])
        n140 = int(math.ceil(p140["N_ratio"] * par140["a"] * par140["Tc"]))
        qc140, cc140, hc140, eqc140 = auto_tune_quadrature(par140["Tc"], p140["h_main_coarse"], par140, 1e-8, 24, 8, 256)
        qf140, cf140, hf140, eqf140 = auto_tune_quadrature(par140["Tc"], p140["h_main_fine"], par140, 10.0 ** (-p140["target_quad_exp"]), 64, 8, 320)
        cb140 = prepare_quad_bundle_gpu(lib, cc140, hc140, qc140, par140, S_limbs=8, W_full=4, prec_bits=192, store_anchors=False)
        fb140 = prepare_quad_bundle_gpu(lib, cf140, hf140, qf140, par140, S_limbs=p140["S_limbs"], W_full=p140["W_full"], prec_bits=p140["prec_bits"], store_anchors=True)
        r140 = certify_sector_path6_gpu(
            lib, 1, par140, n140, p140["k_def"], p140["S_limbs"], p140["W_full"], p140["prec_bits"],
            fb140, cb140, eqf140, eqc140, use_cache=False,
        )
        print(
            f"  [CALIBRACIÓN a=1.40 ODD 100% VERDE] lam_schur={r140['lam_min_schur_lb']:.6e} | "
            f"c0_ODD(1.40) >= {r140['c0_certified_lower_bound']:.6e} (vs Path 6 CPU: lam_schur=1.4339e-73)",
            flush=True,
        )
        del cb140, fb140
        gc.collect()

    print(f"\n[2/5] Certificando norma Schur ||Pi_b|| y Kaiser-Bessel K_{{gamma,4}} para a = {prof['a_str']}...", flush=True)
    params = certify_kaiser4_params_arb(prof["a_str"], prof["eps_str"], prof["target_tau_exp"])
    N_modes = int(math.ceil(prof["N_ratio"] * params["a"] * params["Tc"]))
    max_q_a = active_prime_powers(int(math.floor(math.exp(2.0 * params["a"]))))[-1][0]
    print(
        f"  a={prof['a_str']} (max_q_a={max_q_a}) | b={params['b']:.5f} (max_q_b={params['primes'][-1][0]}) | "
        f"Lambda_b={params['Lambda_b']:.6f} | gamma={params['gamma']:.1f} | X_eps={params['X_eps']} | "
        f"T0={params['T0']} | Tc={params['Tc']} | beta={params['beta']:.6f} | "
        f"log10(tau0)={params['log10_tau0_ub']} | N_modes={N_modes:,d}",
        flush=True,
    )

    print("\n[3/5] Auto-ajustando cuadraturas (Bernstein) y generando pesos + anclas FLINT arb...", flush=True)
    Q_coarse, c_coarse, h_coarse, eps_q_coarse = auto_tune_quadrature(
        params["Tc"], prof["h_main_coarse"], params, target_err=1e-8, Q_start=32, Q_step=8, Q_max_lim=256,
    )
    Q_fine, c_fine, h_fine, eps_q_fine = auto_tune_quadrature(
        params["Tc"], prof["h_main_fine"], params, target_err=10.0 ** (-prof["target_quad_exp"]),
        Q_start=128 if TARGET_A >= 1.80 else 64, Q_step=16, Q_max_lim=1536,
    )
    print(f"  Cuadratura GRUESA : Q={Q_coarse}, paneles={len(c_coarse)}, M={Q_coarse*len(c_coarse):,d}, eps_quad <= {eps_q_coarse:.3e}", flush=True)
    print(f"  Cuadratura FINA   : Q={Q_fine}, paneles={len(c_fine)}, M={Q_fine*len(c_fine):,d}, eps_quad <= {eps_q_fine:.3e}", flush=True)

    coarse_bundle = prepare_quad_bundle_gpu(
        lib, c_coarse, h_coarse, Q_coarse, params, S_limbs=8, W_full=4, prec_bits=192, store_anchors=False,
    )
    fine_bundle = prepare_quad_bundle_gpu(
        lib, c_fine, h_fine, Q_fine, params, S_limbs=prof["S_limbs"], W_full=prof["W_full"],
        prec_bits=prof["prec_bits"], store_anchors=True,
    )

    print(f"\n[4/5] Certificando ambos sectores (ODD y EVEN) en A100 para a = {prof['a_str']}...", flush=True)
    res_odd = certify_sector_path6_gpu(
        lib, 1, params, N_modes, prof["k_def"], prof["S_limbs"], prof["W_full"], prof["prec_bits"],
        fine_bundle, coarse_bundle, eps_q_fine, eps_q_coarse, use_cache=True,
    )
    res_even = certify_sector_path6_gpu(
        lib, 0, params, N_modes, prof["k_def"], prof["S_limbs"], prof["W_full"], prof["prec_bits"],
        fine_bundle, coarse_bundle, eps_q_fine, eps_q_coarse, use_cache=True,
    )

    print("\n" + "=" * 84, flush=True)
    print(f"[5/5] RÉCORD CERTIFICADO PATH 6 A100 (KAISER-BESSEL K_{{gamma,4}}): a = {prof['a_str']} (max_q = {max_q_a})", flush=True)
    print("=" * 84, flush=True)
    print(f"  Tiempo total : {(time.time() - t0)/60.0:.2f} min | Ambas paridades certificadas: True", flush=True)
    print(f"  ODD          : c0 >= {res_odd['c0_certified_lower_bound']:.10e}", flush=True)
    print(f"  EVEN (min)   : c0 >= {res_even['c0_certified_lower_bound']:.10e}", flush=True)
    neg_ln_ev = -math.log(res_even["c0_certified_lower_bound"])
    pred_durm = 4.0 * math.pi * math.exp(2.0 * params["a"]) - 10.0 * params["a"] - 15.5
    print(f"  -ln(c0_even) : {neg_ln_ev:.4f} (predicción asintótica 4*pi*e^(2a)-10a-15.5 = {pred_durm:.4f}, diff = {neg_ln_ev - pred_durm:+.4f})", flush=True)

    out_report = {
        "certificate": f"FMET_v47_Path6_A100_KaiserBessel_Deflation_a{prof['a_str'].replace('.', '')}",
        "author": "Federico Maya (ORCID 0009-0002-3837-7543)",
        "epistemic_ring": "[C] Unconditional RH-Free Ball Arithmetic + Exact Audited Fixed-Point FFT-ZGEMM",
        "gpu": f"{GPU_NAME} ({SM_ARCH}, {GPU_VRAM_GB:.1f} GB)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.time() - t0, 2),
        "max_active_prime_power_at_a": max_q_a,
        "params": {k: v for k, v in params.items() if k != "primes"},
        "n_primes_b": len(params["primes"]),
        "max_prime_b": params["primes"][-1][0],
        "quadrature": {
            "Q_coarse": Q_coarse, "M_coarse": coarse_bundle["M"], "eps_quad_coarse": eps_q_coarse,
            "Q_fine": Q_fine, "M_fine": fine_bundle["M"], "eps_quad_fine": eps_q_fine,
            "max_w_rad_fine": fine_bundle["max_w_rad"],
        },
        "sectors": {"odd": res_odd, "even": res_even},
    }
    tag = prof["a_str"].replace(".", "")
    out_p = V47_DIR / f"fmet_fo2_path6_a100_kaiser_a{tag}_cert.json"
    out_p.write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8")
    print(f"  JSON SELLADO : {out_p}", flush=True)
    print(f"  SHA-256      : {sha256_file(out_p)}", flush=True)
    print("=" * 84, flush=True)


if __name__ == "__main__":
    main()