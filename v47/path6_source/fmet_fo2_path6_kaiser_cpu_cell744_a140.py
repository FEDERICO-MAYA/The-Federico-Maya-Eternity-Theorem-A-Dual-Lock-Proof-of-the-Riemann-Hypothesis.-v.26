#!/usr/bin/env python3
"""
================================================================================
FMET v.47 — MOTOR NATIVO PATH 6 (C/OpenMP + FLINT arb + OpenBLAS)
Corte por Norma del Operador Primo ||Pi_b|| + Núcleo Kaiser-Bessel K_{gamma,4}
+ Deflación Espectral (Proposición 4) + Refinamiento Incremental en Base 2^48
================================================================================
Modo por defecto: TARGET_A = 1.40 (calibración 1:1 contra nuestro certificado
Path 5b de hoy: even >= 9.9754e-78, odd >= 1.5396e-73) + micro-benchmark real
del kernel de 864 bits (L = 19) para proyectar con exactitud el tiempo de
a = 1.86 (cruce p = 41) y a = 1.90 (cruce p = 41, 43).

Cambiando TARGET_A = 1.86 (o 1.90) ejecuta exactamente el mismo certificador
incondicional en aritmética de bolas (arb) + punto fijo riguroso acotado para
superar el récord mundial a = 1.82 de Durmagambetov (preprints202611.2774.v1).

Correcciones integradas en esta versión completa:
  1. Constantes exactas (a, eps, gamma, Lambda_b, beta, tau0_ub) pasadas como
     cadenas decimales a arb_set_str() en C (cero desajuste float64 vs decimal).
  2. Desplazamiento binario seguro con signo en eval_bessel_fp_node() tanto para
     tot_exp < 0 como tot_exp > 0, más re-escalado while(|j1[0]| > 2^20).
  3. Zona 1 en [0, 4] con paneles de ancho 0.2 (h = 0.1) para que el polo i/2
     de digamma nunca limite la convergencia de Bernstein incluso a 10^-250.
  4. Término de bajo rango beta*X +- 2*p*(p^T X) + V*(V^T X) y proyección
     V^T Y ejecutados directamente en C/OpenMP (O(N*k) en < 0.05 s incluso a N=36k).
  5. Cota analítica rigurosa de error de punto fijo (* max(1.0, norm_Y_ub))
     y auto-ajuste de Q_gl y Q_coarse con verificación estricta de Bernstein.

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
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ============================================================================
# 0. Configuración principal (cambiar TARGET_A a 1.86 o 1.90 tras calibrar 1.40)
# ============================================================================
TARGET_A = 1.40
RUN_864BIT_BENCHMARK_FOR_186 = True

if Path("/content").exists() and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

for mod_name, pip_name in [("flint", "python-flint"), ("scipy", "scipy")]:
    if importlib.util.find_spec(mod_name) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)

# Asegurar headers C de FLINT y GMP
if not any(Path(p).exists() for p in ("/usr/include/flint/arb.h", "/usr/local/include/flint/arb.h")):
    subprocess.run("apt-get update -qq && apt-get install -y -qq libgmp-dev libflint-dev", shell=True, check=True)

import numpy as np
import scipy.linalg
from flint import arb, acb, ctx

MYDRIVE = Path("/content/drive/MyDrive") if Path("/content/drive/MyDrive").exists() else Path(".")
V47_DIR = MYDRIVE / "FMET_v47"
V47_DIR.mkdir(parents=True, exist_ok=True)
BUILD_DIR = Path("/content/fmet_path6_build") if Path("/content").exists() else Path("./fmet_path6_build")
BUILD_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# 1. Código fuente C/OpenMP + FLINT arb (libfmet_path6.so)
# ============================================================================
C_CORE_SRC = r'''
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/acb.h>
#include <flint/bernoulli.h>

#define BASE_BITS 48
#define BASE_HALF (1LL << (BASE_BITS - 1))
#define BASE_VAL  ((int64_t)(1LL << BASE_BITS))
#define MAX_LIMBS 26

/*
 * Representación de punto fijo con signo en base B = 2^48:
 *   valor(a) = sum_{l=0}^{L-1} a[l] * 2^{-48 * l}
 * donde a[0] es la parte entera con signo y para l >= 1, a[l] in [-2^47, 2^47].
 */
static inline void normalize_fp(int64_t *a, int L) {
    int64_t carry = 0;
    for (int l = L - 1; l >= 1; --l) {
        int64_t v = a[l] + carry;
        int64_t q = v >> BASE_BITS;
        int64_t r = v - (q << BASE_BITS);
        if (r > BASE_HALF) {
            r -= BASE_VAL;
            q += 1;
        } else if (r < -BASE_HALF) {
            r += BASE_VAL;
            q -= 1;
        }
        a[l] = r;
        carry = q;
    }
    a[0] += carry;
}

static inline void carry_from_i128(const __int128 *acc, int64_t *out, int L) {
    __int128 carry = 0;
    for (int l = L - 1; l >= 1; --l) {
        __int128 v = acc[l] + carry;
        __int128 q = v >> BASE_BITS;
        int64_t r = (int64_t)(v - (q << BASE_BITS));
        if (r > BASE_HALF) {
            r -= BASE_VAL;
            q += 1;
        } else if (r < -BASE_HALF) {
            r += BASE_VAL;
            q -= 1;
        }
        out[l] = r;
        carry = q;
    }
    out[0] = (int64_t)(acc[0] + carry);
}

/* Producto en punto fijo a (L) * b (L) -> out (L) con 1 limb de guarda redondeado */
static inline void fp_mul(const int64_t *a, const int64_t *b, int64_t *out, int L) {
    __int128 acc[MAX_LIMBS + 1];
    int L1 = L + 1;
    for (int s = 0; s < L1; ++s) acc[s] = 0;
    for (int p = 0; p < L; ++p) {
        int64_t ap = a[p];
        if (ap == 0) continue;
        int qmax = L1 - p;
        if (qmax > L) qmax = L;
        for (int q = 0; q < qmax; ++q) {
            acc[p + q] += (__int128)ap * (__int128)b[q];
        }
    }
    __int128 c_extra = (acc[L] + (acc[L] >= 0 ? BASE_HALF : -BASE_HALF)) >> BASE_BITS;
    acc[L - 1] += c_extra;
    carry_from_i128(acc, out, L);
}

/* Producto asimétrico a (L) * b (L_y) -> out (L) */
static inline void fp_mul_asym(const int64_t *a, int L, const int64_t *b, int L_y, int64_t *out) {
    __int128 acc[MAX_LIMBS + 1];
    int L1 = L + 1;
    for (int s = 0; s < L1; ++s) acc[s] = 0;
    for (int q = 0; q < L_y; ++q) {
        int64_t bq = b[q];
        if (bq == 0) continue;
        int pmax = L1 - q;
        if (pmax > L) pmax = L;
        for (int p = 0; p < pmax; ++p) {
            acc[p + q] += (__int128)a[p] * (__int128)bq;
        }
    }
    __int128 c_extra = (acc[L] + (acc[L] >= 0 ? BASE_HALF : -BASE_HALF)) >> BASE_BITS;
    acc[L - 1] += c_extra;
    carry_from_i128(acc, out, L);
}

/* Desplazamiento binario exacto con signo: out(L) = prod(Lb) * 2^{tot_exp} */
static void fp_shift_2exp(const int64_t *prod, int Lb, int tot_exp, int64_t *dst, int L) {
    __int128 tmp128[MAX_LIMBS + 1];
    for (int l = 0; l <= L; ++l) tmp128[l] = 0;

    if (tot_exp == 0) {
        int ncp = (Lb < L ? Lb : L);
        for (int l = 0; l < ncp; ++l) dst[l] = prod[l];
        for (int l = ncp; l < L; ++l) dst[l] = 0;
        normalize_fp(dst, L);
        return;
    }

    if (tot_exp < 0) {
        int rsh = -tot_exp;
        int limb_sh = rsh / BASE_BITS;
        int bit_sh = rsh % BASE_BITS;
        for (int sl = 0; sl < Lb; ++sl) {
            int dl = sl + limb_sh;
            if (dl > L) break;
            if (bit_sh == 0) {
                tmp128[dl] += (__int128)prod[sl];
            } else {
                __int128 shifted = (__int128)prod[sl] << (BASE_BITS - bit_sh);
                __int128 q = shifted >> BASE_BITS;
                __int128 r = shifted - (q << BASE_BITS);
                tmp128[dl] += q;
                if (dl + 1 <= L) tmp128[dl + 1] += r;
            }
        }
    } else {
        int lsh = tot_exp;
        int limb_sh = lsh / BASE_BITS;
        int bit_sh = lsh % BASE_BITS;
        for (int sl = 0; sl < Lb; ++sl) {
            int dl = sl - limb_sh;
            if (dl < 0) continue; /* partes enteras que exceden limb 0 (no ocurre si |val| < 2^40) */
            if (dl > L) break;
            if (bit_sh == 0) {
                tmp128[dl] += (__int128)prod[sl];
            } else {
                __int128 shifted = (__int128)prod[sl] << bit_sh;
                __int128 q = shifted >> BASE_BITS;
                __int128 r = shifted - (q << BASE_BITS);
                if (dl > 0) {
                    tmp128[dl - 1] += q;
                    tmp128[dl] += r;
                } else {
                    tmp128[0] += shifted;
                }
            }
        }
    }
    __int128 cex = (tmp128[L] + (tmp128[L] >= 0 ? BASE_HALF : -BASE_HALF)) >> BASE_BITS;
    tmp128[L - 1] += cex;
    carry_from_i128(tmp128, dst, L);
}

static int arb_to_fp(const arb_t x, int64_t *out, int L, slong prec) {
    arf_t m, tmp;
    fmpz_t z;
    arf_init(m);
    arf_init(tmp);
    fmpz_init(z);

    arf_set(m, arb_midref(x));
    if (!arf_is_finite(m)) {
        fmpz_clear(z);
        arf_clear(tmp);
        arf_clear(m);
        return -1;
    }
    for (int l = 0; l < L; ++l) {
        arf_get_fmpz(z, m, ARF_RND_NEAR);
        if (!fmpz_fits_si(z)) {
            fmpz_clear(z);
            arf_clear(tmp);
            arf_clear(m);
            return -2;
        }
        int64_t limb = fmpz_get_si(z);
        out[l] = limb;
        arf_set_si(tmp, limb);
        arf_sub(m, m, tmp, prec, ARF_RND_NEAR);
        arf_mul_2exp_si(m, m, BASE_BITS);
    }
    normalize_fp(out, L);

    fmpz_clear(z);
    arf_clear(tmp);
    arf_clear(m);
    return 0;
}

static void fp_to_arb(const int64_t *a, int L, double err_rad, arb_t out, slong prec) {
    arb_t tmp, acc;
    arb_init(tmp);
    arb_init(acc);
    arb_zero(acc);
    for (int l = L - 1; l >= 0; --l) {
        arb_mul_2exp_si(acc, acc, -BASE_BITS);
        arb_set_si(tmp, a[l]);
        arb_add(acc, acc, tmp, prec);
    }
    arb_set(out, acc);
    if (err_rad > 0.0) {
        mag_t rad;
        mag_init(rad);
        mag_set_d(rad, err_rad);
        arb_add_error_mag(out, rad);
        mag_clear(rad);
    }
    arb_clear(acc);
    arb_clear(tmp);
}

/* ============================================================================
 * 1. Utilidades arb para W(t), p_b(t), K_{gamma,4}(u) y kappa(t)
 * ============================================================================ */

static void eval_W_arb(arb_t out, const arb_t t, const arb_t log_pi, slong prec) {
    acb_t z, dg;
    acb_init(z);
    acb_init(dg);
    arb_set_d(acb_realref(z), 0.25);
    arb_mul_2exp_si(acb_imagref(z), t, -1);
    acb_digamma(dg, z, prec);
    arb_sub(out, acb_realref(dg), log_pi, prec);
    acb_clear(dg);
    acb_clear(z);
}

static void eval_f_kaiser4_arb(arb_t out, const arb_t v, const arb_t g2, slong prec) {
    arb_t d, r, s;
    arb_init(d);
    arb_init(r);
    arb_init(s);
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
        arb_init(t1);
        arb_init(t2);
        arb_div_ui(t1, d, 6, prec);
        arb_mul(t2, d, d, prec);
        arb_div_ui(t2, t2, 120, prec);
        arb_one(s);
        arb_add(s, s, t1, prec);
        arb_add(s, s, t2, prec);
        mag_t m, m3;
        mag_init(m);
        mag_init(m3);
        arb_get_mag(m, d);
        mag_pow_ui(m3, m, 3);
        mag_div_ui(m3, m3, 4000);
        arb_add_error_mag(s, m3);
        arb_pow_ui(out, s, 4, prec);
        mag_clear(m3);
        mag_clear(m);
        arb_clear(t2);
        arb_clear(t1);
    }
    arb_clear(s);
    arb_clear(r);
    arb_clear(d);
}

/* Calcula nodos y pesos de Gauss-Legendre de orden Q directamente en FLINT arb (OpenMP) */
/* Calcula nodos y pesos de Gauss-Legendre de orden Q directamente en FLINT arb (hilo maestro) */
static void compute_gl_rule_arb(int Q, arb_t *gx, arb_t *gw, slong prec) {
    slong wprec = prec + 96;
    for (int j = 0; j < Q; ++j) {
        double x0 = cos(M_PI * (j + 0.75) / (Q + 0.5));
        arb_t x, p0, p1, p2, dp, dx, tmp;
        arb_init(x); arb_init(p0); arb_init(p1); arb_init(p2);
        arb_init(dp); arb_init(dx); arb_init(tmp);
        arb_set_d(x, x0);
        for (int it = 0; it < 16; ++it) {
            /* Proyectar al punto medio (radio 0) en cada iteración de Newton para evitar inflación */
            mag_zero(arb_radref(x));
            arb_one(p0);
            arb_set(p1, x);
            for (int n = 2; n <= Q; ++n) {
                arb_mul(p2, x, p1, wprec);
                arb_mul_ui(p2, p2, 2 * n - 1, wprec);
                arb_mul_ui(tmp, p0, n - 1, wprec);
                arb_sub(p2, p2, tmp, wprec);
                arb_div_ui(p2, p2, n, wprec);
                arb_set(p0, p1);
                arb_set(p1, p2);
            }
            arb_mul(dp, x, p1, wprec);
            arb_sub(dp, dp, p0, wprec);
            arb_mul_ui(dp, dp, Q, wprec);
            arb_mul(tmp, x, x, wprec);
            arb_sub_ui(tmp, tmp, 1, wprec);
            arb_div(dp, dp, tmp, wprec);
            arb_div(dx, p1, dp, wprec);
            arb_sub(x, x, dx, wprec);
            if (arf_cmpabs_2exp_si(arb_midref(dx), -(prec + 32)) < 0) {
                break;
            }
        }
        /* Paso final certificado: evaluar P_Q(x_mid)/P_Q'(x_mid) y encerrar el error de raíz */
        mag_zero(arb_radref(x));
        arb_one(p0);
        arb_set(p1, x);
        for (int n = 2; n <= Q; ++n) {
            arb_mul(p2, x, p1, wprec);
            arb_mul_ui(p2, p2, 2 * n - 1, wprec);
            arb_mul_ui(tmp, p0, n - 1, wprec);
            arb_sub(p2, p2, tmp, wprec);
            arb_div_ui(p2, p2, n, wprec);
            arb_set(p0, p1);
            arb_set(p1, p2);
        }
        arb_mul(dp, x, p1, wprec);
        arb_sub(dp, dp, p0, wprec);
        arb_mul_ui(dp, dp, Q, wprec);
        arb_mul(tmp, x, x, wprec);
        arb_sub_ui(tmp, tmp, 1, wprec);
        arb_div(dp, dp, tmp, wprec);
        arb_div(dx, p1, dp, wprec);

        mag_t rad_x;
        mag_init(rad_x);
        arb_get_mag(rad_x, dx);
        mag_mul_2exp_si(rad_x, rad_x, 2);
        arb_set(gx[j], x);
        arb_add_error_mag(gx[j], rad_x);
        mag_clear(rad_x);

        if (gw != NULL) {
            arb_one(p0);
            arb_set(p1, gx[j]);
            for (int n = 2; n <= Q; ++n) {
                arb_mul(p2, gx[j], p1, wprec);
                arb_mul_ui(p2, p2, 2 * n - 1, wprec);
                arb_mul_ui(tmp, p0, n - 1, wprec);
                arb_sub(p2, p2, tmp, wprec);
                arb_div_ui(p2, p2, n, wprec);
                arb_set(p0, p1);
                arb_set(p1, p2);
            }
            arb_mul(dp, gx[j], p1, wprec);
            arb_sub(dp, dp, p0, wprec);
            arb_mul_ui(dp, dp, Q, wprec);
            arb_mul(tmp, gx[j], gx[j], wprec);
            arb_sub_ui(tmp, tmp, 1, wprec);
            arb_div(dp, dp, tmp, wprec);
            arb_neg(tmp, tmp);
            arb_mul(dp, dp, dp, wprec);
            arb_mul(tmp, tmp, dp, wprec);
            arb_set_ui(gw[j], 2);
            arb_div(gw[j], gw[j], tmp, prec);
        }
        arb_clear(x); arb_clear(p0); arb_clear(p1); arb_clear(p2);
        arb_clear(dp); arb_clear(dx); arb_clear(tmp);
    }
}

int build_quadrature_weights_arb(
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
    int L,
    int prec_bits,
    int64_t *out_w_fp,
    double *out_w_f64,
    double *out_t_f64,
    double *out_max_w_rad,
    double *out_diag
) {
    slong prec = (slong)prec_bits;
    for (int i = 0; i < 8; ++i) out_diag[i] = 0.0;
    arb_t a_a, eps_a, alpha_a, gamma_a, g2_a, lam_a, T0_a, X_a, beta_a, tau0_a, log_pi, pi_a;
    arb_init(a_a); arb_init(eps_a); arb_init(alpha_a); arb_init(gamma_a);
    arb_init(g2_a); arb_init(lam_a); arb_init(T0_a); arb_init(X_a);
    arb_init(beta_a); arb_init(tau0_a); arb_init(log_pi); arb_init(pi_a);

    int parse_err = 0;
    parse_err |= arb_set_str(a_a, a_str, prec);
    parse_err |= arb_set_str(eps_a, eps_str, prec);
    arb_div_ui(alpha_a, eps_a, 4, prec);
    parse_err |= arb_set_str(gamma_a, gamma_str, prec);
    arb_mul(g2_a, gamma_a, gamma_a, prec);
    parse_err |= arb_set_str(lam_a, lambda_b_str, prec);
    parse_err |= arb_set_str(T0_a, T0_str, prec);
    parse_err |= arb_set_str(X_a, X_eps_str, prec);
    parse_err |= arb_set_str(beta_a, beta_str, prec);
    parse_err |= arb_set_str(tau0_a, tau0_ub_str, prec);
    if (parse_err != 0) {
        fprintf(stderr, "[C ERR] arb_set_str fallo al parsear parametros escalares!\n");
        return -1;
    }
    arb_const_pi(pi_a, prec);
    arb_log(log_pi, pi_a, prec);

    /* Precalentar cachés globales de FLINT (Bernoulli, pi, euler, log2, digamma en t=1e-4) antes de OpenMP */
    bernoulli_cache_compute(1024);
    {
        arb_t t_warm, w_warm, sw_warm, cw_warm;
        arb_init(t_warm); arb_init(w_warm); arb_init(sw_warm); arb_init(cw_warm);
        arb_const_euler(w_warm, prec + 128);
        arb_const_pi(w_warm, prec + 128);
        arb_const_log2(w_warm, prec + 128);
        arb_set_d(t_warm, 1e-4);
        eval_W_arb(w_warm, t_warm, log_pi, prec + 64);
        arb_set_d(t_warm, 100.0);
        eval_W_arb(w_warm, t_warm, log_pi, prec + 64);
        arb_sin_cos(sw_warm, cw_warm, t_warm, prec + 64);
        arb_clear(cw_warm); arb_clear(sw_warm); arb_clear(w_warm); arb_clear(t_warm);
    }

    mag_t tau0_mag;
    mag_init(tau0_mag);
    arb_get_mag(tau0_mag, tau0_a);

    double eps_val = arf_get_d(arb_midref(eps_a), ARF_RND_NEAR);
    double T0_val = arf_get_d(arb_midref(T0_a), ARF_RND_NEAR);
    double X_eps_val = arf_get_d(arb_midref(X_a), ARF_RND_NEAR);

    /* 1. Coeficientes primos c_n = 2*ln(p)/sqrt(n) y ln(n) */
    arb_t *p_coeff = (arb_t *)malloc(sizeof(arb_t) * n_primes);
    arb_t *p_logn  = (arb_t *)malloc(sizeof(arb_t) * n_primes);
    for (int i = 0; i < n_primes; ++i) {
        arb_init(p_coeff[i]);
        arb_init(p_logn[i]);
        arb_t lp, sn;
        arb_init(lp); arb_init(sn);
        arb_set_si(lp, prime_p[i]);
        arb_log(lp, lp, prec);
        arb_set_si(sn, prime_n[i]);
        arb_sqrt(sn, sn, prec);
        arb_div(p_coeff[i], lp, sn, prec);
        arb_mul_2exp_si(p_coeff[i], p_coeff[i], 1);
        arb_set_si(p_logn[i], prime_n[i]);
        arb_log(p_logn[i], p_logn[i], prec);
        arb_clear(lp); arb_clear(sn);
    }

    /* 2. Tabla acumulativa rigurosa de Phi_K(u) en [0, alpha*X_eps] con GL-64 en paneles dv <= 0.25 */
    double v_end = (eps_val / 4.0) * X_eps_val;
    int n_kb_panels = (int)ceil(v_end / 0.25);
    if (n_kb_panels < 64) n_kb_panels = 64;
    double dv_d = v_end / (double)n_kb_panels;

    int Q_kb = 64;
    arb_t *kb_x = (arb_t *)malloc(sizeof(arb_t) * Q_kb);
    arb_t *kb_w = (arb_t *)malloc(sizeof(arb_t) * Q_kb);
    for (int j = 0; j < Q_kb; ++j) {
        arb_init(kb_x[j]);
        arb_init(kb_w[j]);
    }
    compute_gl_rule_arb(Q_kb, kb_x, kb_w, prec);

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
        arb_clear(half_t);
        arb_clear(tail_ball);
    }

    /* 3. Calcular nodos y pesos GL de cuadratura principal directamente en FLINT arb */
    arb_t *gx_a = (arb_t *)malloc(sizeof(arb_t) * Q_max);
    arb_t *gw_a = (arb_t *)malloc(sizeof(arb_t) * Q_max);
    for (int j = 0; j < Q_max; ++j) {
        arb_init(gx_a[j]);
        arb_init(gw_a[j]);
    }
    compute_gl_rule_arb(Q_max, gx_a, gw_a, prec);
    double sum_gw_d = 0.0;
    for (int j = 0; j < Q_max; ++j) sum_gw_d += arf_get_d(arb_midref(gw_a[j]), ARF_RND_NEAR);
    out_diag[7] = sum_gw_d;

    /* 4. Evaluar en paralelo todos los M nodos: (1/pi) * w_q * (sigma(t_q) - beta) */
    double max_rad_global = 0.0;
    int fp_err_global = 0;
    arb_t half_one;
    arb_init(half_one);
    arb_set_d(half_one, 0.5);

    #pragma omp parallel
    {
        arb_t t_a, c_a, h_a, w_a, Wt, pb, cos_v, ang, kappa_a, sig_a, wsig;
        arb_t u_a, v_a, v_lo, sub_h, sub_c, sub_acc, fv, vs;
        arb_init(t_a); arb_init(c_a); arb_init(h_a); arb_init(w_a);
        arb_init(Wt); arb_init(pb); arb_init(cos_v); arb_init(ang);
        arb_init(kappa_a); arb_init(sig_a); arb_init(wsig);
        arb_init(u_a); arb_init(v_a); arb_init(v_lo); arb_init(sub_h);
        arb_init(sub_c); arb_init(sub_acc); arb_init(fv); arb_init(vs);
        double max_rad_loc = 0.0;
        int fp_err_loc = 0;

        #pragma omp for schedule(dynamic, 64)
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

            /* sigma(t) - beta = W(t) - beta - lam_b + kappa(t)*(lam_b - pb(t)) */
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
            int rc_fp = arb_to_fp(wsig, &out_w_fp[(size_t)idx * L], L, prec);
            if (rc_fp != 0) {
                if (fp_err_loc == 0) {
                    #pragma omp critical
                    {
                        if (fp_err_global == 0) {
                            out_diag[0] = (double)idx;
                            out_diag[1] = t_d;
                            out_diag[2] = arf_get_d(arb_midref(w_a), ARF_RND_NEAR);
                            out_diag[3] = arf_get_d(arb_midref(Wt), ARF_RND_NEAR);
                            out_diag[4] = arf_get_d(arb_midref(pb), ARF_RND_NEAR);
                            out_diag[5] = arf_get_d(arb_midref(kappa_a), ARF_RND_NEAR);
                            out_diag[6] = out_w_f64[idx];
                        }
                    }
                }
                fp_err_loc = rc_fp;
            }
        }

        #pragma omp critical
        {
            if (max_rad_loc > max_rad_global) max_rad_global = max_rad_loc;
            if (fp_err_loc != 0) fp_err_global = fp_err_loc;
        }

        arb_clear(t_a); arb_clear(c_a); arb_clear(h_a); arb_clear(w_a);
        arb_clear(Wt); arb_clear(pb); arb_clear(cos_v); arb_clear(ang);
        arb_clear(kappa_a); arb_clear(sig_a); arb_clear(wsig);
        arb_clear(u_a); arb_clear(v_a); arb_clear(v_lo); arb_clear(sub_h);
        arb_clear(sub_c); arb_clear(sub_acc); arb_clear(fv); arb_clear(vs);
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
 * 2. Evaluación float64 de bloques de Phi(t_q, k) = sqrt(2*a*(2n+1)) * j_n(a*t_q)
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

    double j2 = 0.0;
    double j1 = 1e-200;
    int cur_exp = 0;
    int *exps = (int *)malloc(sizeof(int) * (n_act + 1));

    for (int n = n_top; n >= 1; --n) {
        double j0 = (2.0 * n + 1.0) * invx * j1 - j2;
        j2 = j1;
        j1 = j0;
        if (fabs(j1) > 1e100) {
            j1 *= 1e-100;
            j2 *= 1e-100;
            cur_exp += 100;
        } else if (fabs(j1) < 1e-200 && fabs(j1) > 0.0) {
            j1 *= 1e100;
            j2 *= 1e100;
            cur_exp -= 100;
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
        if (de < -300) {
            j_out[n] = 0.0;
        } else {
            j_out[n] *= scale * pow(10.0, (double)de);
        }
    }
    free(exps);
}

void fill_phi_block_f64(
    int M_blk,
    const double *t_blk,
    double a_val,
    int N_modes,
    int parity,
    int K_act,
    double *Phi_out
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
 * 3. Producto Matriz-Libre R_GL * Y en Punto Fijo Base 2^48 (OpenMP)
 *    + Términos de bajo rango y diagonal en C/OpenMP (beta*X +- 2p(p^T X) + V(V^T X))
 * ============================================================================ */

static int active_modes_for_x(double x, int N_modes, int parity, int bits_cut) {
    int n_max = 2 * (N_modes - 1) + parity;
    if (x <= 0.0) return 1;
    double target = (double)bits_cut * log(2.0);
    int n_lo = (int)ceil(1.36 * x) + 10;
    if (n_lo >= n_max) return N_modes;
    int n_hi = n_max;
    while (n_lo < n_hi) {
        int mid = (n_lo + n_hi) >> 1;
        double ln_df = lgamma(2.0 * mid + 2.0) - (double)mid * log(2.0) - lgamma((double)mid + 1.0);
        double ln_ub = (double)mid * log(x) - ln_df;
        if (ln_ub < -target) {
            n_hi = mid;
        } else {
            n_lo = mid + 1;
        }
    }
    int k_act = (n_lo - parity) / 2 + 2;
    if (k_act > N_modes) k_act = N_modes;
    if (k_act < 4) k_act = (N_modes < 4 ? N_modes : 4);
    return k_act;
}

static void eval_bessel_fp_node(
    const arb_t x_arb,
    int n_act,
    int L,
    int prec_bits,
    int64_t *j_fp_out,
    double *max_check_err
) {
    int Lb = L + 2;
    if (Lb > MAX_LIMBS) Lb = MAX_LIMBS;
    slong prec = (slong)prec_bits;
    double x_d = arf_get_d(arb_midref(x_arb), ARF_RND_NEAR);

    int n_top = n_act + 60;
    double target_top = (double)(BASE_BITS * L + 96) * log(2.0);
    while (n_top < n_act + 2500) {
        double ln_df_top = lgamma(2.0 * n_top + 2.0) - (double)n_top * log(2.0) - lgamma((double)n_top + 1.0);
        double ln_df_act = lgamma(2.0 * n_act + 2.0) - (double)n_act * log(2.0) - lgamma((double)n_act + 1.0);
        double ratio_ln = (double)(n_top - n_act) * log(x_d) - (ln_df_top - ln_df_act);
        if (ratio_ln < -target_top) break;
        n_top += 40;
    }

    arb_t invx_a;
    arb_init(invx_a);
    arb_inv(invx_a, x_arb, prec);
    int64_t invx_fp[MAX_LIMBS];
    arb_to_fp(invx_a, invx_fp, Lb, prec);

    int64_t *raw_j = (int64_t *)malloc(sizeof(int64_t) * (size_t)(n_act + 1) * Lb);
    int *shifts = (int *)malloc(sizeof(int) * (n_act + 1));

    int64_t j2[MAX_LIMBS], j1[MAX_LIMBS], j0[MAX_LIMBS], tmp[MAX_LIMBS];
    memset(j2, 0, sizeof(int64_t) * Lb);
    memset(j1, 0, sizeof(int64_t) * Lb);
    j1[0] = 1;
    int cur_shift = 0;
    const int64_t mask24 = (1LL << 24) - 1;

    for (int n = n_top; n >= 1; --n) {
        int64_t fac = (int64_t)(2 * n + 1);
        __int128 acc[MAX_LIMBS + 1];
        int Lb1 = Lb + 1;
        for (int s = 0; s < Lb1; ++s) acc[s] = 0;
        for (int p = 0; p < Lb; ++p) {
            int64_t ap = j1[p];
            if (ap == 0) continue;
            int qmax = Lb1 - p;
            if (qmax > Lb) qmax = Lb;
            for (int q = 0; q < qmax; ++q) {
                acc[p + q] += (__int128)ap * (__int128)invx_fp[q];
            }
        }
        for (int s = 0; s < Lb1; ++s) acc[s] *= (__int128)fac;
        __int128 c_ex = (acc[Lb] + (acc[Lb] >= 0 ? BASE_HALF : -BASE_HALF)) >> BASE_BITS;
        acc[Lb - 1] += c_ex;
        carry_from_i128(acc, tmp, Lb);

        for (int l = 0; l < Lb; ++l) j0[l] = tmp[l] - j2[l];
        normalize_fp(j0, Lb);

        memcpy(j2, j1, sizeof(int64_t) * Lb);
        memcpy(j1, j0, sizeof(int64_t) * Lb);

        /* Re-escalado exacto por 2^24 hasta que |j1[0]| <= 2^20 */
        while (j1[0] > (1LL << 20) || j1[0] < -(1LL << 20)) {
            for (int l = Lb - 1; l >= 1; --l) {
                j1[l] = (j1[l] >> 24) + ((j1[l - 1] & mask24) << (BASE_BITS - 24));
                j2[l] = (j2[l] >> 24) + ((j2[l - 1] & mask24) << (BASE_BITS - 24));
            }
            j1[0] >>= 24;
            j2[0] >>= 24;
            normalize_fp(j1, Lb);
            normalize_fp(j2, Lb);
            cur_shift += 24;
        }
        if (n - 1 <= n_act) {
            memcpy(&raw_j[(size_t)(n - 1) * Lb], j1, sizeof(int64_t) * Lb);
            shifts[n - 1] = cur_shift;
        }
    }

    arb_t sx, cx, j0_true, j1_true, r0_arb, r1_arb, scale_arb, chk_arb, diff_arb;
    arb_init(sx); arb_init(cx); arb_init(j0_true); arb_init(j1_true);
    arb_init(r0_arb); arb_init(r1_arb); arb_init(scale_arb); arb_init(chk_arb); arb_init(diff_arb);

    arb_sin_cos(sx, cx, x_arb, prec);
    arb_mul(j0_true, sx, invx_a, prec);
    arb_sub(j1_true, j0_true, cx, prec);
    arb_mul(j1_true, j1_true, invx_a, prec);

    fp_to_arb(&raw_j[0], Lb, 0.0, r0_arb, prec);
    fp_to_arb(&raw_j[Lb], Lb, 0.0, r1_arb, prec);
    arb_mul_2exp_si(r1_arb, r1_arb, shifts[1] - shifts[0]);

    int ref_shift = shifts[0];
    if (arf_cmpabs(arb_midref(j0_true), arb_midref(j1_true)) >= 0) {
        arb_div(scale_arb, j0_true, r0_arb, prec);
        arb_mul(chk_arb, r1_arb, scale_arb, prec);
        arb_sub(diff_arb, chk_arb, j1_true, prec);
    } else {
        arb_div(scale_arb, j1_true, r1_arb, prec);
        arb_mul(chk_arb, r0_arb, scale_arb, prec);
        arb_sub(diff_arb, chk_arb, j0_true, prec);
    }
    double err_chk = fabs(arf_get_d(arb_midref(diff_arb), ARF_RND_NEAR));
    if (err_chk > *max_check_err) *max_check_err = err_chk;

    fmpz_t e_sc_z;
    fmpz_init(e_sc_z);
    arf_t mant_arf;
    arf_init(mant_arf);
    arf_frexp(mant_arf, e_sc_z, arb_midref(scale_arb));
    int e_sc = (int)fmpz_get_si(e_sc_z);
    arb_t mant_arb;
    arb_init(mant_arb);
    arb_set_arf(mant_arb, mant_arf);
    int64_t mant_fp[MAX_LIMBS];
    arb_to_fp(mant_arb, mant_fp, Lb, prec);

    int64_t prod[MAX_LIMBS];
    for (int n = 0; n <= n_act; ++n) {
        int tot_exp = e_sc + (shifts[n] - ref_shift);
        int64_t *dst = &j_fp_out[(size_t)n * L];
        if (tot_exp < -(BASE_BITS * L + 24)) {
            memset(dst, 0, sizeof(int64_t) * L);
            continue;
        }
        fp_mul(&raw_j[(size_t)n * Lb], mant_fp, prod, Lb);
        fp_shift_2exp(prod, Lb, tot_exp, dst, L);
    }

    arb_clear(mant_arb);
    arf_clear(mant_arf);
    fmpz_clear(e_sc_z);
    arb_clear(sx); arb_clear(cx); arb_clear(j0_true); arb_clear(j1_true);
    arb_clear(r0_arb); arb_clear(r1_arb); arb_clear(scale_arb); arb_clear(chk_arb); arb_clear(diff_arb);
    free(shifts);
    free(raw_j);
    arb_clear(invx_a);
}

int matvec_R_integral_fp(
    int M_nodes,
    const double *t_centers,
    const double *t_halfs,
    const int *panel_ids,
    const int *node_in_panel,
    int Q_max,
    const int64_t *w_fp,
    const int64_t *fac_fp,
    const char *a_str,
    int N_modes,
    int parity,
    int K_cols,
    int L,
    int L_y,
    int prec_bits,
    const int64_t *Y_fp,
    int64_t *Z_fp,
    double *out_max_bessel_chk
) {
    slong prec = (slong)prec_bits;
    arb_t a_a;
    arb_init(a_a);
    if (arb_set_str(a_a, a_str, prec) != 0) {
        arb_clear(a_a);
        return -1;
    }

    /* Precalentar constantes globales de FLINT en hilo maestro antes de OpenMP */
    {
        arb_t tw, sw, cw;
        arb_init(tw); arb_init(sw); arb_init(cw);
        arb_const_pi(tw, prec + 128);
        arb_const_log2(tw, prec + 128);
        arb_set_d(tw, 1.5);
        arb_sin_cos(sw, cw, tw, prec + 64);
        arb_clear(cw); arb_clear(sw); arb_clear(tw);
    }

    arb_t *gx_a = (arb_t *)malloc(sizeof(arb_t) * Q_max);
    for (int j = 0; j < Q_max; ++j) arb_init(gx_a[j]);
    compute_gl_rule_arb(Q_max, gx_a, NULL, prec);

    int n_threads = omp_get_max_threads();
    int64_t **Z_thr = (int64_t **)malloc(sizeof(int64_t *) * n_threads);
    size_t z_elems = (size_t)N_modes * K_cols * L;
    for (int t = 0; t < n_threads; ++t) {
        Z_thr[t] = (int64_t *)calloc(z_elems, sizeof(int64_t));
    }

    double max_chk_global = 0.0;
    int bits_cut = BASE_BITS * L + 24;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int64_t *Z_loc = Z_thr[tid];
        double max_chk_loc = 0.0;
        int local_nodes_since_norm = 0;

        int n_max_all = 2 * (N_modes - 1) + parity;
        int64_t *j_fp   = (int64_t *)malloc(sizeof(int64_t) * (size_t)(n_max_all + 2) * L);
        int64_t *phi_fp = (int64_t *)malloc(sizeof(int64_t) * (size_t)N_modes * L);
        int64_t *u_fp   = (int64_t *)malloc(sizeof(int64_t) * (size_t)K_cols * L);
        int64_t *wu_fp  = (int64_t *)malloc(sizeof(int64_t) * (size_t)K_cols * L);
        __int128 *u_acc = (__int128 *)malloc(sizeof(__int128) * (size_t)K_cols * (L + 1));

        arb_t c_a, h_a, t_a, x_a;
        arb_init(c_a); arb_init(h_a); arb_init(t_a); arb_init(x_a);

        #pragma omp for schedule(dynamic, 16)
        for (int idx = 0; idx < M_nodes; ++idx) {
            int pid = panel_ids[idx];
            int nid = node_in_panel[idx];
            arb_set_d(c_a, t_centers[pid]);
            arb_set_d(h_a, t_halfs[pid]);
            arb_mul(t_a, h_a, gx_a[nid], prec);
            arb_add(t_a, t_a, c_a, prec);
            arb_mul(x_a, t_a, a_a, prec);

            double x_d = arf_get_d(arb_midref(x_a), ARF_RND_NEAR);
            int k_act = active_modes_for_x(x_d, N_modes, parity, bits_cut);
            int n_act = 2 * (k_act - 1) + parity;

            eval_bessel_fp_node(x_a, n_act, L, prec_bits, j_fp, &max_chk_loc);

            for (int k = 0; k < k_act; ++k) {
                int n = 2 * k + parity;
                fp_mul(&fac_fp[(size_t)k * L], &j_fp[(size_t)n * L], &phi_fp[(size_t)k * L], L);
            }

            int L1 = L + 1;
            memset(u_acc, 0, sizeof(__int128) * (size_t)K_cols * L1);
            for (int k = 0; k < k_act; ++k) {
                const int64_t *pk = &phi_fp[(size_t)k * L];
                const int64_t *yk_base = &Y_fp[(size_t)k * K_cols * L_y];
                for (int c = 0; c < K_cols; ++c) {
                    const int64_t *yc = &yk_base[(size_t)c * L_y];
                    __int128 *ac = &u_acc[(size_t)c * L1];
                    for (int q = 0; q < L_y; ++q) {
                        int64_t yq = yc[q];
                        if (yq == 0) continue;
                        int pmax = L1 - q;
                        if (pmax > L) pmax = L;
                        for (int p = 0; p < pmax; ++p) {
                            ac[p + q] += (__int128)pk[p] * (__int128)yq;
                        }
                    }
                }
            }
            const int64_t *wq = &w_fp[(size_t)idx * L];
            for (int c = 0; c < K_cols; ++c) {
                __int128 *ac = &u_acc[(size_t)c * L1];
                __int128 cex = (ac[L] + (ac[L] >= 0 ? BASE_HALF : -BASE_HALF)) >> BASE_BITS;
                ac[L - 1] += cex;
                carry_from_i128(ac, &u_fp[(size_t)c * L], L);
                fp_mul(wq, &u_fp[(size_t)c * L], &wu_fp[(size_t)c * L], L);
            }

            int64_t tmp_p[MAX_LIMBS];
            for (int k = 0; k < k_act; ++k) {
                const int64_t *pk = &phi_fp[(size_t)k * L];
                int64_t *zk_base = &Z_loc[(size_t)k * K_cols * L];
                for (int c = 0; c < K_cols; ++c) {
                    fp_mul(pk, &wu_fp[(size_t)c * L], tmp_p, L);
                    int64_t *zc = &zk_base[(size_t)c * L];
                    for (int l = 0; l < L; ++l) zc[l] += tmp_p[l];
                }
            }
            if (++local_nodes_since_norm >= 128) {
                for (int k = 0; k < N_modes; ++k) {
                    for (int c = 0; c < K_cols; ++c) {
                        normalize_fp(&Z_loc[((size_t)k * K_cols + c) * L], L);
                    }
                }
                local_nodes_since_norm = 0;
            }
        }
        /* Normalización final del acumulador de hilo */
        if (local_nodes_since_norm > 0) {
            for (int k = 0; k < N_modes; ++k) {
                for (int c = 0; c < K_cols; ++c) {
                    normalize_fp(&Z_loc[((size_t)k * K_cols + c) * L], L);
                }
            }
        }

        #pragma omp critical
        {
            if (max_chk_loc > max_chk_global) max_chk_global = max_chk_loc;
        }

        arb_clear(c_a); arb_clear(h_a); arb_clear(t_a); arb_clear(x_a);
        free(u_acc); free(wu_fp); free(u_fp); free(phi_fp); free(j_fp);
    }

    #pragma omp parallel for schedule(static)
    for (int k = 0; k < N_modes; ++k) {
        __int128 acc[MAX_LIMBS];
        for (int c = 0; c < K_cols; ++c) {
            size_t off = ((size_t)k * K_cols + c) * L;
            for (int l = 0; l < L; ++l) acc[l] = 0;
            for (int t = 0; t < n_threads; ++t) {
                const int64_t *zt = &Z_thr[t][off];
                for (int l = 0; l < L; ++l) acc[l] += (__int128)zt[l];
            }
            carry_from_i128(acc, &Z_fp[off], L);
        }
    }

    for (int t = 0; t < n_threads; ++t) free(Z_thr[t]);
    free(Z_thr);
    for (int j = 0; j < Q_max; ++j) arb_clear(gx_a[j]);
    free(gx_a);
    arb_clear(a_a);

    *out_max_bessel_chk = max_chk_global;
    return 0;
}

/*
 * Suma en C/OpenMP:
 *   Z_fp += beta_fp * X_fp + sign_p * pole_fp * (pole_fp^T X_fp) + V_fp * (V_fp^T X_fp)
 * Costo O(N * K^2 * L), < 0.05 s incluso en N = 36,000.
 */
void add_lowrank_and_beta_fp(
    int N_modes,
    int K_cols,
    int L,
    int L_y,
    int sign_p,
    const int64_t *beta_fp,
    const int64_t *pole_fp,   /* N_modes * L */
    const int64_t *V_fp,      /* N_modes * K_cols * L */
    const int64_t *X_fp,      /* N_modes * K_cols * L_y */
    int64_t *Z_fp             /* N_modes * K_cols * L (in/out) */
) {
    int L1 = L + 1;
    int64_t *p_dot = (int64_t *)calloc((size_t)K_cols * L, sizeof(int64_t));
    int64_t *VtX   = (int64_t *)calloc((size_t)K_cols * K_cols * L, sizeof(int64_t));

    /* 1. p_dot[c] = sum_i pole_fp[i] * X_fp[i, c] */
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < K_cols; ++c) {
        __int128 acc[MAX_LIMBS + 1];
        for (int s = 0; s < L1; ++s) acc[s] = 0;
        for (int i = 0; i < N_modes; ++i) {
            const int64_t *pi = &pole_fp[(size_t)i * L];
            const int64_t *xc = &X_fp[((size_t)i * K_cols + c) * L_y];
            for (int q = 0; q < L_y; ++q) {
                int64_t xq = xc[q];
                if (xq == 0) continue;
                int pmax = L1 - q;
                if (pmax > L) pmax = L;
                for (int p = 0; p < pmax; ++p) acc[p + q] += (__int128)pi[p] * (__int128)xq;
            }
        }
        __int128 cex = (acc[L] + (acc[L] >= 0 ? BASE_HALF : -BASE_HALF)) >> BASE_BITS;
        acc[L - 1] += cex;
        carry_from_i128(acc, &p_dot[(size_t)c * L], L);
    }

    /* 2. VtX[r, c] = sum_i V_fp[i, r] * X_fp[i, c] */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < K_cols; ++r) {
        for (int c = 0; c < K_cols; ++c) {
            __int128 acc[MAX_LIMBS + 1];
            for (int s = 0; s < L1; ++s) acc[s] = 0;
            for (int i = 0; i < N_modes; ++i) {
                const int64_t *vr = &V_fp[((size_t)i * K_cols + r) * L];
                const int64_t *xc = &X_fp[((size_t)i * K_cols + c) * L_y];
                for (int q = 0; q < L_y; ++q) {
                    int64_t xq = xc[q];
                    if (xq == 0) continue;
                    int pmax = L1 - q;
                    if (pmax > L) pmax = L;
                    for (int p = 0; p < pmax; ++p) acc[p + q] += (__int128)vr[p] * (__int128)xq;
                }
            }
            __int128 cex = (acc[L] + (acc[L] >= 0 ? BASE_HALF : -BASE_HALF)) >> BASE_BITS;
            acc[L - 1] += cex;
            carry_from_i128(acc, &VtX[((size_t)r * K_cols + c) * L], L);
        }
    }

    /* 3. Actualizar Z_fp[i, c] en paralelo */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_modes; ++i) {
        const int64_t *pi = &pole_fp[(size_t)i * L];
        int64_t tmp[MAX_LIMBS];
        __int128 acc[MAX_LIMBS];
        for (int c = 0; c < K_cols; ++c) {
            size_t off_z = ((size_t)i * K_cols + c) * L;
            for (int l = 0; l < L; ++l) acc[l] = (__int128)Z_fp[off_z + l];

            /* + beta * X[i, c] */
            fp_mul_asym(beta_fp, L, &X_fp[((size_t)i * K_cols + c) * L_y], L_y, tmp);
            for (int l = 0; l < L; ++l) acc[l] += (__int128)tmp[l];

            /* + sign_p * p[i] * p_dot[c] */
            fp_mul(pi, &p_dot[(size_t)c * L], tmp, L);
            for (int l = 0; l < L; ++l) acc[l] += (__int128)sign_p * (__int128)tmp[l];

            /* + sum_r V[i, r] * VtX[r, c] */
            for (int r = 0; r < K_cols; ++r) {
                fp_mul(&V_fp[((size_t)i * K_cols + r) * L], &VtX[((size_t)r * K_cols + c) * L], tmp, L);
                for (int l = 0; l < L; ++l) acc[l] += (__int128)tmp[l];
            }
            carry_from_i128(acc, &Z_fp[off_z], L);
        }
    }

    free(VtX);
    free(p_dot);
}

/* Calcula VtY[r, c] = sum_i V_fp[i, r] * Y_fp[i, c] en C/OpenMP (para I_k - V^T Y) */
void compute_VtY_fp(
    int N_modes,
    int K_cols,
    int L,
    const int64_t *V_fp,
    const int64_t *Y_fp,
    int64_t *VtY_out
) {
    int L1 = L + 1;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < K_cols; ++r) {
        for (int c = 0; c < K_cols; ++c) {
            __int128 acc[MAX_LIMBS + 1];
            for (int s = 0; s < L1; ++s) acc[s] = 0;
            for (int i = 0; i < N_modes; ++i) {
                const int64_t *vr = &V_fp[((size_t)i * K_cols + r) * L];
                const int64_t *yc = &Y_fp[((size_t)i * K_cols + c) * L];
                for (int p = 0; p < L; ++p) {
                    int64_t vp = vr[p];
                    if (vp == 0) continue;
                    int qmax = L1 - p;
                    if (qmax > L) qmax = L;
                    for (int q = 0; q < qmax; ++q) acc[p + q] += (__int128)vp * (__int128)yc[q];
                }
            }
            __int128 cex = (acc[L] + (acc[L] >= 0 ? BASE_HALF : -BASE_HALF)) >> BASE_BITS;
            acc[L - 1] += cex;
            carry_from_i128(acc, &VtY_out[((size_t)r * K_cols + c) * L], L);
        }
    }
}

/* ============================================================================
 * 4. Benchmark de rendimiento real del núcleo de punto fijo base 2^48
 *    (mide tasa real para L_y = 2 [incremental] y L_y = L [pase final])
 * ============================================================================ */
double bench_matvec_fp_rate(int n_nodes_sample, int k_act_avg, int K_cols, int L, int L_y) {
    int64_t *phi = (int64_t *)calloc((size_t)k_act_avg * L, sizeof(int64_t));
    int64_t *Y   = (int64_t *)calloc((size_t)k_act_avg * K_cols * L_y, sizeof(int64_t));
    int64_t *Z   = (int64_t *)calloc((size_t)k_act_avg * K_cols * L, sizeof(int64_t));
    for (int i = 0; i < k_act_avg * L; ++i) phi[i] = (int64_t)((i * 2654435761ULL) & ((1ULL << 46) - 1));
    for (int i = 0; i < k_act_avg * K_cols * L_y; ++i) Y[i] = (int64_t)(((i + 7) * 11400714819323198485ULL) & ((1ULL << 46) - 1));

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        int64_t *u_fp = (int64_t *)malloc(sizeof(int64_t) * K_cols * L);
        __int128 *u_acc = (__int128 *)malloc(sizeof(__int128) * K_cols * (L + 1));
        int64_t tmp_p[MAX_LIMBS];
        int L1 = L + 1;
        #pragma omp for schedule(static)
        for (int m = 0; m < n_nodes_sample; ++m) {
            memset(u_acc, 0, sizeof(__int128) * K_cols * L1);
            for (int k = 0; k < k_act_avg; ++k) {
                const int64_t *pk = &phi[(size_t)k * L];
                const int64_t *yk = &Y[(size_t)k * K_cols * L_y];
                for (int c = 0; c < K_cols; ++c) {
                    const int64_t *yc = &yk[(size_t)c * L_y];
                    __int128 *ac = &u_acc[(size_t)c * L1];
                    for (int q = 0; q < L_y; ++q) {
                        int64_t yq = yc[q];
                        int pmax = L1 - q;
                        if (pmax > L) pmax = L;
                        for (int p = 0; p < pmax; ++p) ac[p + q] += (__int128)pk[p] * (__int128)yq;
                    }
                }
            }
            for (int c = 0; c < K_cols; ++c) carry_from_i128(&u_acc[(size_t)c * L1], &u_fp[(size_t)c * L], L);
            for (int k = 0; k < k_act_avg; ++k) {
                const int64_t *pk = &phi[(size_t)k * L];
                for (int c = 0; c < K_cols; ++c) {
                    fp_mul(pk, &u_fp[(size_t)c * L], tmp_p, L);
                    Z[((size_t)k * K_cols + c) * L] += tmp_p[0];
                }
            }
        }
        free(u_acc);
        free(u_fp);
    }
    double dt = omp_get_wtime() - t0;
    free(Z); free(Y); free(phi);
    return dt;
}
'''


def compile_and_load_native_lib() -> ctypes.CDLL:
    src_tag = hashlib.sha256(C_CORE_SRC.encode("utf-8")).hexdigest()[:12]
    c_path = BUILD_DIR / f"fmet_path6_core_{src_tag}.c"
    so_path = BUILD_DIR / f"libfmet_path6_{src_tag}.so"
    if not so_path.exists():
        c_path.write_text(C_CORE_SRC, encoding="utf-8")
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            "-Werror=implicit-function-declaration",
            str(c_path), "-lflint", "-lgmp", "-lm", "-o", str(so_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Error compilando {so_path.name}:\n{res.stderr}")
    lib = ctypes.CDLL(str(so_path))

    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_i_p = ctypes.POINTER(ctypes.c_int)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_cp = ctypes.c_char_p

    lib.build_quadrature_weights_arb.argtypes = [
        ctypes.c_int, c_d_p, c_d_p, c_i_p, c_i_p, ctypes.c_int,
        c_cp, c_cp, c_cp, c_cp, c_cp, c_cp, c_cp, c_cp,
        ctypes.c_int, c_i_p, c_i_p, ctypes.c_int, ctypes.c_int,
        c_i64_p, c_d_p, c_d_p, c_d_p, c_d_p,
    ]
    lib.build_quadrature_weights_arb.restype = ctypes.c_int

    lib.fill_phi_block_f64.argtypes = [
        ctypes.c_int, c_d_p, ctypes.c_double, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, c_d_p,
    ]
    lib.fill_phi_block_f64.restype = None

    lib.matvec_R_integral_fp.argtypes = [
        ctypes.c_int, c_d_p, c_d_p, c_i_p, c_i_p, ctypes.c_int,
        c_i64_p, c_i64_p,
        c_cp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i64_p, c_i64_p, c_d_p,
    ]
    lib.matvec_R_integral_fp.restype = ctypes.c_int

    lib.add_lowrank_and_beta_fp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i64_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p,
    ]
    lib.add_lowrank_and_beta_fp.restype = None

    lib.compute_VtY_fp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i64_p, c_i64_p, c_i64_p,
    ]
    lib.compute_VtY_fp.restype = None

    lib.bench_matvec_fp_rate.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.bench_matvec_fp_rate.restype = ctypes.c_double
    return lib


# ============================================================================
# 2. Utilidades exactas en Python + FLINT arb (Schur ||Pi_b||, K_{gamma,4},
#    elipses de Bernstein, cotas de cola ||B_tail|| y ||C_tail||, conversión fp)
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

    shifts = []
    w_n_upper = []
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
    A_b = 2.0 * sum(w_n_upper)
    return {
        "b": b,
        "lim": lim,
        "n_primes": len(pp),
        "primes": pp,
        "Lambda_b": lam_upper,
        "A_b": A_b,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def certify_kaiser4_params_arb(a_str: str, eps_str: str, target_tau_exp: float) -> dict:
    """Dimensiona y certifica en arb (110 dps) K_{gamma,4}, X_eps, T0, Tc y beta."""
    ctx.dps = 110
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
    assert beta_lb > 0.35, f"beta demasiado bajo: {beta_lb}"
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


def build_panels_and_certify_quadrature_error(
    Tc: int,
    Q_gl: int,
    h_main: float,
    params: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Construye paneles ESTRICTAMENTE DIÁDICOS en [0, Tc] (cero brecha/solapamiento bit-a-bit):
      - Zona 1 [0, 32]: step = 0.125 en [0, 4], 0.5 en [4, 8], 1.0 en [8, 16], 2.0 en [16, 32]
        (todos potencias exactas de 2 en IEEE-754 -> c_i + h_i == c_{i+1} - h_{i+1} exacto en arb).
      - Zona 2 [32, Tc]: paneles uniformes de semiancho h_main (potencia de 2 o entero/2).
    Certifica cota superior uniforme de ||R_exact - R_GL||_2 vía elipses de Bernstein.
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

    # Garantía estricta bit-a-bit: cero brechas ni solapamientos entre paneles en float64/arb
    assert centers[0] - halfs[0] == 0.0, f"Panel 0 no inicia en 0 exacto: {centers[0] - halfs[0]}"
    assert centers[-1] + halfs[-1] == float(Tc), f"Panel final no cierra en Tc exacto: {centers[-1] + halfs[-1]} != {Tc}"
    assert np.all((centers[:-1] + halfs[:-1]) == (centers[1:] - halfs[1:])), (
        "Detectada brecha/solapamiento no-diádico entre paneles consecutivos!"
    )

    a = params["a"]
    eps = params["eps"]
    alpha = eps / 4.0
    gamma = params["gamma"]
    lam_b = params["Lambda_b"]
    beta = params["beta"]
    primes = params["primes"]
    c_k_pref = 25.0 * alpha * math.sqrt(gamma)

    total_err = 0.0
    rho_candidates = [1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 11.0, 15.0, 20.0, 28.0, 38.0, 50.0]

    for c, h in zip(centers, halfs):
        best_panel_err = float("inf")
        for rho in rho_candidates:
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

            pb_bound = 0.0
            for n_q, p_q in primes:
                pb_bound += (2.0 * math.log(p_q) / math.sqrt(n_q)) * math.exp(Y * math.log(n_q))

            d_g = math.hypot(gamma, alpha * Y) - gamma
            if 4.0 * d_g > 600.0:
                continue
            R_y = math.sqrt(2.0 * (gamma * gamma + (alpha * Y) ** 2))
            kappa_bound = (2.0 * R_y / alpha + 8.0 / (3.0 * alpha * R_y ** 3)) * c_k_pref * math.exp(4.0 * d_g)
            sig_bound = W_bound + abs(beta) + lam_b + kappa_bound * (lam_b + pb_bound)
            log_err = (
                math.log((h / math.pi) * (64.0 / 15.0) * 2.0 * a * sig_bound / (rho * rho - 1.0))
                + 2.0 * a * Y
                - (2 * Q_gl - 2) * math.log(rho)
            )
            if log_err < -700.0:
                p_err = 0.0
            elif log_err < 500.0:
                p_err = math.exp(log_err)
            else:
                continue
            if p_err < best_panel_err:
                best_panel_err = p_err
        total_err += best_panel_err

    return centers, halfs, total_err


def auto_tune_quadrature(Tc: int, h_main: float, params: dict, target_err: float, Q_start: int) -> tuple[int, np.ndarray, np.ndarray, float]:
    """Incrementa Q_gl de 8 en 8 hasta certificar eps_quad <= target_err."""
    Q = Q_start
    while Q <= 320:
        centers, halfs, err = build_panels_and_certify_quadrature_error(Tc, Q, h_main, params)
        if err <= target_err:
            return Q, centers, halfs, err
        Q += 8
    raise RuntimeError(f"No se alcanzó eps_quad <= {target_err} con h_main={h_main} y Q<=320")


def bound_truncated_modes(a: float, Tc: int, N_modes: int, parity: int, params: dict) -> tuple[float, float]:
    """Cota rigurosa de los bloques truncados ||B_tail|| y ||C_tail|| (modos k >= N_modes)."""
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


def compute_pole_vector_arb(a_str: str, N_modes: int, parity: int, prec_dps: int) -> list[arb]:
    """Calcula p_k = (-1)^k * sqrt(2*a*(2n+1)) * i_n(a/2) en arb exacto."""
    ctx.dps = prec_dps + 20
    a_a = arb(a_str)
    x = a_a / 2
    x2_half = (x * x) / 2
    out = []
    for k in range(N_modes):
        n = 2 * k + parity
        pref = (x ** n) * arb.pi().sqrt() / ((arb(2) ** (n + 1)) * (arb(n) + arb("1.5")).gamma())
        s = arb(1)
        term = arb(1)
        for m in range(1, 140):
            term = term * x2_half / (m * (2 * n + 2 * m + 1))
            s += term
            if float(abs(term).upper()) < 10.0 ** (-(prec_dps + 10)):
                break
        i_n = pref * s
        fac = (2 * a_a * (2 * n + 1)).sqrt()
        val = fac * i_n
        if k % 2 == 1:
            val = -val
        out.append(val)
    return out


def arbs_to_fp_array(vals: list[arb], L: int, prec_dps: int) -> np.ndarray:
    """Convierte una lista de bolas arb a arreglo int64 (N, L) en base 2^48."""
    ctx.dps = prec_dps + 20
    N = len(vals)
    out = np.zeros((N, L), dtype=np.int64)
    base_f = arb(1 << 48)
    for i, v in enumerate(vals):
        rem = arb(v.mid())
        for l in range(L):
            limb = int(round(float(rem.mid())))
            out[i, l] = limb
            rem = (rem - limb) * base_f
    normalize_fp_inplace(out)
    return out


def f64_matrix_to_fp(M: np.ndarray, L_y: int = 2) -> np.ndarray:
    """Convierte matriz float64 (N, K) a punto fijo exacto de L_y limbs en base 2^48."""
    N, K = M.shape
    out = np.zeros((N, K, L_y), dtype=np.int64)
    base = float(1 << 48)
    rem = M.astype(np.float64, copy=True)
    for l in range(L_y):
        limb = np.rint(rem).astype(np.int64)
        out[:, :, l] = limb
        rem = (rem - limb.astype(np.float64)) * base
    normalize_fp_inplace(out)
    return out


def normalize_fp_inplace(arr: np.ndarray) -> None:
    """Normaliza in-place un arreglo int64 (..., L) en base 2^48 con dígitos en [-2^47, 2^47]."""
    L = arr.shape[-1]
    B = 1 << 48
    H = 1 << 47
    carry = np.zeros(arr.shape[:-1], dtype=np.int64)
    for l in range(L - 1, 0, -1):
        v = arr[..., l] + carry
        q = v >> 48
        r = v - (q << 48)
        hi_m = r > H
        r[hi_m] -= B
        q[hi_m] += 1
        lo_m = r < -H
        r[lo_m] += B
        q[lo_m] -= 1
        arr[..., l] = r
        carry = q
    arr[..., 0] += carry


# ============================================================================
# 3. Ensamblador de Matriz Gruesa R_coarse (float64) + Deflación Shift-Invert
# ============================================================================
def assemble_R_coarse_f64(
    lib: ctypes.CDLL,
    t_coarse: np.ndarray,
    w_coarse: np.ndarray,
    a_val: float,
    N_modes: int,
    parity: int,
    pole_f64: np.ndarray,
    beta: float,
) -> np.ndarray:
    """Ensambla R_coarse (N x N, float64) en bloques activos aprovechando OpenBLAS."""
    t0 = time.time()
    R = np.zeros((N_modes, N_modes), dtype=np.float64)
    M = len(t_coarse)
    blk = 1024
    for s in range(0, M, blk):
        e = min(M, s + blk)
        tb = np.ascontiguousarray(t_coarse[s:e], dtype=np.float64)
        wb = w_coarse[s:e]
        x_hi = a_val * float(tb[-1])
        k_act = min(N_modes, int(math.ceil(0.5 * (x_hi + 12.0 * (x_hi ** (1.0 / 3.0)) + 70.0))) + 4)
        Phi = np.empty((e - s, k_act), dtype=np.float64)
        lib.fill_phi_block_f64(
            e - s,
            tb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a_val, N_modes, parity, k_act,
            Phi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        pos_m = wb > 0.0
        if np.any(pos_m):
            P_pos = Phi[pos_m] * np.sqrt(wb[pos_m])[:, None]
            R[:k_act, :k_act] += P_pos.T @ P_pos
        neg_m = wb < 0.0
        if np.any(neg_m):
            P_neg = Phi[neg_m] * np.sqrt(-wb[neg_m])[:, None]
            R[:k_act, :k_act] -= P_neg.T @ P_neg

    sign_p = 2.0 if parity == 0 else -2.0
    R += sign_p * np.outer(pole_f64, pole_f64)
    R[np.diag_indices(N_modes)] += beta
    print(f"    [R_coarse ensamblada en {time.time()-t0:.2f}s] N={N_modes}, M_coarse={M}", flush=True)
    return R


def find_deflation_subspace_shift_invert(R: np.ndarray, k_def: int, mu_shift: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Halla los k_def autovectores más bajos V de R (N x k_def) por Shift-Invert."""
    t0 = time.time()
    N = R.shape[0]
    p_sub = min(N, k_def + 16)
    A_sh = R.copy()
    A_sh[np.diag_indices(N)] += mu_shift
    cho = scipy.linalg.cho_factor(A_sh, lower=True, overwrite_a=True, check_finite=False)
    del A_sh

    rng = np.random.default_rng(20261204)
    Q, _ = np.linalg.qr(rng.standard_normal((N, p_sub)))
    for _ in range(14):
        Z = scipy.linalg.cho_solve(cho, Q, check_finite=False)
        Q, _ = np.linalg.qr(Z)

    RQ = R @ Q
    H = 0.5 * (Q.T @ RQ + (Q.T @ RQ).T)
    evals, evecs = np.linalg.eigh(H)
    V = Q @ evecs[:, :k_def]
    V, _ = np.linalg.qr(V)
    print(
        f"    [Deflación k={k_def} lista en {time.time()-t0:.2f}s] "
        f"lam_1~{evals[0]:.3e}, lam_k={evals[k_def-1]:.4f}, lam_(k+1)={evals[min(p_sub-1, k_def)]:.4f}",
        flush=True,
    )
    return V, evals


# ============================================================================
# 4. Certificador Completo de un Sector (EVEN o ODD) bajo Path 6 (Proposición 4)
# ============================================================================
def certify_Mk_min_eig_arb_jacobi_gershgorin(
    M_k: list[list[arb]],
    prec_dps: int,
) -> tuple[arb, arb, list[float]]:
    """
    Certifica rigurosamente el menor autovalor de la matriz simétrica k x k M_k en arb
    sin divisiones por pivotes pequeños (eliminando la explosión de radios de Cholesky):
      1. Diagonaliza el punto medio de M_k mediante Jacobi cíclico en arb a prec_dps+40.
      2. Forma G = Q^T M_k Q y E_Q = Q^T Q - I en aritmética de bolas arb.
      3. Por Gershgorin + congruencia de Ostrowski:
           lambda_min(M_k) >= min_i(G_ii - sum_{j!=i} |G_ij|) / (1 + ||E_Q||_F).
    """
    k = len(M_k)
    ctx.dps = prec_dps + 40

    # Extraer punto medio exacto (radio 0) para Jacobi
    A = [[arb(M_k[i][j].mid()) for j in range(k)] for i in range(k)]
    Q = [[arb(1) if i == j else arb(0) for j in range(k)] for i in range(k)]

    tol_off = arb(10) ** (-(prec_dps - 10))
    for _sweep in range(40):
        max_off = arb(0)
        for p in range(k - 1):
            for q in range(p + 1, k):
                apq = A[p][q]
                aabs = abs(apq)
                if float(aabs.upper()) > float(max_off.upper()):
                    max_off = aabs
                if float(aabs.upper()) <= float(tol_off.lower()) * 1e-8:
                    continue
                # tau = (A_qq - A_pp) / (2 * A_pq); t = -sgn(tau) / (|tau| + sqrt(1 + tau^2))
                tau = (A[q][q] - A[p][p]) / (2 * apq)
                rad = (arb(1) + tau * tau).sqrt()
                if float(tau.mid()) >= 0.0:
                    t_rot = -arb(1) / (tau + rad)
                else:
                    t_rot = arb(1) / (-tau + rad)
                c_rot = arb(1) / (arb(1) + t_rot * t_rot).sqrt()
                s_rot = t_rot * c_rot
                # Proyectar a punto medio (radio 0) para mantener Q liviano en Jacobi
                c_rot = arb(c_rot.mid())
                s_rot = arb(s_rot.mid())
                t_rot = arb(t_rot.mid())

                app_new = arb((A[p][p] + t_rot * apq).mid())
                aqq_new = arb((A[q][q] - t_rot * apq).mid())
                A[p][p] = app_new
                A[q][q] = aqq_new
                A[p][q] = arb(0)
                A[q][p] = arb(0)

                for r in range(k):
                    if r != p and r != q:
                        arp = A[r][p]
                        arq = A[r][q]
                        np_v = arb((c_rot * arp + s_rot * arq).mid())
                        nq_v = arb((-s_rot * arp + c_rot * arq).mid())
                        A[r][p] = np_v
                        A[p][r] = np_v
                        A[r][q] = nq_v
                        A[q][r] = nq_v

                for r in range(k):
                    qrp = Q[r][p]
                    qrq = Q[r][q]
                    Q[r][p] = arb((c_rot * qrp + s_rot * qrq).mid())
                    Q[r][q] = arb((-s_rot * qrp + c_rot * qrq).mid())

        if float(max_off.upper()) <= float(tol_off.lower()):
            break

    # Paso riguroso en aritmética de bolas: MQ = M_k @ Q, G = Q^T @ MQ, E_Q = Q^T @ Q - I
    MQ = [[arb(0) for _ in range(k)] for _ in range(k)]
    for i in range(k):
        for j in range(k):
            s = arb(0)
            for m in range(k):
                s += M_k[i][m] * Q[m][j]
            MQ[i][j] = s

    G = [[arb(0) for _ in range(k)] for _ in range(k)]
    for i in range(k):
        for j in range(k):
            s = arb(0)
            for m in range(k):
                s += Q[m][i] * MQ[m][j]
            G[i][j] = s

    eq_sq = arb(0)
    for i in range(k):
        for j in range(k):
            s = arb(0)
            for m in range(k):
                s += Q[m][i] * Q[m][j]
            diff = s - (arb(1) if i == j else arb(0))
            eq_sq += diff * diff
    eq_sq_ub = arb(eq_sq.upper())
    eta_Q = eq_sq_ub.sqrt() if float(eq_sq_ub.lower()) > 0.0 else arb(0)
    assert float(eta_Q.upper()) < 1e-6, f"Jacobi Q no ortogonal: ||Q^T Q - I||_F <= {float(eta_Q.upper()):.3e}"

    # Cotas de Gershgorin por fila en G = Q^T M_k Q
    g_lowers = []
    g_uppers = []
    diag_mids = []
    for i in range(k):
        off_sum = arb(0)
        for j in range(k):
            if j != i:
                off_sum += abs(G[i][j])
        g_lowers.append(G[i][i] - off_sum)
        g_uppers.append(G[i][i] + off_sum)
        diag_mids.append(float(G[i][i].mid()))

    # Mínimo certificado (elegir la fila con menor borde inferior)
    idx_min = min(range(k), key=lambda i: float(g_lowers[i].lower()))
    g_min_lb = g_lowers[idx_min]
    g_min_ub = min(g_uppers, key=lambda v: float(v.upper()))

    # Congruencia de Ostrowski: si g_min_lb > 0, lambda_min(M_k) >= g_min_lb / (1 + eta_Q)
    lam_lb = g_min_lb / (arb(1) + eta_Q)
    lam_ub = g_min_ub / (arb(1) - eta_Q)
    diag_mids.sort()
    return lam_lb, lam_ub, diag_mids


def certify_sector_path6(
    lib: ctypes.CDLL,
    parity: int,
    params: dict,
    N_modes: int,
    k_def: int,
    L_limbs: int,
    prec_bits: int,
    fine_bundle: dict,
    coarse_bundle: dict,
    eps_quad_fine: float,
    eps_quad_coarse: float,
) -> dict:
    t_sec = time.time()
    sec_name = "EVEN" if parity == 0 else "ODD"
    tag = params["a_str"].replace(".", "")
    cache_p = V47_DIR / f"fmet_path6_cache_a{tag}_{sec_name.lower()}.json"
    if cache_p.exists():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if (
            cached.get("certified")
            and cached.get("N_modes") == N_modes
            and cached.get("L_limbs") == L_limbs
            and cached.get("k_def") == k_def
        ):
            print(
                f"\n--- PATH 6 SECTOR: {sec_name} [CACHE HIT] "
                f"c0_{sec_name} >= {cached['c0_certified_lower_bound']:.10e} ---",
                flush=True,
            )
            return cached

    a_val = params["a"]
    a_str_b = params["a_str"].encode("ascii")
    beta = params["beta"]
    prec_dps = int(math.ceil(prec_bits * math.log10(2.0))) + 12
    print(
        f"\n--- PATH 6 SECTOR: {sec_name} (a = {params['a_str']}, N = {N_modes}, "
        f"k = {k_def}, L = {L_limbs} limbs [{48*(L_limbs-1)} bits]) ---",
        flush=True,
    )

    # 1. Cota de modos truncados k >= N_modes
    B_tail, C_tail = bound_truncated_modes(a_val, params["Tc"], N_modes, parity, params)
    print(f"    [Modos >= N] ||B_tail|| <= {B_tail:.3e} | ||C_tail|| <= {C_tail:.3e}", flush=True)

    # 2. Vector de polo exacto, beta y factores sqrt(2*a*(2n+1)) en arb y punto fijo
    pole_arbs = compute_pole_vector_arb(params["a_str"], N_modes, parity, prec_dps)
    pole_f64 = np.array([float(v.mid()) for v in pole_arbs], dtype=np.float64)
    pole_fp = np.ascontiguousarray(arbs_to_fp_array(pole_arbs, L_limbs, prec_dps), dtype=np.int64)

    ctx.dps = prec_dps + 20
    a_a = arb(params["a_str"])
    beta_fp = np.ascontiguousarray(arbs_to_fp_array([arb(params["beta_str"])], L_limbs, prec_dps)[0], dtype=np.int64)
    fac_arbs = [(2 * a_a * (2 * (2 * k + parity) + 1)).sqrt() for k in range(N_modes)]
    fac_fp = np.ascontiguousarray(arbs_to_fp_array(fac_arbs, L_limbs, prec_dps), dtype=np.int64)

    # 3. Ensamblar R_coarse (float64) y hallar V (N x k_def)
    R_coarse = assemble_R_coarse_f64(
        lib, coarse_bundle["t_f64"], coarse_bundle["w_f64"],
        a_val, N_modes, parity, pole_f64, beta,
    )
    V_f64, evals_sub = find_deflation_subspace_shift_invert(R_coarse, k_def, mu_shift=0.05)

    # 4. Certificar B = R_GL + V V^T >= s * I vía dpotrf + Rump/Higham (2006)
    lam_next = float(evals_sub[min(len(evals_sub) - 1, k_def)])
    s_target = min(0.85, 0.80 * lam_next)
    if s_target < 0.10:
        s_target = max(0.05, 0.5 * lam_next)
    B_coarse = R_coarse + V_f64 @ V_f64.T
    del R_coarse
    gc.collect()

    tr_B = float(np.trace(B_coarse))
    u_mach = 2.0 ** (-53)
    gamma_N1 = ((N_modes + 1) * u_mach) / (1.0 - (N_modes + 1) * u_mach)
    rump_cho_err = gamma_N1 * tr_B
    round_B_err = (k_def + 8) * u_mach * (tr_B + k_def)
    dist_B_exact = eps_quad_fine + eps_quad_coarse + round_B_err

    A_cert = B_coarse.copy()
    A_cert[np.diag_indices(N_modes)] -= s_target
    t_c0 = time.time()
    scipy.linalg.cholesky(A_cert, lower=True, overwrite_a=True, check_finite=False)
    del A_cert
    s_cert = s_target - rump_cho_err - dist_B_exact
    assert s_cert > 0.02, f"Fallo certificando B >= s: s_cert={s_cert}"
    print(
        f"    [B >= s CERTIFICADO ({time.time()-t_c0:.2f}s)] s_cert = {s_cert:.8f} "
        f"(rump={rump_cho_err:.2e}, dist_coarse={dist_B_exact:.2e})",
        flush=True,
    )

    cho_B = scipy.linalg.cho_factor(B_coarse, lower=True, overwrite_a=True, check_finite=False)
    del B_coarse
    gc.collect()

    # 5. Conversión exacta de V (float64) a punto fijo exacto de L_limbs
    #    (Notar que cada entrada float64 es un racional diádico exacto en <= 2 limbs base 2^48!)
    VtV_err = float(np.linalg.norm(V_f64.T @ V_f64 - np.eye(k_def), ord="fro"))
    norm_V_ub = math.sqrt(1.0 + VtV_err + 1e-12)
    V_fp_exact = np.ascontiguousarray(f64_matrix_to_fp(V_f64, L_y=L_limbs), dtype=np.int64)

    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_i_p = ctypes.POINTER(ctypes.c_int)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    sign_p = 2 if parity == 0 else -2

    def apply_B_full_fp(X_fp: np.ndarray, L_y: int, L_eff: int = L_limbs) -> tuple[np.ndarray, float]:
        X_c = np.ascontiguousarray(X_fp, dtype=np.int64)
        Z_fp = np.zeros((N_modes, k_def, L_eff), dtype=np.int64)
        max_bchk = ctypes.c_double(0.0)
        if L_eff == L_limbs:
            w_sub = fine_bundle["w_fp"]
            fac_sub = fac_fp
            beta_sub = beta_fp
            pole_sub = pole_fp
            V_sub = V_fp_exact
            prec_eff = prec_bits + 64
        else:
            w_sub = np.ascontiguousarray(fine_bundle["w_fp"][:, :L_eff], dtype=np.int64)
            fac_sub = np.ascontiguousarray(fac_fp[:, :L_eff], dtype=np.int64)
            beta_sub = np.ascontiguousarray(beta_fp[:L_eff], dtype=np.int64)
            pole_sub = np.ascontiguousarray(pole_fp[:, :L_eff], dtype=np.int64)
            V_sub = np.ascontiguousarray(V_fp_exact[:, :, :L_eff], dtype=np.int64)
            prec_eff = min(prec_bits + 64, 48 * (L_eff + 2) + 48)
        rc = lib.matvec_R_integral_fp(
            fine_bundle["M"],
            fine_bundle["centers"].ctypes.data_as(c_d_p),
            fine_bundle["halfs"].ctypes.data_as(c_d_p),
            fine_bundle["panel_ids"].ctypes.data_as(c_i_p),
            fine_bundle["node_in_panel"].ctypes.data_as(c_i_p),
            fine_bundle["Q_gl"],
            w_sub.ctypes.data_as(c_i64_p),
            fac_sub.ctypes.data_as(c_i64_p),
            a_str_b, N_modes, parity, k_def,
            L_eff, L_y, prec_eff,
            X_c.ctypes.data_as(c_i64_p),
            Z_fp.ctypes.data_as(c_i64_p),
            ctypes.byref(max_bchk),
        )
        assert rc == 0, f"matvec_R_integral_fp fallo con codigo {rc}"
        lib.add_lowrank_and_beta_fp(
            N_modes, k_def, L_eff, L_y, sign_p,
            beta_sub.ctypes.data_as(c_i64_p),
            pole_sub.ctypes.data_as(c_i64_p),
            V_sub.ctypes.data_as(c_i64_p),
            X_c.ctypes.data_as(c_i64_p),
            Z_fp.ctypes.data_as(c_i64_p),
        )
        return Z_fp, float(max_bchk.value)

    # 6. Refinamiento iterativo incremental Y = sum Delta_Y^(r) con limbs progresivos L_eff
    #    + checkpoint atómico en Drive cada 2 iteraciones (reanudación tras reconexión Colab)
    iter_ckpt_p = V47_DIR / f"fmet_path6_iter_ckpt_a{tag}_{sec_name.lower()}.npz"
    Y_fp = np.zeros((N_modes, k_def, L_limbs), dtype=np.int64)
    BY_fp = np.zeros((N_modes, k_def, L_limbs), dtype=np.int64)
    start_iter = 0
    if iter_ckpt_p.exists():
        try:
            ck = np.load(iter_ckpt_p)
            if (
                ck["Y_fp"].shape == Y_fp.shape
                and ck["V_fp"].shape == V_fp_exact.shape
                and np.array_equal(ck["V_fp"], V_fp_exact)
            ):
                Y_fp = ck["Y_fp"].copy()
                BY_fp = ck["BY_fp"].copy()
                start_iter = int(ck["next_iter"])
                print(
                    f"    [CHECKPOINT REANUDADO] Continuando {sec_name} desde iter {start_iter} ({iter_ckpt_p.name})",
                    flush=True,
                )
        except Exception as exc:
            print(f"    [AVISO] Checkpoint de iteración ignorado: {exc}", flush=True)

    target_res_exp = int(math.floor(48 * (L_limbs - 2) * math.log10(2.0))) - 6
    max_iters = max(20, int(math.ceil(target_res_exp / 4.0)) + 8)

    t_ref0 = time.time()
    n_iters_done = start_iter
    for it in range(start_iter, max_iters):
        t_it0 = time.time()
        E_fp = V_fp_exact - BY_fp
        normalize_fp_inplace(E_fp)
        nz_limbs = [l for l in range(L_limbs) if np.any(E_fp[:, :, l] != 0)]
        if not nz_limbs:
            print(f"    [Refinamiento iter {it:2d}] Residuo exacto = 0 en {L_limbs} limbs!", flush=True)
            break
        shift_l = nz_limbs[0]
        inv_b = 2.0 ** (-48)

        def _extract_E_scaled(sl: int) -> np.ndarray:
            arr_s = E_fp[:, :, sl].astype(np.float64)
            if sl + 1 < L_limbs:
                arr_s += E_fp[:, :, sl + 1].astype(np.float64) * inv_b
            if sl + 2 < L_limbs:
                arr_s += E_fp[:, :, sl + 2].astype(np.float64) * (inv_b * inv_b)
            return arr_s

        E_sc = _extract_E_scaled(shift_l)
        if shift_l > 0 and float(np.max(np.abs(E_sc))) > 1e7:
            shift_l -= 1
            E_sc = _extract_E_scaled(shift_l)
        e_norm_est = float(np.linalg.norm(E_sc, ord="fro")) * (2.0 ** (-48 * shift_l))
        L_eff = min(L_limbs, max(3, L_limbs - shift_l + 1))

        if e_norm_est < 10.0 ** (-target_res_exp):
            print(
                f"    [Refinamiento iter {it:2d}] ||E||_F ~ {e_norm_est:.3e} "
                f"(shift_l={shift_l}, L_eff={L_eff}) -> META ALCANZADA",
                flush=True,
            )
            break

        dY_sc = scipy.linalg.cho_solve(cho_B, E_sc, check_finite=False)
        if float(np.max(np.abs(dY_sc))) == 0.0:
            break
        dY_2 = f64_matrix_to_fp(dY_sc, L_y=2)

        for l_off in range(2):
            if shift_l + l_off < L_limbs:
                Y_fp[:, :, shift_l + l_off] += dY_2[:, :, l_off]
        normalize_fp_inplace(Y_fp)

        BdY_fp, _ = apply_B_full_fp(dY_2, L_y=2, L_eff=L_eff)
        for l in range(L_eff):
            dst_l = l + shift_l
            if dst_l < L_limbs:
                BY_fp[:, :, dst_l] += BdY_fp[:, :, l]
        normalize_fp_inplace(BY_fp)
        n_iters_done = it + 1
        print(
            f"    [Refinamiento iter {it:2d}] ||E||_F ~ {e_norm_est:.3e} "
            f"(shift_l={shift_l}, L_eff={L_eff}, dt={time.time()-t_it0:.1f}s)",
            flush=True,
        )
        if n_iters_done % 2 == 0:
            tmp_ck = iter_ckpt_p.with_suffix(".tmp")
            with tmp_ck.open("wb") as f_ck:
                np.savez(f_ck, Y_fp=Y_fp, BY_fp=BY_fp, V_fp=V_fp_exact, next_iter=np.int64(n_iters_done))
            os.replace(tmp_ck, iter_ckpt_p)

    t_ref_sec = time.time() - t_ref0
    print(f"    [Refinamiento incremental ({n_iters_done} iters) listo en {t_ref_sec:.2f}s]", flush=True)

    # 7. PASE FINAL DE CERTIFICACIÓN: evaluar BY_cert = B_GL(Y_fp) sobre el Y_fp completo (L_y = L_limbs)
    t_cert0 = time.time()
    BY_cert_fp, max_bchk = apply_B_full_fp(Y_fp, L_y=L_limbs, L_eff=L_limbs)
    t_cert_pass = time.time() - t_cert0

    # Cota analítica rigurosa de error de punto fijo en el pase final certificado
    norm_Y_ub = math.sqrt(k_def) * norm_V_ub / s_cert
    fp_trunc_unit = (L_limbs + 2) * (2.0 ** (-48 * (L_limbs - 2)))
    err_fp_pass = (
        fine_bundle["M"] * N_modes * (4.0 * a_val * N_modes)
        * (fp_trunc_unit + max_bchk + fine_bundle["max_w_rad"])
        * max(1.0, norm_Y_ub)
    )

    E_cert_fp = V_fp_exact - BY_cert_fp
    normalize_fp_inplace(E_cert_fp)
    # Norma de Frobenius exacta del residuo E_cert_fp usando sus primeros 3 limbs no nulos
    nz_e = [l for l in range(L_limbs) if np.any(E_cert_fp[:, :, l] != 0)]
    if not nz_e:
        norm_E_raw = 0.0
    else:
        sl = nz_e[0]
        inv_b = 2.0 ** (-48)
        E_top = E_cert_fp[:, :, sl].astype(np.float64)
        if sl + 1 < L_limbs:
            E_top += E_cert_fp[:, :, sl + 1].astype(np.float64) * inv_b
        if sl + 2 < L_limbs:
            E_top += E_cert_fp[:, :, sl + 2].astype(np.float64) * (inv_b * inv_b)
        norm_E_raw = float(np.linalg.norm(E_top, ord="fro")) * (2.0 ** (-48 * sl)) * (1.0 + 1e-10)
    norm_E_cert = norm_E_raw + err_fp_pass
    print(
        f"    [Pase final certificado ({t_cert_pass:.2f}s)] ||E_raw||_F <= {norm_E_raw:.3e} | "
        f"err_fp <= {err_fp_pass:.3e} | max_bessel_chk = {max_bchk:.3e}",
        flush=True,
    )

    # 8. Formar M_k = I_k - V^T Y en C/OpenMP -> FLINT arb (con error de truncamiento <= N*fp_trunc_unit)
    VtY_fp = np.zeros((k_def, k_def, L_limbs), dtype=np.int64)
    lib.compute_VtY_fp(
        N_modes, k_def, L_limbs,
        V_fp_exact.ctypes.data_as(c_i64_p),
        Y_fp.ctypes.data_as(c_i64_p),
        VtY_fp.ctypes.data_as(c_i64_p),
    )

    ctx.dps = prec_dps + 20
    inv_b_arb = arb(1) / arb(1 << 48)
    vty_err_entry = N_modes * fp_trunc_unit * max(1.0, norm_Y_ub)
    M_k = [[arb(0) for _ in range(k_def)] for _ in range(k_def)]
    for r in range(k_def):
        for c in range(r, k_def):
            # Simetrizar 0.5 * (VtY[r, c] + VtY[c, r])
            acc_rc = arb(0)
            acc_cr = arb(0)
            for l in range(L_limbs - 1, -1, -1):
                acc_rc = acc_rc * inv_b_arb + int(VtY_fp[r, c, l])
                acc_cr = acc_cr * inv_b_arb + int(VtY_fp[c, r, l])
            dot_sym = (acc_rc + acc_cr) / 2
            val = (arb(1) - dot_sym) if r == c else (-dot_sym)
            val = val.union(val + arb(0, vty_err_entry))
            M_k[r][c] = val
            M_k[c][r] = val

    # 9. Certificación espectral exacta de M_k por Jacobi + Congruencia-Gershgorin en arb
    #    (cero divisiones por pivotes pequeños -> sin explosión de radios de bola)
    lo_mu, hi_mu, diag_mids = certify_Mk_min_eig_arb_jacobi_gershgorin(M_k, prec_dps)
    print(
        f"    [Espectro M_k (top 5 min)] {[f'{v:.3e}' for v in diag_mids[:5]]}",
        flush=True,
    )
    assert float(lo_mu.lower()) > 0.0, (
        f"M_k no resultó definida positiva en arb! lo_mu={lo_mu.str(20)}, top5={diag_mids[:5]}"
    )

    # Proposición 4 exacta:
    #   ||V^T B^{-1} E||_2 <= ||V||_2 * ||E||_F / s_cert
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
        "N_modes": N_modes,
        "k_def": k_def,
        "L_limbs": L_limbs,
        "s_cert": s_cert,
        "norm_E_raw": norm_E_raw,
        "err_fp_pass": err_fp_pass,
        "norm_E_cert": norm_E_cert,
        "max_bessel_chk": max_bchk,
        "eps_quad_fine": eps_quad_fine,
        "B_tail_ub": B_tail,
        "C_tail_ub": C_tail,
        "lam_min_schur_lb": float(lo_mu.lower()),
        "lam_min_schur_ub": float(hi_mu.upper()),
        "M_k_smallest5_mids": diag_mids[:5],
        "c0_certified_lower_bound": c0_lo,
        "c0_arb_str": c0_cert.str(16),
        "refine_iters": n_iters_done,
        "refine_sec": round(t_ref_sec, 2),
        "cert_final_pass_sec": round(t_cert_pass, 2),
        "elapsed_sec": round(time.time() - t_sec, 2),
    }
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
# 5. Orquestador Principal (Calibración a = 1.40 o Récord a = 1.86 / 1.90)
# ============================================================================
def prepare_quad_bundle(
    lib: ctypes.CDLL,
    centers: np.ndarray,
    halfs: np.ndarray,
    Q_gl: int,
    params: dict,
    L_limbs: int,
    prec_bits: int,
) -> dict:
    t0 = time.time()
    n_pan = len(centers)
    M = n_pan * Q_gl
    panel_ids = np.ascontiguousarray(np.repeat(np.arange(n_pan, dtype=np.int32), Q_gl), dtype=np.int32)
    node_in_panel = np.ascontiguousarray(np.tile(np.arange(Q_gl, dtype=np.int32), n_pan), dtype=np.int32)

    primes = params["primes"]
    p_n = np.ascontiguousarray([q for q, _ in primes], dtype=np.int32)
    p_p = np.ascontiguousarray([p for _, p in primes], dtype=np.int32)

    w_fp = np.zeros((M, L_limbs), dtype=np.int64)
    w_f64 = np.zeros(M, dtype=np.float64)
    t_f64 = np.zeros(M, dtype=np.float64)
    max_w_rad = ctypes.c_double(0.0)
    diag = np.zeros(8, dtype=np.float64)

    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_i_p = ctypes.POINTER(ctypes.c_int)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    centers_c = np.ascontiguousarray(centers, dtype=np.float64)
    halfs_c = np.ascontiguousarray(halfs, dtype=np.float64)

    rc = lib.build_quadrature_weights_arb(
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
        L_limbs,
        prec_bits + 48,
        w_fp.ctypes.data_as(c_i64_p),
        w_f64.ctypes.data_as(c_d_p),
        t_f64.ctypes.data_as(c_d_p),
        ctypes.byref(max_w_rad),
        diag.ctypes.data_as(c_d_p),
    )
    assert rc == 0, (
        f"build_quadrature_weights_arb fallo con codigo {rc} | "
        f"diag(idx, t, w_a, Wt, pb, kappa, wsig, sum_gw) = {diag.tolist()}"
    )
    print(
        f"  [Cuadratura arb lista en {time.time()-t0:.2f}s] M={M:,d} nodos (Q={Q_gl}, "
        f"paneles={n_pan}), sum_gw={diag[7]:.12f}, max_w_rad={max_w_rad.value:.3e}",
        flush=True,
    )
    return {
        "M": M,
        "Q_gl": Q_gl,
        "centers": centers_c,
        "halfs": halfs_c,
        "panel_ids": panel_ids,
        "node_in_panel": node_in_panel,
        "w_fp": w_fp,
        "w_f64": w_f64,
        "t_f64": t_f64,
        "max_w_rad": float(max_w_rad.value),
    }


def run_864bit_projection_benchmark(lib: ctypes.CDLL) -> dict:
    """
    Mide en vivo el tiempo real del bucle interno de punto fijo base 2^48
    en L = 19 limbs (864 bits) para proyectar con precisión a = 1.86 y a = 1.90.
    """
    print("\n" + "=" * 80, flush=True)
    print("[BENCHMARK 864 BITS] PROYECCIÓN REAL DE TIEMPO PARA a = 1.86 (p=41) Y a = 1.90 (p=41,43)", flush=True)
    print("=" * 80, flush=True)

    # En a = 1.86: N_modes ~ 27,493, k_act promedio sobre [0, Tc] es ~0.52 * N_modes ~ 14,300
    k_avg_186 = 14_300
    K_cols = 44
    L_186 = 19
    n_sample = 64

    dt_inc = lib.bench_matvec_fp_rate(n_sample, k_avg_186, K_cols, L_186, 2)
    dt_full = lib.bench_matvec_fp_rate(n_sample, k_avg_186, K_cols, L_186, L_186)

    nodes_per_s_inc = n_sample / dt_inc
    nodes_per_s_full = n_sample / dt_full

    # Con K_{gamma,4} en a=1.86: Tc ~ 19,840, h_main = 16 -> ~640 paneles x Q=160 -> M ~ 102,000 nodos
    # (o h_main = 8 -> ~1250 paneles x Q=112 -> M ~ 140,000 nodos)
    M_186_est = 150_000
    n_inc_iters = 34
    t_inc_min_186 = (n_inc_iters * (M_186_est / nodes_per_s_inc)) / 60.0
    t_full_min_186 = (M_186_est / nodes_per_s_full) / 60.0
    t_tot_186_min = t_inc_min_186 + t_full_min_186 + 6.0  # + dpotrf + pesos arb

    # Escalado a a = 1.90 (N ~ 35,838, M ~ 200,000, L = 21, K = 48)
    scale_190 = (35838 / 27493) * (200000 / 150000) * (48 / 44) * (21 / 19)
    t_tot_190_min = (t_inc_min_186 * scale_190) + (t_full_min_186 * scale_190 * (21 / 19)) + 12.0

    print(f"  Tasa incremental (L=19, L_y=2, K=44) : {nodes_per_s_inc:7.1f} nodos/s ({dt_inc:.2f}s / {n_sample} nodos)", flush=True)
    print(f"  Tasa pase final  (L=19, L_y=19, K=44): {nodes_per_s_full:7.1f} nodos/s ({dt_full:.2f}s / {n_sample} nodos)", flush=True)
    print(f"  >>> Proyección a = 1.86 (p = 41)     : ~{t_tot_186_min:5.1f} min/sector (inc={t_inc_min_186:.1f}m, cert={t_full_min_186:.1f}m)", flush=True)
    print(f"  >>> Proyección a = 1.90 (p = 41, 43) : ~{t_tot_190_min:5.1f} min/sector", flush=True)
    return {
        "nodes_per_s_inc_L19": round(nodes_per_s_inc, 2),
        "nodes_per_s_full_L19": round(nodes_per_s_full, 2),
        "est_a186_min_per_sector": round(t_tot_186_min, 1),
        "est_a190_min_per_sector": round(t_tot_190_min, 1),
    }


PROFILES = {
    1.00: {
        "a_str": "1.00",
        "eps_str": "0.50",
        "target_tau_exp": 48.0,
        "target_quad_exp": 48.0,
        "h_main_fine": 2.0,
        "h_main_coarse": 4.0,
        "k_def": 14,
        "L_limbs": 6,      # 5*48 = 240 bits frac (~72 dps)
        "prec_bits": 288,
        "N_ratio": 0.78,
    },
    1.40: {
        "a_str": "1.40",
        "eps_str": "0.50",
        "target_tau_exp": 98.0,
        "target_quad_exp": 95.0,
        "h_main_fine": 4.0,
        "h_main_coarse": 4.0,
        "k_def": 24,
        "L_limbs": 10,     # 9*48 = 432 bits frac (~130 dps)
        "prec_bits": 480,
        "N_ratio": 0.76,
    },
    1.82: {
        "a_str": "1.82",
        "eps_str": "0.2375",
        "target_tau_exp": 212.0,
        "target_quad_exp": 212.0,
        "h_main_fine": 8.0,
        "h_main_coarse": 12.0,
        "k_def": 40,
        "L_limbs": 18,     # 17*48 = 816 bits frac (~245 dps)
        "prec_bits": 864,
        "N_ratio": 0.745,
    },
    1.86: {
        "a_str": "1.86",
        "eps_str": "0.22",
        "target_tau_exp": 230.0,
        "target_quad_exp": 230.0,
        "h_main_fine": 8.0,
        "h_main_coarse": 12.0,
        "k_def": 44,
        "L_limbs": 19,     # 18*48 = 864 bits frac (~260 dps)
        "prec_bits": 912,
        "N_ratio": 0.745,
    },
    1.90: {
        "a_str": "1.90",
        "eps_str": "0.20",
        "target_tau_exp": 250.0,
        "target_quad_exp": 250.0,
        "h_main_fine": 8.0,
        "h_main_coarse": 12.0,
        "k_def": 48,
        "L_limbs": 21,     # 20*48 = 960 bits frac (~289 dps)
        "prec_bits": 1008,
        "N_ratio": 0.745,
    },
}


def main() -> None:
    t0 = time.time()
    prof = PROFILES[TARGET_A]
    print("=" * 80, flush=True)
    print(f"FMET v.47 — MOTOR NATIVO PATH 6 (KAISER-BESSEL K_{{gamma,4}} + DEFLACIÓN) | a = {prof['a_str']}", flush=True)
    print("=" * 80, flush=True)

    print("[1/5] Compilando biblioteca nativa libfmet_path6.so (gcc -O3 -march=native -fopenmp -lflint)...", flush=True)
    lib = compile_and_load_native_lib()
    print(f"  [OK] biblioteca nativa cargada ({lib._name})", flush=True)

    # Auto-test rápido (~15 s) en a = 1.00 (ODD) antes de lanzar a = 1.40 para confirmar
    # que la partición diádica exacta elimina toda deriva ~1e-16 de borde de panel.
    if TARGET_A == 1.40:
        print("\n[PRE-CHECK 15s] Validando partición diádica exacta en a = 1.00 (ODD)...", flush=True)
        p100 = PROFILES[1.00]
        par100 = certify_kaiser4_params_arb(p100["a_str"], p100["eps_str"], p100["target_tau_exp"])
        n100 = int(math.ceil(p100["N_ratio"] * par100["a"] * par100["Tc"]))
        qc100, cc100, hc100, eqc100 = auto_tune_quadrature(par100["Tc"], p100["h_main_coarse"], par100, 1e-7, 16)
        qf100, cf100, hf100, eqf100 = auto_tune_quadrature(par100["Tc"], p100["h_main_fine"], par100, 10.0 ** (-p100["target_quad_exp"]), 32)
        cb100 = prepare_quad_bundle(lib, cc100, hc100, qc100, par100, L_limbs=4, prec_bits=192)
        fb100 = prepare_quad_bundle(lib, cf100, hf100, qf100, par100, L_limbs=p100["L_limbs"], prec_bits=p100["prec_bits"])
        r100 = certify_sector_path6(
            lib, 1, par100, n100, p100["k_def"], p100["L_limbs"], p100["prec_bits"],
            fb100, cb100, eqf100, eqc100,
        )
        print(f"  [PRE-CHECK a=1.00 OK] c0_ODD(1.00) >= {r100['c0_certified_lower_bound']:.6e}", flush=True)

    print("\n[2/5] Certificando norma Schur ||Pi_b|| y parámetros Kaiser-Bessel K_{gamma,4} en arb...", flush=True)
    params = certify_kaiser4_params_arb(prof["a_str"], prof["eps_str"], prof["target_tau_exp"])
    N_modes = int(math.ceil(prof["N_ratio"] * params["a"] * params["Tc"]))
    print(
        f"  b={params['b']:.5f} (max_q={params['primes'][-1][0]}) | Lambda_b={params['Lambda_b']:.6f} | "
        f"gamma={params['gamma']:.1f} | X_eps={params['X_eps']} | T0={params['T0']} | Tc={params['Tc']} | "
        f"beta={params['beta']:.6f} | log10(tau0)={params['log10_tau0_ub']} | N_modes={N_modes:,d}",
        flush=True,
    )

    print("\n[3/5] Auto-ajustando cuadraturas (elipses de Bernstein) y calculando pesos en C/OpenMP+arb...", flush=True)
    Q_coarse, c_coarse, h_coarse, eps_q_coarse = auto_tune_quadrature(
        params["Tc"], prof["h_main_coarse"], params, target_err=1e-7, Q_start=16
    )
    Q_fine, c_fine, h_fine, eps_q_fine = auto_tune_quadrature(
        params["Tc"], prof["h_main_fine"], params, target_err=10.0 ** (-prof["target_quad_exp"]), Q_start=48
    )
    print(f"  Cuadratura GRUESA : Q={Q_coarse}, paneles={len(c_coarse)}, M={Q_coarse*len(c_coarse):,d}, eps_quad <= {eps_q_coarse:.3e}", flush=True)
    print(f"  Cuadratura FINA   : Q={Q_fine}, paneles={len(c_fine)}, M={Q_fine*len(c_fine):,d}, eps_quad <= {eps_q_fine:.3e}", flush=True)

    coarse_bundle = prepare_quad_bundle(lib, c_coarse, h_coarse, Q_coarse, params, L_limbs=4, prec_bits=192)
    fine_bundle = prepare_quad_bundle(lib, c_fine, h_fine, Q_fine, params, L_limbs=prof["L_limbs"], prec_bits=prof["prec_bits"])

    print("\n[4/5] Certificando ambos sectores (ODD y EVEN) bajo Deflación Proposición 4...", flush=True)
    res_odd = certify_sector_path6(
        lib, 1, params, N_modes, prof["k_def"], prof["L_limbs"], prof["prec_bits"],
        fine_bundle, coarse_bundle, eps_q_fine, eps_q_coarse,
    )
    res_even = certify_sector_path6(
        lib, 0, params, N_modes, prof["k_def"], prof["L_limbs"], prof["prec_bits"],
        fine_bundle, coarse_bundle, eps_q_fine, eps_q_coarse,
    )

    bench_864 = None
    if RUN_864BIT_BENCHMARK_FOR_186:
        bench_864 = run_864bit_projection_benchmark(lib)

    print("\n" + "=" * 80, flush=True)
    print(f"[5/5] RESUMEN CERTIFICADO PATH 6 (KAISER-BESSEL K_{{gamma,4}}): a = {prof['a_str']}", flush=True)
    print("=" * 80, flush=True)
    print(f"  Tiempo total : {time.time() - t0:.1f} s | Ambas paridades certificadas: True", flush=True)
    print(f"  ODD          : c0 >= {res_odd['c0_certified_lower_bound']:.10e}", flush=True)
    print(f"  EVEN (min)   : c0 >= {res_even['c0_certified_lower_bound']:.10e}", flush=True)
    if TARGET_A == 1.40:
        print(f"  [CROSS-CHECK vs Path 5b hoy] Path 5b EVEN=9.9754e-78, ODD=1.5396e-73 | Durm. EVEN>=8.00e-78, ODD>=1.00e-73", flush=True)

    out_report = {
        "certificate": f"FMET_v47_Path6_KaiserBessel_Deflation_a{prof['a_str'].replace('.', '')}",
        "author": "Federico Maya (ORCID 0009-0002-3837-7543)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.time() - t0, 2),
        "params": {k: v for k, v in params.items() if k != "primes"},
        "n_primes_b": len(params["primes"]),
        "max_prime_b": params["primes"][-1][0],
        "quadrature": {
            "Q_coarse": Q_coarse, "M_coarse": coarse_bundle["M"], "eps_quad_coarse": eps_q_coarse,
            "Q_fine": Q_fine, "M_fine": fine_bundle["M"], "eps_quad_fine": eps_q_fine,
            "max_w_rad_fine": fine_bundle["max_w_rad"],
        },
        "sectors": {"odd": res_odd, "even": res_even},
        "benchmark_864bit_projection": bench_864,
    }
    tag = prof["a_str"].replace(".", "")
    out_p = V47_DIR / f"fmet_fo2_path6_kaiser_a{tag}_cert.json"
    out_p.write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8")
    print(f"  JSON SELLADO : {out_p}", flush=True)
    print(f"  SHA-256      : {sha256_file(out_p)}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()