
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
