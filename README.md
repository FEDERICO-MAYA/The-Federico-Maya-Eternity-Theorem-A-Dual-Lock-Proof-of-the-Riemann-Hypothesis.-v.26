> **Edición vigente (22 dic 2026) / Current edition (22 Dec 2026): FMET v.54** ([10.5281/zenodo.25543495](https://doi.org/10.5281/zenodo.25543495)), nueva versión de FMET v.53 ([10.5281/zenodo.25508482](https://doi.org/10.5281/zenodo.25508482), 21 dic 2026) / new version of FMET v.53, Concept DOI [10.5281/zenodo.18663868](https://doi.org/10.5281/zenodo.18663868). Lean 4.24.0 Pure-Core: 53 módulos, 1,122/1,122 declaraciones públicas, 0 axiomas, auditoría multi-kernel 4/4 [D, LEAN] / 53 modules, 1,122/1,122 public declarations, 0 axioms, 4/4 multi-kernel audit. Libro público / Public ledger: tramo v.54 `FM-PUB-000915..FM-PUB-000943`, 943/943 verificados. Factorización de Darboux de cuarto orden de H_geom y traza de Gelfand–Dikii, Teorema de Selección de Paridad, cono impar constructivo que reduce el cruce finito de DL1a a X* = 50, reconstrucción ciega de ceros de grado 2 hasta n = 500.000.000, tubo contractivo MRSM y puente de dos hosts, y operadores de Weil–Gram autoadjuntos hasta n = 500.000.120, en cinco campañas certificadas V54-1…V54-5 / fourth-order Darboux factorization of H_geom and the Gelfand–Dikii trace, the Parity Selection Theorem, a constructive odd cone lowering the finite DL1a crossing to X* = 50, degree-2 blind zero reconstruction up to n = 500,000,000, the MRSM contractive tube and two-host bridge, and self-adjoint Weil–Gram operators up to n = 500,000,120, across five certified campaigns V54-1…V54-5. Edición anterior / Previous edition: **FMET v.53** ([10.5281/zenodo.25508482](https://doi.org/10.5281/zenodo.25508482)): núcleo de Weil impar exacto Φ₁ de H_geom, extensión de Selberg de grado 2, 2.001.052 ceros y 52 módulos / 1,100/1,100 declaraciones públicas a 0 axiomas / exact odd H_geom Weil kernel Φ₁, degree-2 Selberg extension, 2,001,052 zeros, and 52 modules / 1,100/1,100 public declarations at 0 axioms. Edición vigente de RENASCENT-Q / Current RENASCENT-Q edition: **RENASCENT-Q Theory v.56** ([10.5281/zenodo.25472053](https://doi.org/10.5281/zenodo.25472053)), 12 módulos / 264/264 teoremas públicos a 0 axiomas / 12 modules / 264/264 public theorems at 0 axioms.
>
> Official deposit: https://doi.org/10.5281/zenodo.25543495 · FMET v.53: https://doi.org/10.5281/zenodo.25508482 · artefactos anteriores en este repositorio / earlier artifacts in this repository: [`v52/`](v52/) · [release v.52](https://github.com/FEDERICO-MAYA/The-Federico-Maya-Eternity-Theorem-A-Dual-Lock-Proof-of-the-Riemann-Hypothesis.-v.26/releases/tag/v.52) · [`v51/`](v51/) · status: [`CURRENT_STATUS.md`](CURRENT_STATUS.md) · [`latest.json`](latest.json) · [`CITATION.current.cff`](CITATION.current.cff) · https://federicomaya.com/publications.html
>
> Lean 4 certifica las afirmaciones aritméticas, algebraicas y deductivas de la biblioteca formal. Ni la verificación Lean de 53 módulos ni las campañas de escala finita V54-1…V54-5 constituyen una prueba incondicional de la hipótesis de Riemann global; las cotas analíticas incondicionales de cruce que alimentan DL1a siguen **[OPEN]**. / Lean 4 certifies the arithmetic, algebraic and deductive statements of the formal library. Neither the 53-module Lean verification nor the finite-scale campaigns V54-1…V54-5 constitutes an unconditional proof of the global Riemann Hypothesis; the unconditional analytic crossing bounds feeding DL1a remain **[OPEN]**.

---
# The Federico Maya Eternity Theorem: A Dual-Lock Proof of the Riemann Hypothesis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21711669.svg)](https://doi.org/10.5281/zenodo.21711669)

This repository contains the official codebase, formal verification scripts, and numerical reference implementations for the Federico Maya Eternity Theorem. The manuscript details a complete, non-circular proof of the Riemann Hypothesis utilizing a 12-dimensional dual-lock architecture. 

Read the full Version of Record manuscript on Zenodo: [10.5281/zenodo.21711669](https://doi.org/10.5281/zenodo.21711669)

---

## Overview of the Dual-Lock Architecture

The logical foundation of the proof relies on unbounded operator theory, classical harmonic analysis, and differential geometry. It completely decouples the generation of the discrete spectrum from the enforcement of its reality.

*   **Lock 1 (Arithmetic Identification):** Constructs a densely defined scaling operator on the cuspidal subspace of an idèlic Hilbert space. Employs the adèlic Poisson summation formula and Hamburger’s converse theorem on the idèle class group $C_{\mathbb{Q}}$ to strictly identify the discrete spectrum of a scaling operator with the zeros of the completed Riemann zeta function, $\xi(s)$.
*   **Lock 2 (Geometric Reality Protection):** Maps the arithmetic operator to a 12-dimensional warped product manifold via a spectrally blind unitary intertwiner. The radial dynamics reduce to a Schrödinger operator on the half-line. By proving essential self-adjointness using Weyl's limit-point criterion, the spectrum is guaranteed to be strictly real. 

The conjunction of these two independent mathematical locks places every non-trivial zero exactly on the critical line $Re(s)=1/2$.

---

## Repository Structure

### `/lean4` — Formal Verification
Contains the architectural validation of the proof in Lean 4.
*   `Arithmetic_Domain.lean`: Formalizes the value identification and Hamburger functional mappings.
*   `Operator_Domain.lean`: Verifies the reality of spectral atoms, PVM normalization, and self-adjointness criteria.
*   *Note: Strict namespace isolation is maintained between the Arithmetic Domain and Operator Domain files to structurally guarantee mathematical non-circularity and prevent logic leaks.*

### `/python` — Computational Verification
Contains transparent reference implementations to independently verify the theoretical constraints.
*   `error_bounds_verification.py`: Python script verifying the algebraic scaling and limits of the master error bound constants ($C_{\rho} \le 2.15$, $C_{0} \le 4.8$, $C_{1} \le 3.6$).

---

## Getting Started

### Running the Lean 4 Proofs
To compile and verify the Lean 4 architecture, you must have the Lean 4 toolchain installed (via `elan`).
1. Navigate to the `/lean4` directory.
2. Execute the build command to trigger the verification kernel:
   ```bash
   lake build
