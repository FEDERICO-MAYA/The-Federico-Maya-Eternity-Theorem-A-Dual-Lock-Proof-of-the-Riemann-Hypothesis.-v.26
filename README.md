> **Edición vigente (20 dic 2026) / Current edition (20 Dec 2026): FMET v.52 — The Infinite–Eternity Bridge** ([10.5281/zenodo.25467071](https://doi.org/10.5281/zenodo.25467071)), nueva versión de v.51 ([10.5281/zenodo.25397516](https://doi.org/10.5281/zenodo.25397516)) / new version of v.51, Concept DOI [10.5281/zenodo.18663868](https://doi.org/10.5281/zenodo.18663868). Lean 4.24.0 Pure-Core: 51 módulos, 1,079/1,079 declaraciones públicas, 0 axiomas, auditoría multi-kernel 4/4 [D, LEAN]. Libro público / Public ledger: tramo v.52 `FM-PUB-000835..FM-PUB-000882`, 882/882 verificados. Siete obstrucciones estructurales a la positividad lineal, algoritmos recursivos no lineales de positividad, esquema de contradicción Dual-Lock finito→infinito y corredor bilateral de viabilidad V52-21 / seven structural obstructions to linear positivity, recursive nonlinear positivity algorithms, the Dual-Lock finite-to-infinite contradiction schema and the V52-21 bilateral viability corridor. Ediciones vigentes de RENASCENT-Q / Current RENASCENT-Q editions: v.55 ([10.5281/zenodo.25030747](https://doi.org/10.5281/zenodo.25030747)) y / and v.55 Extension ([10.5281/zenodo.25111207](https://doi.org/10.5281/zenodo.25111207)).
>
> Official deposit: https://doi.org/10.5281/zenodo.25467071 · **artefactos vigentes en este repositorio / current artifacts in this repository:** [`v52/`](v52/) · [release v.52](https://github.com/FEDERICO-MAYA/The-Federico-Maya-Eternity-Theorem-A-Dual-Lock-Proof-of-the-Riemann-Hypothesis.-v.26/releases/tag/v.52) · edición anterior / previous edition: [`v51/`](v51/) · status: [`CURRENT_STATUS.md`](CURRENT_STATUS.md) · [`latest.json`](latest.json) · [`CITATION.current.cff`](CITATION.current.cff) · https://federicomaya.com/publications.html
>
> Lean 4 certifica las afirmaciones aritméticas, algebraicas y deductivas de la biblioteca formal. Ni la verificación Lean de 51 módulos ni los experimentos de escala finita V52-1–V52-21 constituyen una prueba incondicional de la hipótesis de Riemann global; las cotas analíticas incondicionales de cruce de Lock 1 / Lock 2 que alimentan DL1a siguen **[OPEN]**. / Lean 4 certifies the arithmetic, algebraic and deductive statements of the formal library. Neither the 51-module Lean verification nor the finite-scale experiments V52-1–V52-21 constitutes an unconditional proof of the global Riemann Hypothesis; the unconditional analytic Lock 1 / Lock 2 crossing bounds feeding DL1a remain **[OPEN]**.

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
