> **Edición vigente (18 dic 2026) / Current edition (18 Dec 2026): FMET v.51** ([10.5281/zenodo.25397516](https://doi.org/10.5281/zenodo.25397516)), nueva versión de v.50 / new version of v.50. Lean 4.24.0 Pure-Core: 40 módulos, 853/853 declaraciones, 0 axiomas [D, LEAN]. Libro público / Public ledger: 832/832 (`FM-PUB-000001..FM-PUB-000832`). Algoritmos Duales Maya–Gemini (1D–12D) / Maya–Gemini Dual Algorithms (1D–12D). Certificación Arb de los primeros 2.000.000 de ceros y certificación sin tablas en la franja aislada del cero n.º 100.000.000 / Arb certification of the first 2,000,000 zeros and table-free certification on the isolated strip of the 100,000,000th zero. Ediciones vigentes de RENASCENT-Q / Current RENASCENT-Q editions: v.55 ([10.5281/zenodo.25030747](https://doi.org/10.5281/zenodo.25030747)) y / and v.55 Extension ([10.5281/zenodo.25111207](https://doi.org/10.5281/zenodo.25111207)).
>
> Official deposit: https://doi.org/10.5281/zenodo.25397516 · **artefactos vigentes en este repositorio / current artifacts in this repository:** [`v51/`](v51/) · [release v.51](https://github.com/FEDERICO-MAYA/The-Federico-Maya-Eternity-Theorem-A-Dual-Lock-Proof-of-the-Riemann-Hypothesis.-v.26/releases/tag/v.51) · status: [`CURRENT_STATUS.md`](CURRENT_STATUS.md) · [`latest.json`](latest.json) · [`CITATION.current.cff`](CITATION.current.cff) · https://federicomaya.com/publications.html
>
> Lean verifica el libro algebraico, algorítmico y deductivo; Arb certifica dominios finitos. La cota uniforme del continuo (E-IR) y la hipótesis de Riemann global permanecen **[OPEN]**. / Lean verifies the algebraic, algorithmic and deductive book; Arb certifies finite domains. The uniform continuum bound (E-IR) and the global Riemann Hypothesis remain **[OPEN]**.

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
