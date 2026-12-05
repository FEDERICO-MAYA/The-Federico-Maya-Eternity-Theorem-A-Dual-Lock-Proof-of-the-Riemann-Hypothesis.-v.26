> **Estado actual (4 dic 2026) / Current status (4 Dec 2026):** este repositorio conserva material histórico y **queda superado** por las ediciones vigentes. No lo tomes como el estado actual de la teoría, de los axiomas ni del programa de investigación.
>
> Current editions, DOIs and Lean status: [`CURRENT_STATUS.md`](CURRENT_STATUS.md) · machine-readable: [`latest.json`](latest.json) · website: https://federicomaya.com/publications.html
>
> The Riemann Hypothesis is not proved in this repository; it remains an external premise [P]. Lean verifies the algebraic book; it does not prove the physical hypotheses, the form-identification bridge, or the Riemann Hypothesis.
>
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
