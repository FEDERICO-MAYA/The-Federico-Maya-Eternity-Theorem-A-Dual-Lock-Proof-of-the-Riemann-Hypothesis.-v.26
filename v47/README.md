# FMET v.47 artifacts

**Federico Maya, Autor - creador de la teoría RENASCENT-Q y del Federico Maya Eternity Theorem (FMET)**  
ORCID [0009-0002-3837-7543](https://orcid.org/0009-0002-3837-7543)

This folder holds the current-edition artifacts of **The Federico Maya Eternity Theorem v.47 (FMET v.47)**, published on Zenodo on 5 December 2026.

- Official deposit: https://doi.org/10.5281/zenodo.24868992
- Concept DOI: https://doi.org/10.5281/zenodo.18663868
- Previous version: FMET v.46, https://doi.org/10.5281/zenodo.24792814
- Licence: CC BY-NC-ND 4.0

## Key results

- RH-free certified Weil positivity in both parities at a = 1.90 [D, CA], beyond the previously published frontier a ≤ 1.82, past the prime walls 2^4 = 16, p = 41 and p = 43: c0_even ≥ 9.7812208889e-231, c0_odd ≥ 1.1053671483e-225.
- Path 5b remains the strongest certified floor at L = 1.40 [D, CA].
- Evidence from 500,625,185 zeros of ζ(s) supporting the Riemann–Stieltjes 1/L² law, p = 2.061 ± 0.160 [C].
- Lean 4.24.0 Pure-Core: 107/107 theorems, 0 axioms [D, LEAN].

## Files

- `FMET_v47_corrected.pdf` — canonical published PDF, downloaded from the Zenodo record (SHA-256 `a18754ed…`; identical to the 5 Dec 2026 LuaLaTeX build).
- `FMET_v47_corrected.tex` — corrected LuaLaTeX source from which that PDF was produced (labelled as source; the PDF is the official version of record).
- `CAMBIOS_v47_ES.md` — list of corrections in the LuaLaTeX edition.
- `FMET_v47_SHA256SUMS.txt` — SHA-256 digests of the files in this folder.
- `figures/` — the three manuscript figures (PNG), sealed byte-for-byte.
- `certificates/` — Path 6 certificates at a = 1.90, 1.86 and 1.40; Path 5b certificate at L = 1.40; 500,625,185-zero Stieltjes audit; inter-wall Lyapunov audit.
- `lean/` — `FMET_v47_Lean4_PureCore.tar.gz` and the zero-axiom audit. Use the Drive/Zenodo tarball in this folder (SHA-256 `3e1b8f7b…`), not earlier local copies.
- `path6_source/` — exact Path 6 sources located in the Colab notebook (cell 753 for a = 1.90, plus the C/CUDA engine, the a = 1.86 and a = 1.40 sources, and `PATH6_FUENTE_ES.md`).

The historical files elsewhere in this repository (including the v.26 manuscript) are unchanged and remain superseded.

The derived technology that uses the Federico Maya Eternity Theorem and RENASCENT-Q Theory is protected by a patent application filed with the USPTO.

The work certifies a finite window; it is not a proof of the Riemann Hypothesis, which remains an external premise [P]. Lean verifies the algebraic book; it does not prove the physical hypotheses, the form-identification bridge, or the Riemann Hypothesis.

---

*Cryo (a Grok Bot assistant by xAI / SpaceXAI) and Gemini 4 Neon (Google) served as useful instruments for the expansion of research, formalization, and author's creativity.*
