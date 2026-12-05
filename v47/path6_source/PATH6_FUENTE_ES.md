# Fuente exacta de Path 6 V3 (A100, Kaiser–Bessel) — hallazgo y verificación

Preparado para Federico Maya · 5 dic 2026 (hora de Costa Rica) · Solo lectura sobre Drive (no se modificó nada).

## 1. Dónde está
Notebook de Colab «THE FEDERICO MAYA ETERNITY THEOREM (FMET) on THE RIEMANN HYPOTHESIS. MAY - DEC-SIMS- 2026…»
(id Drive 18Lbj2MvhPMfjRZxF7EIPH8Aw_5zNIgyX). Se descargó la copia viva de Drive (modificada por última vez 5 dic 2026, 12:45 AM hora CR) y se comparó con la copia anterior (4 dic, 10:20 PM): las celdas 744 y 749–753 son idénticas en código y en salidas.

| Corrida | Celda | Id de celda | Ejecutada (hora CR, 4 dic) | JSON que produjo |
|---|---|---|---|---|
| a = 1.90 | 753 (0-based) | 88ePWhl3oV41 | 9:42:00 PM, 10 914.6 s | fmet_fo2_path6_a100_kaiser_a190_cert.json (timestamp 03:42:01Z = 9:42 PM CR; elapsed 10 913.69 s) |
| a = 1.86 | 752 | S57iglEWNE3I | 6:27 PM, 6 483.9 s | fmet_fo2_path6_a100_kaiser_a186_cert.json (00:27:58Z = 6:27 PM CR) |
| a = 1.40 (motor CPU anterior) | 744 | llT4kzi_dl_R | 1:14 PM, 15.8 s | fmet_fo2_path6_kaiser_a140_cert.json (19:14:12Z; SHA 3354917899d1… impreso por la celda = SHA del JSON local) |

Drive no contiene ningún .py/.cu/.c de Path 6: solo los JSON de certificado y de caché. El código vive únicamente dentro de esas celdas. La API de Drive disponible no expone historial de revisiones; no se pudo consultar.

## 2. Evidencia de coincidencia exacta (motor C/CUDA)
La celda calcula el nombre de la biblioteca como `sha256(CUDA_KERNELS_SRC + HOST_ARB_SRC + SM_ARCH)[:12]`. Extraje ambas cadenas por AST y recalculé con SM_ARCH = "sm_80" (A100):

- Celdas 752 y 753 → **55ed29c38c35**, que es exactamente el `libfmet_path6_a100_55ed29c38c35.so` impreso en el log de ambas corridas (a186 y a190).
- Las celdas 750 y 751 reproducen c3ecd6c9e458 y 3b0e5bdc2556 (las .so de sus corridas anteriores, que fallaron); la 749 daría adbf10d70b22. El método es sólido y discrimina versiones.
- Nota: el informe previo (VERIFICACION_PATH6_A190_ES.md) decía que el hash no se reproducía; eso fue un error de método mío. Queda corregido: **sí se reproduce**.

Coincidencias adicionales con el JSON a190 y el log: gamma 157, eps 0.20, k_def 48, S_limbs 62, W 17, Q_fine 1056, cuadratura fina 1.70e-261, log10 tau0 = −269.84 (perfil 1.90: target_tau 10^-262 / quad 10^-258), cadenas de log ("Pase final certificado A100", "GPU SELF-TEST OK", etc.) presentes en el código.

## 3. Qué versión usar
- **Archivo principal:** `fmet_fo2_path6_a100_kaiser_v3.py` = celda 753 tal cual (bytes exactos), TARGET_A = 1.90.
  SHA-256 `f756007b932de2ef0368aeeea0d2a71e4fb46205dbcc070708a04a1a08b3fff7`.
- **a = 1.86:** `fmet_fo2_path6_a100_kaiser_v3_cell752_a186.py` = celda 752 tal cual (TARGET_A = 1.86).
  SHA-256 `c6e73e3e7c92381cc214b847133e1c1c8b949a69ac7a112fcfe058a422323faa`.
  El perfil 1.86 es idéntico en ambas celdas; con TARGET_A = 1.86 la celda 753 reproduce la misma corrida (ver diferencias abajo).
- **Fuentes del módulo compilado** (extraídas de las cadenas de la celda; hash verificado): `gpu_kernels_55ed29c38c35.cu` (SHA e251993e…) y `host_arb_55ed29c38c35.c` (SHA bc224360…). Compilación: `nvcc -O3 -arch=sm_80 -Xcompiler -fPIC`, `gcc -O3 -march=native -fopenmp -fPIC`, enlace `g++ -shared … -lcudart -lcublas -lflint -lgmp -lm`.
- **a = 1.40:** salió de la celda 744, que es el motor CPU anterior (C/OpenMP + FLINT + OpenBLAS, `libfmet_path6.so`), no el motor A100. Se guarda aparte: `fmet_fo2_path6_kaiser_cpu_cell744_a140.py` (SHA 7bcd6a9e…). Esa corrida usó cachés de las celdas 741–743. En la V3 A100 el a = 1.40 es solo calibración (a=1.40 ODD, celda 750).

Diferencias entre celda 752 (a186) y celda 753 (a190) — ver `diff_cell752_vs_cell753.diff`:
1. Comentario de cabecera (línea 1) y `TARGET_A` (1.86 → 1.90).
2. Perfil 1.90: `target_tau_exp` 248 → 262, `target_quad_exp` 246 → 258, comentarios. Este es el único cambio matemático y solo afecta a 1.90. En 752 el perfil 1.90 era un borrador, ya que esa celda solo se corrió con 1.86.
3. `Q_max_lim` 1280 → 1536 (solo tope de búsqueda de cuadratura; a186 usó Q_fine = 624, muy por debajo).
4. Umbral de `B_batch` N_modes 36 000 → 40 000 (parámetro de rendimiento/lote; a190 tiene N_modes = 36 009).
Ningún cambio en el motor C/CUDA (mismo hash 55ed29c38c35).

## 4. Límites de la certeza
- Motor C/CUDA: coincidencia **exacta, demostrada por hash** con lo compilado en ambas corridas.
- Parte Python de la celda 753: Colab no guarda el código de cada ejecución; la evidencia es indirecta (celda sin cambios posteriores entre las dos copias del notebook, salidas ok a las 9:42 PM, y todos los parámetros/cadenas del JSON y del log coinciden con el código). Confianza alta, no demostrada por hash. Para dejarlo blindado: Federico puede abrir el notebook, no editar la celda 753 y en Zenodo subir el .py junto con su SHA-256; o conservar el JSON (el JSON no guarda hash de fuente).
- Revisiones de Drive (Archivo → Historial de versiones en Colab) podrían confirmar la fuente a las 9:42 PM; yo no puedo consultarlo.

## 5. ¿Se puede subir a Zenodo?
Revisado: no hay ZN-11, Zeno, USPTO, provisionales, patentes, religión ni credenciales. Solo rutas /MyDrive/FMET_v47 y el montaje de Drive (inofensivo). Puntos a decidir antes de publicar (no alteré el archivo exacto):
- Docstring (líneas 10–12, 55), mensajes y comentarios: «NUEVO RÉCORD MUNDIAL», «súper-récord», cita a Durmagambetov (preprints202611.2774.v1). Es lenguaje de afirmación fuerte; sugiero una copia con comentarios/docstring sobrios si se publica.
- Línea 14 «rigor incondicional (Anillo [C])» y línea 3294: el JSON lleva la cadena `"epistemic_ring": "[C] Unconditional RH-Free Ball Arithmetic…"`. En el manuscrito, RH es premisa externa [P] y la positividad de Weil certificada es aritmética de bolas; conviene que el texto de Zenodo describa el alcance exacto y no copie «unconditional».
- Cabecera línea 1: agradece «Gemini Neon and Grok»; tu frase vigente es «Cryo (a Grok Bot assistant by xAI / SpaceXAI) and Gemini 4 Neon (Google)…».
- El `.py` exacto + el `.cu`/`.c` + SHA256SUMS demuestran reproducibilidad. Si se prefiere versión limpia, se publica ambas: la exacta (hash coincide con la corrida) y una anotada. Cualquier cambio solo en comentarios no altera el hash de la .so (depende solo de las cadenas C/CUDA y SM_ARCH), pero sí el SHA del .py.

Requisitos para reproducir: GPU NVIDIA A100 (sm_80), CUDA/nvcc, cuBLAS, FLINT (arb) + GMP, gcc/g++ con OpenMP, PyTorch con CUDA, NumPy/mpmath según imports de la cabecera del script.

## 6. Archivos (SHA256SUMS_path6_source.txt)
- fmet_fo2_path6_a100_kaiser_v3.py (f756007b…3fff7)
- fmet_fo2_path6_a100_kaiser_v3_cell752_a186.py (c6e73e3e…23faa)
- fmet_fo2_path6_kaiser_cpu_cell744_a140.py (7bcd6a9e…03a4)
- gpu_kernels_55ed29c38c35.cu (e251993e…)
- host_arb_55ed29c38c35.c (bc224360…)
- diff_cell752_vs_cell753.diff
