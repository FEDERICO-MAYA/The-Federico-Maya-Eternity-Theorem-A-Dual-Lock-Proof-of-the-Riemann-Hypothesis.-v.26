# Cambios de FMET v.47: edición LuaLaTeX corregida (5 dic 2026)

Archivos nuevos: `FMET_v47_corrected.tex` y `FMET_v47_corrected.pdf` (13 páginas, A4). No se tocó el PDF original de 16 páginas.
SHA-256 del PDF corregido: `a18754ed2bce2ff1a7727b01fe1b7aa3d204c4fb903355a8f9a5b6212781b582`.
Compilación: `lualatex` en tres pasadas, sin errores, sin referencias indefinidas y sin cajas desbordadas.

## Título y etiquetas
1. **Título.** Se mantiene la fuerza y se precisa el sentido: «Unconditional (RH-Free) Certified Weil Positivity … [D, CA]». «Confirmation» del 1/L² pasa a «High-Precision 500,625,185-Zero Evidence for the Riemann–Stieltjes 1/L² Law [A]/[C]».
2. **Definición 1.1, «Unconditional».** Se define una sola vez: sin suponer RH, GRH ni ERH, sin datos de ceros de ζ y sin premisas automórficas externas, en ventana finita.
3. **Protocolo epistémico (Tabla 1).** Se alinea con tus etiquetas. [D, LEAN] para Lean; **[D, CA]** para lo deducido con certificación computacional y sin RH (Path 5b y Path 6); [A] para la base de confianza (datos Platt/LMFDB, arb, cuSOLVER con Rump–Higham, auditoría de GPU); [C] para la ley 1/L², la escala de Fuchs, la tendencia entre muros y la ley de tendencia; [P] para RH/GRH y los programas automórficos externos; [R] sin retiros. Antes, en el PDF, [C] significaba «certificado» y chocaba con tu [C] de conjetura.

## Contenido nuevo o corregido
4. **Lema puente explícito (Lema 2.4).** Q_a(u) ≥ Q_σ(u) ≥ c0‖u‖², con σ = W − κ p_b − (1−κ) Λ_b, b = 2.00 y c0 = s_cert·min(1, λ_min(I − VᵀY)) − ε_quad − ‖B_tail‖. Se prueba en siete pasos sacados de la derivación del PDF y del certificado: soporte de |û|², tipo exponencial de Kaiser–Bessel con Paley–Wiener, cota de Schur Λ_b, piso β, truncación de Legendre, cuadratura y deflación con Ostrowski–Gershgorin. Va etiquetado [D, CA], con la transferencia algebraica [D, LEAN] y la base de confianza [A].
5. **Observación sobre las colas.** Están acotadas por debajo de e^−700 ≈ 10^−304 (‖B_tail‖, ‖C_tail‖ < 10^−308), aparecen como 0 en el JSON y no cambian ninguna de las 11 cifras impresas de c0.
6. **Frase canónica de Lean, literal**, en el resumen, en la Tabla 1 y en §4.1.
7. **Lean:** 107/107 teoremas con 0 axiomas, 123 declaraciones (107 teoremas, 15 definiciones, 1 estructura), siete módulos. Se dice que el archivo sellado (SHA `3e1b8f7b…`) se recompiló de forma independiente con el mismo resultado.
8. **Path 5b** se presenta como el piso más fuerte en L = 1.40 (en el texto y en negrita en la Tabla 2). Path 6 en 1.40 queda como verificación cruzada.
9. **Récords.** «World record a = 1.82» pasa a «previously published frontier a = 1.82 [Durmagambetov]», y «super-record» a «new certified frontier».
10. **Identificadores históricos.** `witness_path6_a186_world_record_p41`, `witness_path6_a190_super_record_p43`, `CONFIRMED_1_OVER_L2_LAW` y el campo JSON `epistemic_ring = "[C] Unconditional…"` se explican en §4.1, §3.2 y en el Apéndice B nuevo, sin rehacer el tarball. Son identificadores dentro de artefactos sellados y se dice cuál es su contenido real.
11. **Figura 1.** El pie dice «Certified F-O2 ladder (RH-free) [D, CA]». La imagen se deja idéntica byte a byte a su sello; el pie aclara que el «Unconditional» impreso dentro de ella significa «sin RH» según la Definición 1.1.
12. **Sección 5 nueva: «Constructal Outlook: Where the Programme Points».** Parte de la ley constructal de Bejan aplicada en RENASCENT-Q a flujos de información locales y no locales sobre la geometría espectral, con tu redacción pública. Tiene cinco puntos:
    - (1) la arquitectura de certificación evoluciona de forma constructal [D];
    - (2) la frontera avanza muro a muro, 1.30 → 1.40 → 1.86 → 1.90, con 1.82 externo; el desvío respecto a 4πe^{2a} − 10a − 15.5 es +0.15 para Path 5b y +1.44, +2.31 y +2.385 para Path 6. En 1.86 y 1.90 se descompone en −ln s_cert ≈ 1.72–1.76 más un residuo de Schur casi constante (+0.589 → +0.620). Tabla 7 nueva, [C];
    - (3) cada muro tiene un costo acotado e independiente de la altura, ρ_geom ≤ 3.945×10^−5;
    - (4) próximos muros: 47 (a ≈ 1.9251), 49 (a ≈ 1.9459) y 53 (a ≈ 1.9851); proyección c0(2.00) ≈ 10^−283.6, [C];
    - (5) la frontera global δW < Γ_geom para todo a es el siguiente objetivo, [P] hasta probarse.
13. **Apéndice A, completo con cuatro erratas verificadas:**
    - (1) el título de Zhu;
    - (2) las 92 declaraciones de StieltjesIntermodCore;
    - (3) KreinDarbouxCore: dos lemas auxiliares generados por el compilador usan propext, así que la frase exacta es «ningún teorema depende de axiomas»;
    - (4) el recuadro de la Figura 6a de v.46, de 97.4–99.3 % a 98.225–99.862 % (raw) y 100.607–102.169 % (Blackman–Harris), según las notas del registro Zenodo de v.46.
    El PDF original anunciaba cuatro y solo imprimía dos.
14. **Apéndice C, Tabla de SHA.** Digestos completos, sin truncar. Lean al tarball nuevo (`3e1b8f7b…`) y auditoría `04b5b35b…`. El JSON del paso C (`08c3bad1…`) sale del núcleo y se explica como superado (Apéndice B).
15. **Textos fijos, literales:** línea de autor (portada y firma), ORCID, agradecimiento, frase de patente sin números y aviso de PI con la ley de Costa Rica, la federal de EE. UU. y la internacional. La advertencia de que esto no es una prueba de RH aparece una sola vez, en §6.2.
16. **Se mantiene todo tu contenido técnico:** las tablas 2–6, las tres figuras, los teoremas 15, 19 y 22–26, la identidad de cancelación, la dedicatoria y las 19 referencias. Se agrega Bejan, *The Physics of Life* (2016).
17. **Correcciones menores:** W ≤ 17×64 = 1,088 bits (el PDF decía 1,024) y la fórmula de p_a con 2 ln p/√n, leída de la posición de los glifos del PDF.

## Sin resolver o pendiente de tu decisión
- La Figura 1 sigue diciendo «Unconditional» dentro de la imagen. Cambiarlo exige regenerar el PNG en Colab, lo que cambia su SHA y la Tabla C.
- Siguen pendientes los nombres Lean históricos y el JSON del paso C sin regenerar, por decisión de no rehacer el tarball.
- El motor Path 6 sigue sin un `.py` fuente limpio fuera del cuaderno Colab. En la verificación previa, el `.so` del log no reproducía el hash de las fuentes de la última celda, probablemente por un retoque menor posterior a la corrida. No afecta al certificado JSON, pero si alguien pide reproducir bit a bit, conviene publicar el fuente exacto usado.
