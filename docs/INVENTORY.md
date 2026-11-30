# Inventario de Auditoría - Market Risk Intelligence Lab (v0.1)

## 1. Repositorio Base
- **Commit:** f4d0b18 (main)
- **Tests:** 25 pasando (Python 3.14.6)
- **Estado:** Scaffold educativo con 18 modelos aislados. Requiere integración para la cadena vertical de renta fija.

## 2. Hallazgos del Chat 01 (Google Sheets)
- **Precio del Bono M:** Celda `G14` (calcula precio desde TIR en `F14`).
- **DV01:** Celda `L14` (fórmula: `=G14*J14*0.0001`).
- **Curva Cero:** Bloque de bootstrapping inicia en `H53`.
- **ERROR DETECTADO (Backtesting):** En `Risk_Cuantitativo`, el VaR usa datos in-sample. `D57` calcula el percentil con `AN11:AN271`, y `C61` cuenta las excepciones en `AN22:AN271` (incluye datos del pasado). En Python debemos hacer un VaR rodante (out-of-sample).

## 3. Caso de Referencia (Apéndice E - Manual V3)
- **Bono sintético:** Nominal 1,000,000; Cupón 5%; 2 años.
- **Curva:** q1 = 0.05, q2 = 0.06.
- **Resultados esperados:** PV = 981,581.31 | VaR99 = 1,266.96 | ES99 = 1,433.76.
