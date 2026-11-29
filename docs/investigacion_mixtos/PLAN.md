# Investigación: efectos mixtos para los festivos (hipótesis M1)

Estado: **pre-registrado** el 2026-11-29, antes de programar el detector y de calcular cualquier resultado de M1. Diseño, datos y
criterio quedan fijos aquí; cualquier cambio posterior se registra en `docs/BITACORA.md` como desviación.

## Motivación

El modelo vigente (`perfil_contextual/peak_shift`, Línea A) no cumple el criterio D3: alertas en festivos de 11,1 % en el holdout
(2 de 18: Navidad 2023-12-25 y Año Nuevo 2024-01-01), con un máximo de 10 % (`reports/holdout.md`). El modelo junta todos los
festivos con los domingos en el tipo `domingo_festivo`, aunque cada festivo tiene su propia demanda. Un modelo de efectos mixtos
estima un efecto propio por festivo con sus pocas repeticiones (una por año) y lo encoge hacia el efecto medio de los festivos
según cuántos datos tenga.

Debilidades declaradas: (1) ya se sabe qué festivos fallan en el holdout; por eso se exige una réplica en 2019. (2) Son 18
festivos en el holdout: el criterio D3 se decide por una alerta.

## Alcance

- Solo festivos oficiales (`is_holiday`), en la Línea A, con el protocolo de evaluación vigente (`metro_anomaly.evaluation`).
- Fuera de alcance, con su razón: días especiales (24 y 31 de diciembre): en 2022–2024 no tienen las 19 horas completas (cierre
  anticipado) y la evaluación no los puntúa. Sábados de temporada (4 días por ventana): un solo grupo, sin repeticiones para estimar
  la varianza entre grupos, y sin criterio vinculado.

## Hipótesis M1

Un perfil con efecto aleatorio por identidad de festivo baja las alertas en festivos a ≤ 10 % sin perder detección ni romper los
demás criterios, y no empeora en 2019.

## Modelo (fijo)

Igual que el vigente (nivel causal de 28 días sin temporada, perfil de 365 días por tipo de día extendido, dispersión MAD,
agregación `peak_shift` con escalas de la historia de entrenamiento) salvo en los festivos:

1. Desplazado: y(d, h) = log1p(x) − nivel(d) (el mismo del vigente).
2. Referencia de un día d: ref(d, h) = mediana de y en los domingos **no festivos** con las 19 horas en [d − 56, d − 1]; exige
   ≥ 4 domingos (si no, la referencia es el perfil `domingo_festivo` del modelo).
3. Observaciones: para cada festivo pasado f con las 19 horas, δ(f, h) = y(f, h) − ref(f, h). Identidad k = nombre de
   `holiday_name` sin el sufijo " (observado)" y, si hay varios nombres, el primero. Ventana de festivos: desde 2019-01-01
   hasta el último día de la historia de ajuste, **excluyendo** los festivos cuyo día o ventana de referencia caiga en
   2020-03-01…2021-12-31 (COVID).
4. Estimación empírica de Bayes por hora h (efecto aleatorio de identidad):
   - μ_h = media de todas las δ(·, h); m_kh = media de δ en la identidad k (n_k observaciones).
   - σ²_h = varianza dentro de identidades, agrupada sobre las identidades con n_k ≥ 2 (Σ(δ − m_k)² / Σ(n_k − 1)); si ninguna
     tiene 2, la varianza de todas las δ.
   - τ²_h = max(0, var_k(m_kh) − media_k(σ²_h / n_k)) con ≥ 3 identidades (si no, τ² = 0).
   - u_kh = μ_h + w_k (m_kh − μ_h), con w_k = n_k τ²_h / (n_k τ²_h + σ²_h). Identidad sin observaciones: u = μ_h.
5. Valor esperado de un festivo d: ref(d, h) + u_k(d),h + nivel(d). La dispersión es la del tipo `domingo_festivo` (sin cambio).
6. Transferencia a 2019 (réplica): el modelo se ajusta solo con DEV, así que la ventana de festivos empieza en 2022-01-01 (sin
   esto entrarían los propios festivos de 2019).

Umbral: el del protocolo, p95 de los scores de días reales del periodo DEV (2022-04…2023-06, rolling mensual) del propio M1.

## Criterio de éxito (todos)

1. Holdout: alertas en festivos ≤ 10 % (D3).
2. Holdout: diferencia pareada de recall moderado (M1 − vigente), IC 95 % por bootstrap de semanas (2000 réplicas, semilla 0)
   que incluya 0 o esté por encima (límite superior ≥ 0).
3. Holdout: tasa de alertas entre 2 % y 10 % (D1) y recall de perfil de festivo en día hábil ≥ 0,95 (D4).
4. Réplica 2019: alertas en festivos ≤ 6,7 % (la del vigente) y tasa total ≤ 15 % (D6).

**Comprobación previa (si falla, se detiene):** el vigente reproduce con sus corridas guardadas 11,1 % de alertas en festivos en el
holdout y 6,7 % en 2019, con umbral 7,3880 (`configs/seleccion.yaml`) igual al p95 de sus scores de DEV.

Si cumple: se propone (no se aplica sin decisión) adoptarlo. Si no: se registra y se descarta.

## Descriptivo (no entra en el veredicto)

Festivos con alerta y sus scores en ambos modelos; efectos u_k de Navidad y Año Nuevo; tasa de alertas en festivos de DEV;
recall severo y por tipo.

## Resultado (2026-11-29, calculado después de fijar lo anterior)

**M1: NO CUMPLE (descartada).** Detalle en `reports/investigacion_mixtos/m1.md`. Comprobación previa correcta (umbral 7,3880;
festivos 11,1 % en el holdout y 6,7 % en 2019). Umbral de M1 (p95 de DEV) = 7,6658.

| Criterio | Exigido | Obtenido | ¿Cumple? |
|---|---|---|---|
| 1. Festivos en holdout | ≤ 10 % | 11,1 % (2/18: Navidad 10,65 y Año Nuevo 19,22; con el vigente 8,67 y 10,68) | no |
| 2. Recall moderado (M1 − vigente) | límite superior del IC ≥ 0 | −0,0055 [−0,0183; +0,0072] | sí |
| 3. D1 y D4 en holdout | 2–10 % y ≥ 0,95 | 2,5 % y 1,00 | sí |
| 4. Réplica 2019 | festivos ≤ 6,7 % y total ≤ 15 % | 6,7 % y 7,8 % | sí |

Causa (diagnóstico posterior, descriptivo): el efecto de identidad se aprende bien en casi todas las horas (Navidad 2023:
δ observado −0,72 a −0,93 en 05–08 h frente a u −0,70 a −0,92), pero en la franja de las 04 h los festivos de 2019 y el
2020-01-01 casi no tienen registros (41 y 1 entradas, frente a 1 300–1 700 en 2022–2024). Esas dos observaciones arrastran u a las
04 h a −2,0 (Navidad) y −3,1 (Año Nuevo); en 2023–2024 la franja sí opera y el z de esa hora se dispara. No se verificó con fuente
oficial si el horario de apertura de esos días cambió. Exploratorio, sin valor confirmatorio (variante elegida tras ver el
resultado y en el holdout ya conocido): con festivos solo desde 2022, los scores de Navidad y Año Nuevo bajan a 2,66 y 3,46.
Una versión robusta tendría que pre-registrarse de nuevo y confirmarse con datos posteriores a 2024-06.
