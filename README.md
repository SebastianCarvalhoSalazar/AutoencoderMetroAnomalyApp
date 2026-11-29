# Detección de anomalías en la afluencia horaria — Metro de Medellín (Línea A y red multilínea)

![Logo](./assets/logo.png)

Sistema que señala **días y horas cuya afluencia se desvía de lo esperado para su contexto de calendario** (día de la semana, festivo, Semana Santa, temporada de fin de año y nivel reciente de demanda), y explica qué horas se desvían, en qué dirección y con qué magnitud. Incluye una aplicación Streamlit, un pipeline reproducible y una evaluación con protocolo pre-registrado.

> **Dictamen de producción (2026-11-23):** **no apto como mecanismo de detección temprana de incidentes** (sin registro de incidentes para validar; detectó 1 de 3 incidentes reales verificados; no anticipa). **Apto con condiciones** como apoyo de revisión retrospectiva y control de calidad de los datos. Ver [`docs/validacion/DICTAMEN_PRODUCCION.md`](docs/validacion/DICTAMEN_PRODUCCION.md).
>
> **Estado del modelo (2026-11-23):** funcional y validado de extremo a extremo, pero **no cumple todos los criterios pre-registrados**. Cumple la tasa de alertas, la detección de perfiles incoherentes con el calendario, la superioridad frente al sistema original, la generalización a 2019 y la detección de eventos reales. **No cumple** la sensibilidad mínima a anomalías moderadas y severas ni la tasa máxima de alertas en festivos. Detalle en [`docs/validacion/INFORME_FINAL.md`](docs/validacion/INFORME_FINAL.md).

> **Fase 3 (2026-11-24): plataforma multilínea.** Página `Red multilinea` (en el menú lateral de la app) con:
> - un esquema de relaciones entre las 11 líneas;
> - reproducción por hora;
> - un detector de coherencia de red (recall moderado de la Línea A de 0,70 a 0,90 con el mismo presupuesto de alertas);
> - pronóstico del día siguiente por línea y hora (WAPE 11–28 % menor que el naive);
> - un catálogo de lo validado y lo descartado.
>
> La plataforma sigue sin servir para detección temprana ni localización de fallas: para eso faltan datos por estación y telemetría. Ver [`docs/validacion/F10_fase3_plataforma.md`](docs/validacion/F10_fase3_plataforma.md) y [`docs/fase3/HOJA_DE_RUTA_DATOS.md`](docs/fase3/HOJA_DE_RUTA_DATOS.md). Para reconstruir los artefactos: `python scripts/fase3/build_plataforma.py` (~12 min).

![Desviación de cada línea hora a hora el 28/08/2023: la Línea A cae a las 18–19 h](docs/assets/readme/08_red_por_hora.gif)

*Reproducción hora a hora de la desviación (z) de las 11 líneas el 28/08/2023, día de la suspensión de la Línea A en hora pico. Color = desviación frente a lo esperado; es una anomalía estadística a verificar, no un incidente confirmado.*

## Inicio rápido
```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10
make install            # pip install -r requirements-dev.txt && pip install -e .
make app                # streamlit run app.py
make test               # tests (unitarios, integración, app, contraste de auditoría) + cobertura ≥ 80 %
make reproduce          # pipeline completo: datos → selección → holdout → externo → artefacto (~10 min)
make determinism        # D9: dos ejecuciones aisladas con hashes idénticos
make install-research && make reproduce-research    # incluye las comparaciones con autoencoders (TensorFlow)
python scripts/run_daily.py --fecha 2023-08-28 --monitor     # operación por lote con registro de auditoría
python scripts/run_daily.py --red --fecha 2023-08-28 --pronostico --monitor   # 11 líneas + pronóstico del día siguiente
python scripts/fase3/build_plataforma.py                     # reconstruye los artefactos de la plataforma (~5–12 min)
python scripts/fase3/check_determinism_plataforma.py         # dos construcciones aisladas con hashes idénticos
python scripts/production_validation.py                     # simulación cronológica de producción (F8)
make e2e                                                    # E2E y auditoría UX con navegador (node + playwright)
make readme-assets                                          # regenera las imágenes de este README desde la app real
```

## Cómo funciona
1. **Datos** (`src/metro_anomaly/data.py`): valida el esquema de los archivos oficiales, normaliza las líneas, resuelve duplicados y **no imputa** (los faltantes se reportan como problema de calidad de datos). Se puntúan las horas 04–22; las 23:00 se excluyen (ver la ficha de datos).
2. **Calendario** (`calendar.py`): festivos de Colombia, Semana Santa, temporada de fin de año, vísperas y jornadas electorales (estas últimas solo para anotar).
3. **Modelo** (`detectors.py`, `perfil_contextual`):
   - perfil robusto (mediana/MAD) por tipo de día y hora, en log1p, relativo a un **nivel causal** (solo usa días anteriores);
   - z por hora;
   - score diario `peak_shift`, que capta tanto picos localizados como desplazamientos de todo el día.
4. **Umbral**: cuantil 95 % de los scores fuera de muestra de DEV (presupuesto de alertas del 5 %), congelado en `artifacts/modelo.json`.
5. **Categorías de salida:** *sin anomalía estadística*, *anomalía estadística* (con severidad empírica y frecuencia histórica), *posible problema de datos* y *efecto de medición conocido* (p. ej., no cobro electoral). Ninguna equivale a un incidente confirmado.
6. **App** (`app.py`, `service.py`): explorar cualquier fecha del histórico o cargar un `.xlsx`/`.csv` con el formato oficial (uno o varios días; para fechas futuras se necesitan ≥ 4 semanas previas en el archivo).

## Arquitectura
```mermaid
flowchart LR
  D["Archivos oficiales<br/>data/*.xlsx"] --> Q["Calidad de datos<br/>data.py"]
  Q --> C["Calendario<br/>calendar.py"]
  C --> P["Perfil contextual<br/>detectors.py"]
  P --> R["Coherencia de red<br/>red.py (líneas A, B, 1)"]
  Q --> M["Ausencia simultánea<br/>red.py"]
  C --> F["Pronóstico del día siguiente<br/>pronostico.py"]
  P --> S["Servicio y motor de reglas<br/>service.py · plataforma.py"]
  R --> S
  M --> S
  F --> S
  S --> A["App Streamlit<br/>app.py · pages/2_Red_multilinea.py"]
  S --> O["Operación por lote<br/>scripts/run_daily.py"]
  O --> L[("Registro de auditoría<br/>JSONL con hashes")]
```

## La app, módulo por módulo
Imágenes de la app real, generadas con `make readme-assets` (`scripts/readme_assets.py`). Las secciones 1, 2, 4, 5, 6 y 7 usan los datos históricos reales; la 3 usa archivos de prueba construidos a partir de ellos (`tests/e2e/make_ux_fixtures.py`). Toda alerta es una **anomalía estadística a verificar**, nunca un incidente confirmado.

### 1. Explorar una fecha (Línea A)
Elige un día y obtén el veredicto, su severidad, el score frente al umbral y los límites del sistema, siempre visibles.

![Veredicto del 28/08/2023: anomalía estadística de severidad extrema en las 18 y 19 h](docs/assets/readme/01_linea_a_veredicto.png)

| Horas y tendencia | Un día normal, para comparar |
|---|---|
| ![Afluencia observada frente a la esperada por hora y evolución del score en 60 días](docs/assets/readme/02_linea_a_horas_tendencia.png) | ![Día sin anomalía estadística](docs/assets/readme/03_linea_a_dia_normal.png) |

### 2. Efectos de medición conocidos
Las jornadas electorales sin cobro de pasaje aparecen como caídas, pero son un efecto de la medición (se cuentan validaciones pagas), y la app lo dice.

![Elecciones del 29/10/2023 clasificadas como efecto de medición](docs/assets/readme/04_linea_a_efecto_medicion.png)

### 3. Cargar un archivo y detectar problemas de datos
Acepta `.xlsx`/`.csv` en el formato oficial, valida el esquema y separa los problemas de datos (horas faltantes, días en cero) de las anomalías. Ejemplos con archivos de prueba: uno con una caída inyectada el 12/06/2024 a las 17–18 h y otro con ese día en ceros.

| Carga de un archivo | Problema de datos |
|---|---|
| ![Resultado de cargar un archivo de prueba de 61 días con una anomalía inyectada](docs/assets/readme/05_carga_archivo.png) | ![Día en ceros (archivo de prueba) clasificado como posible problema de datos](docs/assets/readme/06_problema_datos.png) |

### 4. Red multilínea (11 líneas)
Esquema de relaciones entre líneas, mapa de desviación por línea y hora, y evaluación del día con el motor de reglas (coherencia de red, ausencia simultánea, cierres programados).

![Página multilínea el 28/08/2023: esquema de la red, mapa de calor y evaluación por línea](docs/assets/readme/07_red_dia.png)

### 5. Pronóstico del día siguiente
Entradas por línea y hora con banda del 80 % calibrada, comparadas con el dato real cuando existe.

![Pronóstico de la Línea A con banda del 80 % frente al dato real](docs/assets/readme/09_pronostico.png)

### 6. Catálogo de modelos y evidencia
Qué está adoptado, qué es solo descriptivo y qué se descartó, con el documento de evidencia de cada uno.

![Catálogo de capacidades con su estado y evidencia](docs/assets/readme/10_catalogo.png)

### 7. Vista móvil
<img src="docs/assets/readme/11_movil_red.png" alt="Esquema de la red en un teléfono" width="320">

### 8. Cómo funcionan los modelos (página de investigación)
Explica con días reales cómo decide cada modelo en uso (perfil contextual y coherencia de red) y qué se aprendió del autoencoder estudiado. No genera alertas ni cambia ningún modelo.

![Página de investigación: perfil contextual de un día normal y coherencia de red del 28/08/2023](docs/assets/readme/12_investigacion_modelos.png)

## Líneas de investigación (cerradas)
Cada una con hipótesis y criterio fijados antes de calcular; ninguna cambió los modelos en uso.

| Línea | Pregunta | Resultado | Documento |
|---|---|---|---|
| Autoencoders (A1–A6) | ¿Aportan detección, coherencia entre líneas, aviso de cambio de régimen o un descriptor útil? | Solo A4 se cumple, como descriptivo (AUC 0,877 con 9 eventos); A1, A2 y A5 no cumplen; A3 descartada; A6 bloqueada | [`docs/investigacion_autoencoders/INFORME.md`](docs/investigacion_autoencoders/INFORME.md) |
| Persistencia del error del pronóstico (P1) | ¿Corregir con el error de ayer (AR(1)) mejora el pronóstico? | No cumple: r = +0,40 % [−2,37 %; +3,72 %]; réplica −3,51 % | [`docs/investigacion_pronostico/PLAN.md`](docs/investigacion_pronostico/PLAN.md) |
| Efectos mixtos para festivos (M1) | ¿Un efecto por identidad de festivo baja las alertas en festivos a ≤ 10 %? | No cumple: sigue en 11,1 % (Navidad y Año Nuevo) | [`docs/investigacion_mixtos/PLAN.md`](docs/investigacion_mixtos/PLAN.md) |

## Validación (resumen)
Protocolo:
- DEV (2022-01…2023-06) para seleccionar el modelo, con rolling origin mensual;
- HOLDOUT (2023-07…2024-06) con modelo y umbral congelados;
- EXTERNO: 2019 y estrés COVID 2020–2021.

La verdad de terreno son **anomalías sintéticas** con un catálogo pre-registrado y **eventos reales con fuente oficial**. Las etiquetas heurísticas del proyecto original **no** se usan como verdad: se demostró que reflejan sobre todo el calendario.

| Criterio | Resultado | |
|---|---|---|
| Tasa de alertas (holdout) 2–10 % | 2,2 % | ✔ |
| Recall severas ≥ 0,95 / moderadas ≥ 0,80 | 0,894 / 0,506 | ✘ / ✘ |
| Alertas en festivos ≤ 10 % | 11,1 % (Navidad y Año Nuevo) | ✘ |
| Perfil de festivo en día hábil ≥ 0,95 | 1,00 | ✔ |
| Mejor que el autoencoder original | +0,207 de recall moderado (IC > 0) | ✔ |
| Transferencia 2019 ≤ 15 % de alertas | 7,5 % | ✔ |
| Eventos reales prospectivos (COVID 2020, elecciones 2019 y 2023) | 4/4 | ✔ |
| Causalidad y determinismo | tests + doble ejecución | ✔ ([`reports/determinismo.md`](reports/determinismo.md)) |

¿Por qué no un autoencoder? Con el protocolo correcto, el AE original queda por debajo en todos los criterios y no detecta perfiles de festivo en días hábiles. El AE contextual tampoco los detecta y genera demasiadas alertas en festivos ([`reports/seleccion_dev.md`](reports/seleccion_dev.md)).

## Limitaciones principales
- Sensibilidad ~50 % a anomalías moderadas, la más débil en aumentos por evento.
- Falsos positivos en Navidad y Año Nuevo.
- Readaptación lenta ante cambios de régimen.
- Los criterios D1–D7 se validaron solo en la Línea A; las otras 10 líneas usan el mismo modelo en la plataforma multilínea, con la evaluación de `docs/validacion/F10_fase3_plataforma.md`.
- La validación primaria es sintética: faltan incidentes operativos verificados. Ver [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Estructura
```
app.py                  App Streamlit: explorar una fecha o cargar un archivo (Línea A)
pages/2_Red_multilinea.py  página de la plataforma multilínea (11 líneas, coherencia de red, pronóstico)
pages/3_Investigacion_modelos.py  página de investigación: cómo deciden los modelos (no genera alertas)
src/metro_anomaly/      data, calendar, detectors(_nn), injection, labels, evaluation, artifacts, service, operations,
                        simulation; fase 3: red (coherencia y alcance), pronostico, plataforma, operacion_red, fuentes/clima
                        investigación: detectors_mixtos (M1), AEMultilineDetector en detectors_nn
scripts/investigacion_*/  autoencoders, pronóstico (P1) y efectos mixtos (M1); reports/investigacion_*/ sus resultados
scripts/                data_quality, label_quality, run_eval, select_model, evaluate_holdout, evaluate_external,
                        build_artifact, reproduce, check_determinism, run_daily, production_validation
scripts/fase3/          eda, experimentos de red y pronóstico, build_plataforma, determinismo, simulación de operación
tests/                  unit/, integration/, e2e/, audit/ (contraste independiente de la auditoría)
artifacts/modelo.json   modelo final + umbral + procedencia
artifacts/plataforma/   artefactos de la página multilínea (se reconstruyen con build_plataforma.py)
configs/seleccion.yaml  selección congelada (y umbrales de las líneas base)
reports/                calidad de datos, etiquetas, selección DEV, holdout, externo, determinismo; fase3/
data/                   archivos oficiales 2019–2024, eventos_reales.csv, cierres_programados.csv, clima (Open-Meteo)
legacy/                 app original (solo referencia; ver legacy/README.md)
dev/                    notebook y artefactos originales (solo referencia de la auditoría)
audit/                  auditoría técnica y sus experimentos
docs/                   PLAN_MAESTRO, BITACORA, MODEL_CARD, DATA_CARD, REVISION_E2E, validacion/, fase3/, guia_visual/
```

## Validación de producción y UX (fase 2)
Simulación cronológica sin fuga, latencia intra-día, escenarios multi-día, robustez, eventos reales en fuentes oficiales, auditoría UX con navegador (35 pasos, axe, responsivo, UI = backend). Ver [`docs/validacion/F8_F9_produccion_y_ux.md`](docs/validacion/F8_F9_produccion_y_ux.md) y el protocolo de validación operacional [`docs/PROTOCOLO_VALIDACION_OPERACIONAL.md`](docs/PROTOCOLO_VALIDACION_OPERACIONAL.md).

## Trazabilidad
[Auditoría](audit/AUDITORIA.md) → [Plan maestro](docs/PLAN_MAESTRO.md) → [Bitácora](docs/BITACORA.md) → informes por fase en [`docs/validacion/`](docs/validacion/).

## Datos
Archivos de afluencia en `data/`. Según el README original provienen de Kaggle: https://www.kaggle.com/datasets/roysandoval/afluencia-metro-de-medelln-2023 (procedencia y licencia no verificadas contra una fuente oficial del Metro).
