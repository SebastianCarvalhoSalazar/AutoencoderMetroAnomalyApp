# Revisión end to end antes de fusionar a `master`

Alcance: la rama `claude/repository-technical-audit-89x93t` (PR #1), que es lo que llega a `master`. La rama de investigación
(PR #2) se revisa aparte, porque no cambia ningún modelo en uso.

Regla: cada verificación se ejecuta en una **copia limpia** del repositorio (clon nuevo y entorno virtual nuevo con Python 3.10
y `requirements-lock.txt`), no en la copia de trabajo. Su resultado queda en la tabla de la sección final.

## Verificaciones y criterio de aprobación

| # | Área | Qué se hace | Aprueba si |
|---|---|---|---|
| R1 | Integridad del repositorio | Archivos grandes, secretos (patrones de claves y tokens), `.gitignore`, licencia, procedencia de datos | Ningún secreto; ningún archivo > 5 MB sin justificar; licencia y procedencia declaradas |
| R2 | Instalación limpia | Clon nuevo, `make install` con Python 3.10 | Instala sin errores |
| R3 | Pruebas | `make test` (unitarias, integración, AppTest y contraste de la auditoría) con `LANG=C.UTF-8`, como el CI | 0 fallos y cobertura ≥ 80 % |
| R4 | CI | Último commit en GitHub Actions: `tests` y `research` (TensorFlow) | Ambos en verde |
| R5 | Reproducibilidad del modelo | `make reproduce` en el clon y comparación con lo versionado (`artifacts/`, `configs/`, `reports/`) | Umbral, selección y métricas idénticos; diferencias solo en marcas de tiempo o duraciones |
| R6 | Reproducibilidad de la plataforma | `python scripts/fase3/build_plataforma.py` en el clon y comparación con `artifacts/plataforma/` | Contenido idéntico salvo metadatos de ejecución |
| R7 | Operación | Comandos de operación del README (`run_daily.py` línea A y red) | Terminan con código 0 y producen el registro de auditoría |
| R8 | App en navegador | `make e2e` (Playwright: app, página multilínea, auditoría UX) | Pruebas E2E aprobadas; sin errores de JS ni desbordamiento móvil |
| R9 | Documentación | Enlaces relativos del README y de `docs/` existen; cifras del README coinciden con `reports/`; README al día con la fase 3 | 0 enlaces rotos; 0 cifras discrepantes; secciones desactualizadas corregidas |
| R10 | Dependencias | Auditoría de vulnerabilidades conocidas de `requirements-lock.txt` (si la red lo permite) | Sin vulnerabilidades altas sin mitigar, o se documenta por qué no se pudo ejecutar |

Fuera de alcance de esta revisión: el despliegue (autenticación, programación, notificaciones), que el dictamen de producción
ya marca como **no listo** (`docs/validacion/DICTAMEN_PRODUCCION.md`), y la mejora de los modelos.

## Plan de recursos visuales para el README

Objetivo: que quien abra el repositorio entienda en un minuto qué hace cada módulo de la app y qué no hace. Las imágenes
salen de la app real, con datos reales, capturadas por un script reproducible (no a mano), para que se puedan regenerar.

1. **Diagrama de arquitectura en Mermaid** (se dibuja en GitHub sin imagen): datos → calidad → calendario → modelos
   (perfil contextual, coherencia de red, pronóstico) → servicio → app y operación por lote → registro de auditoría.
2. **Un recurso por módulo de la app**, con una frase de qué muestra y un enlace a su documento:

   | Módulo | Recurso | Fuente |
   |---|---|---|
   | Explorar una fecha (Línea A): veredicto, horas desviadas | captura | `docs/guia_visual/01_vista_general_anomalia.png` (existe) |
   | Gráficas por hora y tendencia | captura | `docs/guia_visual/02_graficas_hora_y_tendencia.png` (existe) |
   | Día normal (para comparar) | captura | `docs/guia_visual/03_dia_normal.png` (existe) |
   | Efecto de medición (elecciones sin cobro) | captura | `docs/guia_visual/04_efecto_de_medicion_elecciones.png` (existe) |
   | Carga de archivo y problema de datos | capturas | `05_carga_de_archivo.png`, `07_problema_de_datos.png` (existen) |
   | Red multilínea: esquema de las 11 líneas por hora | GIF corto (8–12 fotogramas, ≤ 2 MB) | nuevo, desde `R_red_hora_*.png` o capturado por hora |
   | Pronóstico del día siguiente con banda del 80 % | captura | `docs/guia_visual/fase3/R_pronostico.png` (existe) |
   | Catálogo de lo validado y lo descartado | captura | `docs/guia_visual/fase3/R_catalogo.png` (existe) |
   | Vista móvil | captura | `docs/guia_visual/fase3/R_movil_red.png` (existe) |

3. **Ubicación**: `docs/assets/readme/` con nombres estables; el README los enlaza con rutas relativas y texto alternativo.
4. **Regeneración**: un script Playwright (`tests/e2e/readme_assets.js`) que levanta la app, navega a cada estado y guarda las
   capturas con escala 2 y tema claro; el GIF se arma con ffmpeg (incluido con Playwright). Un `make readme-assets` lo ejecuta.
5. **Control**: una prueba que verifica que cada imagen enlazada en el README existe y pesa menos de 2 MB, y que el total de
   recursos no supera 10 MB.
6. **Honestidad**: cada captura con alerta lleva al lado la advertencia de la app ("anomalía estadística a verificar, no un
   incidente"); ninguna imagen sugiere detección temprana.

## Resultado (2026-11-29, commit abfa301 y siguientes)

Todo se ejecutó en clones nuevos de la rama con un entorno Python 3.10 nuevo instalado desde `requirements-lock.txt`.

| # | Resultado | Evidencia |
|---|---|---|
| R1 | **Aprueba** | 0 coincidencias de patrones de secretos (incluido el notebook); ningún archivo versionado > 5 MB (el mayor, `dev/model.ipynb`, 2,5 MB); 0 archivos `__pycache__`; licencia MIT; procedencia de datos declarada en el README y `docs/DATA_CARD.md` (la de Kaggle sigue sin verificar contra el Metro, ya declarado) |
| R2 | **Aprueba** | `make install` en 33 s sin errores |
| R3 | **Aprueba** | 195 aprobadas, 1 omitida (TensorFlow no instalado), cobertura 84,8 %, con `LANG=C.UTF-8` |
| R4 | **Aprueba** | GitHub Actions en el commit c94ffda: `tests` y `research` en verde. Antes, el CI de la rama de investigación detectó un defecto real (nombres de festivos según el idioma del sistema), corregido en abfa301 con prueba |
| R5 | **Aprueba (parcial)** | `make reproduce` (12,8 min) reproduce idénticos el umbral 7,3880, la selección y todas las métricas de los modelos sin TensorFlow. Diferencias: fecha y commit de construcción, y las filas de autoencoders, que no se generan sin `--research` (comportamiento documentado en `scripts/reproduce.py`). Los autoencoders quedan cubiertos por el trabajo `research` del CI, no por una reproducción completa local |
| R6 | **Aprueba** | `build_plataforma.py` (4,5 min): todos los artefactos de `artifacts/plataforma/` idénticos byte a byte; en el manifiesto solo cambian fecha, commit y segundos de construcción |
| R7 | **Aprueba** | `run_daily.py` Línea A (código 0, 1 registro) y `--red --pronostico --monitor` (código 0, 46 s, 11 registros de auditoría y 209 filas de pronóstico) |
| R8 | **Aprueba** | `make e2e`: 3 de 3 (app, página multilínea, auditoría UX) en 7,5 min |
| R9 | **Aprueba tras corregir** | 0 enlaces relativos rotos en 37 documentos; las cifras del README coinciden con `reports/holdout.md`, `reports/externo.md` y `reports/fase3/red.md`. Corregido: título, limitación "Solo Línea A" y estructura del repositorio (faltaban la página multilínea y los módulos de la fase 3) |
| R10 | **Condicional: no bloquea la fusión, sí un despliegue expuesto** | `pip-audit` sobre el lock: 4 de 65 paquetes con vulnerabilidades conocidas. tornado 6.5.10 (4, entre ellas denegación de servicio sin autenticación; la versión corregida 6.6 no está en el índice consultado), streamlit 1.39.0 (2: una SSRF solo en Windows y un hash débil en la caché; corregidas en 1.53.1 y 1.54.0), pillow 10.4.0 (53; 17 se corrigen en 12.x, que exige streamlit ≥ 1.54; 36 solo en 13.0, no publicada en el índice consultado), pytest 8.3.3 (1, solo desarrollo). La app no está desplegada; antes de exponerla hay que actualizar streamlit (y con él pillow) y revalidar con AppTest y E2E |

**Hallazgo operativo adicional:** con varios procesos pesados a la vez (pruebas, reproducción y operación), el pronóstico GBM se
volvió decenas de veces más lento: cada proceso usa todos los núcleos (OpenMP) y se estorban. Por separado, la misma prueba tarda
43 s y la operación 46 s. Para el despliegue: ejecutar los trabajos en serie o fijar `OMP_NUM_THREADS` por proceso.

**Dictamen de la revisión:** el código de la PR #1 está listo para fusionarse a `master`. Lo que no está listo es el despliegue
(dictamen de producción y R10), que no forma parte de esta fusión.

## Plan de recursos del README: ejecutado (2026-11-29)

11 recursos en `docs/assets/readme/` (2,7 MB en total; el mayor, el GIF de 19 fotogramas, 1,04 MB), enlazados desde las secciones
"Arquitectura" (Mermaid) y "La app, módulo por módulo" del README. Se generan con `make readme-assets` (`scripts/readme_assets.py`,
que reutiliza `tests/e2e/guia_visual.js` y añade `tests/e2e/readme_assets.js`). `tests/unit/test_readme_assets.py` comprueba que
cada imagen enlazada existe, pesa menos de 2 MB, tiene texto alternativo, que no hay imágenes huérfanas y que el total es menor de
10 MB. Cambios frente al plan: el GIF se arma con Pillow en lugar de ffmpeg (el ffmpeg de Playwright es una versión reducida) y las
capturas usan escala 1, como la guía visual existente, para mantener el repositorio liviano. Las capturas de carga de archivo usan
archivos de prueba derivados de los datos reales, y el README lo indica.
