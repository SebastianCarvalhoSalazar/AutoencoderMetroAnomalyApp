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

## Resultado

(Se completa al ejecutar.)
