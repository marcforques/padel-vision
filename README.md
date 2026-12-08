# Padel Vision 🎾

[![CI](https://github.com/marcforques/padel-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/marcforques/padel-vision/actions/workflows/ci.yml)

**Análisis táctico de pádel con visión artificial.** A partir del vídeo de un partido grabado con una cámara fija, el sistema localiza a cada jugador en la pista en metros, sigue a cada pareja aunque cambie de lado y genera un informe táctico objetivo.

> Proyecto final del Máster en Data Science e IA (Evolve) · Marc Forqués Isasi

![Resumen del partido por pareja](docs/img/app_resumen_parejas.png)

---

## El problema

En el pádel, el análisis de partidos y entrenamientos es visual y subjetivo. Depende del ojo del entrenador, y el ojo se equivoca con la perspectiva. No hay herramientas accesibles para medir aspectos tácticos clave, como **cuánto tiempo controla una pareja la red** o si los dos jugadores **suben y bajan coordinados**. La analítica deportiva avanzada existe en deportes como el fútbol profesional, pero es cara y no está pensada para el pádel.

**Para quién.** Entrenadores, clubes y academias, y jugadores de competición o aficionados avanzados.

## Qué hace

```
Vídeo ──► Detección de jugadores ──► Posición en metros ──► Seguimiento de parejas ──► Informe
          (YOLO26-pose, tobillos)    (homografía + cámara 3D)  (color de la ropa)        (app Streamlit)
```

1. **Detección.** Un modelo de visión (YOLO26-pose) encuentra a los jugadores en cada fotograma y localiza sus tobillos.
2. **Posición en metros.** Con unos puntos de la pista marcados una vez, el punto de apoyo de cada jugador se pasa a una vista de la pista desde arriba mediante una homografía y un modelo 3D de la cámara.
3. **Seguimiento de parejas.** Cada jugador se reconoce por el color de su ropa, y las parejas por qué jugadores aparecen siempre juntos en el mismo lado. Así se sigue a cada pareja aunque cambie de lado, aunque sus dos jugadores no vistan igual.
4. **Informe.** Tiempo de cada pareja en la zona de red, evolución durante el partido, momento clave con el vídeo de antes y después, mapa de calor y coordinación de la pareja.

## Resultados destacados

**Posición de los jugadores con un error medio de 6 a 12 cm**, sin ninguna anotación manual. Se comparó con un método sencillo (la parte de abajo de la caja que rodea al jugador) usando las anotaciones de PadelTracker100 como referencia.

| | Método sencillo (caja) | Pose (tobillos) |
|---|---|---|
| Error medio de posición | 0,23–0,41 m | **0,06–0,12 m** |
| Acierto de zona (red o fondo) | 95–97 % | **99 %** |
| Desviación del % de tiempo en red | 3–5 puntos | **menos de 1 punto** |

**Corrección de un sesgo de medida.** Al analizar los datos apareció un **sesgo de casi 1 m** entre el lado de la pista cercano a la cámara y el lejano. El tobillo no está en el suelo y la proyección lo desplazaba. Se corrigió con un modelo 3D de la cámara y se validó con la propia **simetría del juego**, ya que las parejas se cambian de lado. La diferencia entre lados bajó de **0,81 m a 0,087 m (−89 %)**.

**Seguimiento de parejas correcto en los 18 tramos** entre cambios de lado de los dos partidos, revisados uno a uno con el vídeo.

**Coordinación medida casi igual que con las anotaciones**, con menos de 1 punto de diferencia.

**Momento clave.** En la final femenina, en el minuto 14 la pareja A pasa del 31 % al 53 % del tiempo en la red. La aplicación lo encuentra sola y enseña el vídeo de antes y después.

![Momento clave de la final femenina](docs/img/app_momento_clave.png)

**Prueba con un jugador.** El resumen del sistema coincidió con lo que veía el jugador en los 5 fragmentos que analizó ([detalles](docs/validacion_usuarios.md)).

## MLOps

Cada resultado se puede repetir, los errores se detectan a tiempo y el sistema avisa cuando no debe fiarse de sí mismo. El detalle está en la [entrega final](docs/entregas/05_mvp_final.md#4-mlops).

| Pieza | Qué aporta |
|---|---|
| **uv y catálogo de vídeos** | Versiones exactas de cada dependencia y una huella sha256 por vídeo, que identifica los datos de cada experimento sin subir los vídeos |
| **MLflow** | Cuatro configuraciones del detector comparadas con las anotaciones. Gana YOLO26s a 1920 px, con un 99,2 % de recall a 85 ms por frame |
| **22 tests y GitHub Actions** | Linter, tests de la homografía, la cámara y los filtros, y construcción de la imagen de Docker en cada push |
| **CLI con log JSON y alertas** | Analiza cualquier vídeo, registra cada etapa y avisa si el resultado no es fiable |
| **Drift con Evidently** | Compara un vídeo amateur con PadelTracker100 |
| **Docker** | La app, el análisis y Jupyter con un solo comando |

**Prueba con un vídeo amateur.** Con una cámara de club a 1,7 m de altura el sistema solo localiza a los cuatro jugadores en el 3 % de los frames, frente al 95 % en el vídeo profesional. El análisis de drift muestra que el problema es la posición de la cámara, y la alerta avisó sola. De ahí sale un requisito para el producto, que la cámara esté elevada y vea la pista entera.

![Drift entre PadelTracker100 y el vídeo amateur](docs/img/drift_pt100_vs_amateur.png)

## Entregas

| Entrega | Contenido | Estado |
|---|---|---|
| 1 | [Ideas de producto](docs/entregas/01_ideas_producto.md) | ✅ |
| 2 | [Datos y preparación](docs/entregas/02_datos_y_preparacion.md) (Bronze → Silver → Gold) | ✅ |
| 3 | [Machine Learning](docs/entregas/03_machine_learning.md). Detección de jugadores y comparación con las anotaciones | ✅ |
| 4 | [Diseño del frontal y experiencia de usuario](docs/entregas/04_diseno_frontal_ux.md) | ✅ |
| Prueba | [Prueba con un usuario](docs/validacion_usuarios.md) | ✅ |
| Final | [MVP](docs/entregas/05_mvp_final.md). Parejas, coordinación, momento clave y MLOps | ✅ |

## Estructura del repositorio

```
padel-vision/
├── app/                   # frontal (Streamlit)
│   ├── app.py             # pantallas
│   └── graficos.py        # pista, mapa de calor y evolución (Plotly)
├── data/
│   ├── bronze/            # datos originales (no se suben por tamaño y derechos)
│   ├── silver/            # datos limpios (no se suben)
│   ├── predicciones/      # detecciones del modelo (no se suben)
│   ├── calibracion/       # puntos de la pista marcados a mano
│   ├── catalog.json       # catálogo de vídeos con su huella sha256
│   └── sample/            # muestra pequeña de cada capa
├── db/schema.sql          # esquema de la base de datos Gold (DuckDB, modelo en estrella)
├── scripts/               # analizar_partido.py (CLI) y drift.py (Evidently)
├── tests/                 # tests de la homografía, la cámara, los filtros, el catálogo y el log
├── Dockerfile             # imagen de la app y del análisis
├── docker-compose.yml     # servicios app, analisis y jupyter
├── docs/
│   ├── entregas/          # documentación de cada entrega
│   ├── resultados/        # métricas de los experimentos (CSV)
│   ├── img/               # figuras y capturas
│   └── validacion_usuarios.md
└── src/padel_vision/
    ├── pipeline/          # silver.py, gold.py y catalogo.py
    ├── vision/            # marcar_pista.py, pista.py (homografía) y camara.py (modelo 3D)
    ├── analisis/          # simetria.py, coordinacion.py y fragmentos.py (prueba con usuario)
    ├── modelos/           # inferencia.py, evaluar.py, parejas.py, experimentos.py (MLflow) y revisión de errores
    ├── analizar.py        # análisis completo de un vídeo nuevo
    ├── registro.py        # log estructurado en JSON
    └── informe.py         # backend del informe (consultas a Gold y cálculos)
```

## Cómo ejecutarlo

Hace falta [uv](https://docs.astral.sh/uv/) y Python 3.11 o superior. Para la detección se recomienda una GPU NVIDIA.

```bash
# 1. Instalar dependencias
uv sync

# 2. Descargar los datos y vídeos de PadelTracker100 desde Zenodo
#    https://doi.org/10.5281/zenodo.14653706
#    y descomprimirlos en data/bronze/padeltracker100/

# 3. Pipeline de datos
uv run python src/padel_vision/pipeline/silver.py
uv run python -m padel_vision.analisis.simetria
uv run python -m padel_vision.pipeline.gold

# 4. Modelos (la detección tarda unos 35 minutos con GPU)
uv run python -m padel_vision.modelos.inferencia
uv run python -m padel_vision.modelos.evaluar
uv run python -m padel_vision.modelos.parejas

# 5. Aplicación
uv run streamlit run app/app.py
```

El orden importa. `gold.py` crea la base de datos de cero, así que después hay que volver a ejecutar `evaluar.py` y `parejas.py`.

**Con Docker.** Con la carpeta `data/` preparada, la app arranca en http://localhost:8501 con

```bash
docker compose up app
```

**Analizar un vídeo nuevo.** Primero se marcan los puntos de la pista una vez y después se lanza el análisis.

```bash
uv run python -m padel_vision.vision.marcar_pista data/amateur/mi_video.mp4
uv run python scripts/analizar_partido.py data/amateur/mi_video.mp4 salida/mi_video
```

## Datos y privacidad

- **Datos de desarrollo.** [PadelTracker100](https://doi.org/10.5281/zenodo.14653706) (Bada-Nerín et al., 2026), con licencia CC BY 4.0. Son dos finales del World Padel Tour (Barcelona, 2022) con la pose de los jugadores anotada.
- **Vídeo amateur.** [Partido de nivel 3](https://www.youtube.com/watch?v=632k3fKraeA) del canal Padel Match Point, con licencia Creative Commons Atribución. Se usa solo para medir el drift.
- **Minimización.** No se guardan nombres. En la base de datos solo hay coordenadas, y los jugadores se identifican por su puesto en la pista y su pareja.
- Los vídeos no se incluyen en el repositorio.
- En la prueba con un usuario el participante aparece de forma anónima.

## Limitaciones y trabajo futuro

El sistema necesita una cámara elevada que vea la pista entera, y el porcentaje de red incluye los momentos entre puntos. Los siguientes pasos son fijar la altura mínima de la cámara, adaptar el detector a las cámaras de club, separar el tiempo de juego, subir un vídeo nuevo desde la propia aplicación y redactar el resumen con un modelo de lenguaje a partir de las cifras calculadas. El detalle está en la [entrega final](docs/entregas/05_mvp_final.md).

## Tecnologías

Python · OpenCV · Ultralytics YOLO · PyTorch · scikit-learn · pandas · DuckDB · Streamlit · Plotly · MLflow · Evidently · pytest · ruff · GitHub Actions · Docker