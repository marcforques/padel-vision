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
3. **Seguimiento de parejas.** Cada pareja se reconoce por el color de su ropa, así que se la sigue aunque cambie de lado.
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

## Entregas

| Entrega | Contenido | Estado |
|---|---|---|
| 1 | [Ideas de producto](docs/entregas/01_ideas_producto.md) | ✅ |
| 2 | [Datos y preparación](docs/entregas/02_datos_y_preparacion.md) (Bronze → Silver → Gold) | ✅ |
| 3 | [Machine Learning](docs/entregas/03_machine_learning.md). Detección de jugadores y comparación con las anotaciones | ✅ |
| 4 | [Diseño del frontal y experiencia de usuario](docs/entregas/04_diseno_frontal_ux.md) | ✅ |
| Prueba | [Prueba con un usuario](docs/validacion_usuarios.md) | ✅ |
| Final | [MVP](docs/entregas/05_mvp_final.md). Parejas, coordinación y momento clave | ✅ |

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
│   └── sample/            # muestra pequeña de cada capa
├── db/schema.sql          # esquema de la base de datos Gold (DuckDB, modelo en estrella)
├── docs/
│   ├── entregas/          # documentación de cada entrega
│   ├── resultados/        # métricas de los experimentos (CSV)
│   ├── img/               # figuras y capturas
│   └── validacion_usuarios.md
└── src/padel_vision/
    ├── pipeline/          # silver.py y gold.py
    ├── vision/            # marcar_pista.py, pista.py (homografía) y camara.py (modelo 3D)
    ├── analisis/          # simetria.py, coordinacion.py y fragmentos.py (prueba con usuario)
    ├── modelos/           # inferencia.py, evaluar.py, parejas.py y herramientas para revisar errores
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

## Datos y privacidad

- **Datos de desarrollo.** [PadelTracker100](https://doi.org/10.5281/zenodo.14653706) (Bada-Nerín et al., 2026), con licencia CC BY 4.0. Son dos finales del World Padel Tour (Barcelona, 2022) con la pose de los jugadores anotada.
- **Minimización.** No se guardan nombres. En la base de datos solo hay coordenadas, y los jugadores se identifican por su puesto en la pista y su pareja.
- Los vídeos no se incluyen en el repositorio.
- En la prueba con un usuario el participante aparece de forma anónima.

## Limitaciones y trabajo futuro

El sistema solo se ha probado con vídeo profesional, y el porcentaje de red incluye los momentos entre puntos. Los siguientes pasos son separar el tiempo de juego, probarlo con vídeo amateur grabado en el club, subir un vídeo nuevo desde la propia aplicación y redactar el resumen con un modelo de lenguaje a partir de las cifras calculadas. El detalle está en la [entrega final](docs/entregas/05_mvp_final.md).

## Tecnologías

Python · OpenCV · Ultralytics YOLO · PyTorch · scikit-learn · pandas · DuckDB · Streamlit · Plotly