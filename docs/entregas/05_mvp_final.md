# Entrega final · MVP

**Proyecto** · Sistema de visión artificial para análisis táctico y posicionamiento en pádel

Esta entrega cierra el MVP. Parte del diseño de la Entrega 4 y añade lo que pidieron el profesor y el jugador que probó la aplicación. Ahora el sistema sigue a cada pareja aunque cambie de lado, mide si la pareja sube y baja coordinada y señala el momento del partido en el que más cambia su presencia en la red. Además incorpora la parte de MLOps, que permite repetir cada resultado, detectar errores a tiempo y comprobar si el sistema funciona con vídeos distintos de los de desarrollo.

---

## 1. Qué hace el MVP

A partir del vídeo de un partido grabado con una cámara fija, el sistema localiza a los cuatro jugadores en cada momento, calcula su posición en metros sobre la pista y genera un informe táctico. Todo se calcula con el modelo de visión, sin ninguna anotación manual.

```
Vídeo ──► Detección de jugadores ──► Posición en metros ──► Seguimiento de parejas ──► Informe
          (YOLO26-pose, tobillos)    (homografía + cámara 3D)  (color de la ropa)        (app Streamlit)
```

El informe responde a cuatro preguntas.

| Pregunta | Qué enseña la aplicación |
|---|---|
| ¿Cuánto tiempo ha estado cada pareja en la red? | Una tarjeta por pareja con el porcentaje y el color de su ropa |
| ¿Ha cambiado durante el partido? | La evolución en tramos de 2 minutos con el momento clave marcado |
| ¿Qué pasó en ese momento? | El vídeo y el minimapa antes y después del cambio |
| ¿Suben y bajan juntos? | El porcentaje del tiempo en que un jugador está en la red y su compañero al fondo |

![Resumen del partido por pareja](../img/app_resumen_parejas.png)

---

## 2. Qué se ha añadido desde la Entrega 4

### 2.1. Seguimiento de cada pareja

**El problema.** Hasta ahora los resultados eran por lado de la pista. Pero las parejas cambian de lado cada pocos juegos, así que el "lado cercano" mezclaba a las dos parejas. En la gráfica de evolución se veía muy claro, porque las dos líneas se cruzaban cada vez que había un cambio de lado. El profesor lo señaló en la Entrega 2 y el jugador de la prueba habló de "la pareja" sin que nadie se lo sugiriera.

**La idea.** Si el sistema sabe de qué color va vestido cada jugador, puede seguirlo durante todo el partido. Y si sabe qué jugadores comparten siempre lado, sabe quién forma pareja con quién. El color sirve para reconocer a cada jugador, no para formar las parejas.

**Cómo funciona** (`src/padel_vision/modelos/parejas.py`)

1. Una vez por segundo se toma el torso de cada jugador, el rectángulo entre hombros y caderas que ya da el modelo de pose, y se calcula su color medio en el espacio Lab, que separa la luz del color.
2. Se corrige la iluminación. El lado de abajo y el de arriba no reciben la misma luz, y al principio el sistema agrupaba a los jugadores por lado y no por ropa. Para evitarlo se resta a cada color la mediana de su lado.
3. Se agrupan todos los colores en 4 grupos con KMeans, uno por jugador.
4. Cada pareja queda definida por **la combinación de los colores de sus dos jugadores**, sean parecidos o no. Por ejemplo, una pareja puede ser "camiseta roja más camiseta blanca". Para saber qué colores van juntos se cuenta cuántas veces aparece cada jugador **en el mismo lado** que cada uno de los otros. Los compañeros comparten lado todo el partido y los rivales nunca, así que de las tres formas posibles de emparejar a cuatro jugadores se elige la que más veces se repite.
5. Cada segundo vota qué pareja está abajo. Con una mayoría móvil de 31 segundos se eliminan los fallos sueltos y se obtienen los **tramos** entre cambios de lado. Los tramos de menos de 20 segundos se unen al tramo vecino, porque ningún cambio de lado dura tan poco.

Los tramos se guardan en Gold, en las tablas `dim_pareja` y `fact_tramo`. A partir de ahí cada posición de `fact_posicion` sabe a qué pareja pertenece.

**Validación.** Se sacó un fotograma del centro de cada tramo con la pareja que el sistema creía que estaba abajo (`modelos/ver_tramos.py`) y se revisaron uno a uno.

| Partido | Tramos detectados | Tramos correctos | Coherencia del color en cada tramo |
|---|---|---|---|
| Final femenina | 8 | 8 | 90–100 % |
| Final masculina | 10 | 10 | 97–100 % |

**Los 18 tramos son correctos.** La coherencia es el porcentaje de segundos del tramo en los que el color confirma a la pareja elegida, y la aplicación la enseña al usuario en la tabla "Cambios de lado detectados".

### 2.2. Coordinación de la pareja

**Qué mide.** El porcentaje del tiempo en que un jugador está en la zona de red y su compañero en la de fondo. En pádel eso deja un hueco en el centro de la pista. Para que dos jugadores a la par justo en la frontera no cuenten como descoordinados, además tienen que estar separados al menos 2 metros en profundidad.

**Validación.** Se calculó con las posiciones del modelo y con las anotaciones de PadelTracker100 (`analisis/coordinacion.py`).

| Separación mínima | Diferencia entre modelo y anotaciones |
|---|---|
| 1 m | menos de 0,8 puntos |
| 2 m (la elegida) | menos de 0,4 puntos |
| 3 m | menos de 0,9 puntos |

El modelo mide la coordinación casi igual que las anotaciones. Lo que sí cambia mucho es el resultado según la separación que se elija. En el partido femenino pasa del 31 % con 1 metro al 14 % con 3 metros. Por eso en la aplicación aparece como **experimental**. Falta decidir con entrenadores qué separación tiene sentido táctico. Los resultados completos están en `docs/resultados/coordinacion_validacion.csv`.

### 2.3. Momento clave

En la corrección de la Entrega 4 el profesor recomendó enseñar un solo tramo en el que cambie la presencia en la red, señalarlo en la gráfica y abrir ese momento en el vídeo. La aplicación lo hace sola.

1. Busca el mayor cambio en el tiempo en la red entre dos tramos seguidos de 2 minutos. Descarta los tramos con pocos datos, como el último, que suele estar incompleto.
2. Lo marca en la gráfica con una franja verde.
3. Para "antes" y "después" elige un fotograma en el que la pareja está en su situación típica de cada tramo y lo muestra junto al minimapa.

En la final femenina el momento clave llega en el minuto 14. El tiempo en la red de la pareja A sube del 31 % al 53 %. En el vídeo se ve a la pareja al fondo antes del cambio y en la red después, y además en el otro lado de la pista, porque entre medias han cambiado de lado. El sistema la sigue igualmente.

![Momento clave de la final femenina](../img/app_momento_clave.png)

### 2.4. Dos formas de ver los resultados

En la barra lateral se elige ver los resultados **por pareja** (la opción por defecto) o **por lado de la pista**. Las posiciones son las mismas y solo cambia cómo se agrupan. Por eso la media de los dos grupos coincide en las dos vistas.

| Final femenina | Por pareja | Por lado | Media |
|---|---|---|---|
| Tiempo en la red | 48 % y 48 % | 47 % y 49 % | 48 % |
| Descoordinación | 26 % y 22 % | 24 % y 24 % | 24 % |

La vista por lado se mantiene porque es útil para ver si un lado de la pista favorece más (el sol, el viento o el cristal en pistas exteriores). Para analizar a los jugadores la buena es la vista por pareja. Por lado, el momento clave de la final femenina sale en el minuto 18, pero ese salto mezcla el cambio de juego con un cambio de lado.

---

## 3. Arquitectura final

```
Bronze ──► Silver ──► Gold (DuckDB) ◄── Modelos ──► Backend ──► Frontal
JSON y     Parquet    modelo en        inferencia     informe.py  app.py
vídeo      limpio     estrella         evaluar                     graficos.py
                                       parejas
```

- **Gold** tiene las dimensiones `dim_partido`, `dim_calibracion`, `dim_puesto` y `dim_pareja`, y los hechos `fact_posicion`, `fact_metrica` y `fact_tramo`. El esquema está en `db/schema.sql`.
- Los resultados de los modelos vuelven a Gold con la columna `fuente` (`gt` para las anotaciones, `baseline` para la caja y `pose` para los tobillos). Así se comparan con la misma consulta.
- El **frontal solo lee de Gold** a través del backend. No sabe nada de vídeos en bruto ni de predicciones.
- Si no se ha ejecutado el seguimiento de parejas, la aplicación sigue funcionando por lado de la pista.

---

## 4. MLOps

Un modelo que funciona en un portátil no es todavía un producto. Esta parte responde a tres preguntas. ¿Se puede repetir cada resultado? ¿Nos enteramos si algo se rompe? ¿Funciona igual con vídeos distintos de los de desarrollo? Cada pieza se ha añadido para resolver un problema concreto del proyecto.

| Pieza | Problema que resuelve | Dónde está |
|---|---|---|
| Paquete con uv | Que el código funcione igual en cualquier ordenador | `pyproject.toml`, `uv.lock` |
| Catálogo de vídeos | Saber con qué vídeo exacto se hizo cada experimento sin subir los vídeos | `pipeline/catalogo.py`, `data/catalog.json` |
| MLflow | Elegir el detector con evidencia registrada y comparable | `modelos/experimentos.py` |
| Tests y CI | Detectar a tiempo un cambio que rompa la homografía o las métricas | `tests/`, `.github/workflows/ci.yml` |
| CLI con log JSON | Analizar un vídeo nuevo y dejar constancia de cómo ha ido | `scripts/analizar_partido.py`, `registro.py` |
| Alertas | Avisar al usuario cuando el resultado no es fiable | `analizar.py` |
| Drift con Evidently | Comprobar si el sistema ve lo mismo en un vídeo de club | `scripts/drift.py` |
| Docker | Arrancar la app y el análisis con un solo comando | `Dockerfile`, `docker-compose.yml` |

### 4.1. Reproducibilidad

Toda la lógica está en el paquete `src/padel_vision`, que uv instala en el entorno. `uv.lock` fija la versión exacta de cada dependencia. PyTorch se instala con GPU en Windows, donde se ha desarrollado, y solo con CPU en Linux, donde corren Docker y GitHub Actions. Así la imagen no carga varios GB de CUDA que no usaría.

Los vídeos no se suben al repositorio por tamaño y derechos. Para saber con qué datos se ha hecho cada cosa, el **catálogo** guarda una ficha por vídeo con su huella sha256, calculada con el contenido del fichero. Si cambia un solo byte, cambia la huella. Los 12 primeros caracteres son el `dataset_id` que registra cada experimento.

| Vídeo | dataset_id | Origen |
|---|---|---|
| Final femenina | `ae0df5e0c385` | PadelTracker100 (CC BY 4.0) |
| Final masculina | `1ec35c94ce13` | PadelTracker100 (CC BY 4.0) |
| Partido amateur | `08a67c76fd79` | YouTube, canal Padel Match Point, Creative Commons Atribución |

### 4.2. Experimentos del detector en MLflow

En la Entrega 3 se eligió YOLO26s a 1920 px con un diagnóstico cuyo resultado solo quedó en la terminal. Ahora cada configuración es un run de MLflow con sus parámetros, el `dataset_id` de los vídeos y sus métricas frente a las anotaciones, en 150 frames de cada partido. Una detección cuenta como acierto si está a menos de 1 m de un jugador anotado.

| Configuración | Recall | Frames con los 4 | Error medio | ms por frame |
|---|---|---|---|---|
| YOLO26s · 1280 px · conf 0,15 | 65,8 % | 17,7 % | 7,3 cm | 48 |
| **YOLO26s · 1920 px · conf 0,15** | **99,2 %** | **96,3 %** | **8,4 cm** | **85** |
| YOLO26s · 1920 px · conf 0,40 | 95,0 % | 81,7 % | 8,2 cm | 85 |
| YOLO26m · 1920 px · conf 0,15 | 99,6 % | 97,3 % | 6,3 cm | 191 |

![Configuraciones del detector en MLflow](../img/mlflow_detector.png)

- **La resolución es lo que más pesa.** A 1280 px se pierde un tercio de los jugadores, casi todos del fondo lejano.
- **Subir el umbral de confianza empeora.** Los jugadores lejanos se detectan con poca confianza, por eso se usa un umbral bajo y las reglas de limpieza quitan lo que sobra. La precisión es del 99,8 % en todas las configuraciones.
- **El modelo grande no compensa.** Gana menos de un punto y es 2,2 veces más lento.
- **El error medio no se puede mirar solo.** A 1280 px es menor, pero porque casi solo encuentra a los jugadores cercanos, que son los fáciles.

Se confirma la elección de la Entrega 3, ahora con la evidencia registrada. Los resultados están en `docs/resultados/mlflow_detector.csv`.

No se mide el cambio de identidad de los jugadores porque el sistema no usa un tracker con identificadores. En cada frame cada jugador se identifica por su puesto en la pista, y a lo largo del partido por el color de su ropa.

### 4.3. Tests e integración continua

Hay 22 tests que no necesitan vídeos. Usan los puntos de calibración del repositorio y casos inventados en los que se conoce la respuesta exacta.

- **Homografía.** Con una cámara inventada, las esquinas y la red vuelven a su sitio con menos de 1 cm. Con la calibración real, el error leave-one-out sigue por debajo de 20 cm.
- **Modelo de cámara.** La cámara sale en un sitio posible (detrás de la pista y en alto), coincide con la homografía a altura cero y la corrección del tobillo acerca el punto a la cámara.
- **Filtros.** Ningún jugador queda fuera de la pista y la frontera de 5,5 m entre red y fondo funciona en los dos lados.
- **Catálogo y log.** La huella identifica el contenido y no el nombre, cada evento del log es una línea JSON válida y las alertas saltan cuando deben.

En cada push, GitHub Actions instala las dependencias exactas de `uv.lock`, pasa el linter (ruff) y los tests, y si todo va bien construye la imagen de Docker. La insignia del README muestra el estado.

### 4.4. Análisis de un vídeo nuevo, log y alertas

`scripts/analizar_partido.py` analiza cualquier vídeo con la pista marcada. Usa **las mismas funciones del paquete** que el pipeline de PadelTracker100, así que un vídeo nuevo pasa exactamente por el mismo proceso. Deja las posiciones, las métricas y unos datos por frame en una carpeta, y añade una línea JSON en `logs/analisis.jsonl` con el `video_id`, la versión del modelo, el tiempo de cada etapa, los jugadores encontrados por frame, el error de la homografía y el estado.

```json
{"evento": "video_procesado", "video_id": "ae0df5e0c385", "modelo": "yolo26s-pose", "frames_procesados": 3600,
 "fps_proceso": 10.08, "pct_frames_4_jugadores": 94.7, "homografia_error_m": 0.145,
 "etapas_s": {"calibracion_s": 0.03, "deteccion_s": 357.11, "posiciones_s": 0.13}, "estado": "ok"}
```

El análisis se marca con un **aviso** y un mensaje que dice qué hacer cuando se encuentra a los cuatro jugadores en menos del 90 % de los frames o cuando el error de la homografía pasa de 30 cm. La detección se lleva el 99 % del tiempo, así que es lo primero que habría que acelerar.

### 4.5. Drift entre PadelTracker100 y un vídeo amateur

Todo el sistema se ha desarrollado y validado con dos finales profesionales. La pregunta es si funciona con un vídeo de club. Se analizaron 10 minutos de la final femenina y 10 minutos de un partido amateur de nivel 3 publicado en YouTube con licencia Creative Commons, grabado con una cámara detrás del cristal del fondo.

Se comparó frame a frame el brillo de la imagen, las personas detectadas, los jugadores que quedan tras los filtros, la confianza del detector y el tamaño de los jugadores. Cada variable se declaró numérica con `DataDefinition` y se comparó con `ValueDrift` usando la distancia de Wasserstein con un umbral de 0,1. Se eligió una distancia y no un test de hipótesis porque con miles de frames cualquier diferencia mínima saldría significativa.

| | PadelTracker100 | Amateur |
|---|---|---|
| Altura de la cámara | 7,9 m | 1,7 m |
| Error de la homografía | 0,15 m | 0,68 m |
| Frames con los 4 jugadores | 94,7 % | 3,0 % |
| Jugadores encontrados por frame | 3,95 | 2,20 |
| Personas detectadas por frame | 5,05 | 2,29 |
| Tamaño medio de los jugadores | 163 px | 309 px |
| Estado del análisis | ok | aviso |

![Distribución de cada variable en los dos vídeos](../img/drift_pt100_vs_amateur.png)

**Las cinco variables tienen drift y el sistema no funciona con este vídeo.** Solo encuentra a dos de los cuatro jugadores. Lo que falla es la detección y no los filtros, porque YOLO ya detecta solo 2,3 personas por frame. Los que encuentra son los cercanos, que salen el doble de grandes y con más confianza.

La causa principal es **la posición de la cámara**. A 1,7 m de altura los jugadores del fondo quedan pequeños y tapados por la red, la malla y los jugadores de delante, y los del lado de la cámara salen por debajo del encuadre cuando se acercan al fondo. El marcado de la pista no es el problema, porque el modelo de cámara se ajusta a los clics con 1,8 px de error, menos que en PadelTracker100. A esa altura un píxel equivale a mucha más distancia en la pista.

De aquí salen dos conclusiones.

- **Un requisito para el producto.** La cámara tiene que estar elevada y ver la pista entera, como las cámaras de streaming que ya tienen muchos clubes. Para fijar la altura mínima harían falta grabaciones a distintas alturas.
- **El sistema sabe cuándo no fiarse de sí mismo.** La alerta saltó sola y el drift explica por qué. Sin esto, el usuario habría recibido un informe con datos falsos sin saberlo.

El informe interactivo de Evidently está en `docs/resultados/drift_pt100_vs_amateur.html`. Evidently 0.7 necesita una versión de plotly incompatible con la de la app, así que `drift.py` declara sus propias dependencias en la cabecera (PEP 723) y uv lo ejecuta en un entorno aislado sin tocar el proyecto.

### 4.6. Docker

La imagen se construye en dos etapas. En la primera se instalan las dependencias de `uv.lock`, y en la segunda solo se copia el entorno ya instalado. Lleva ffmpeg y las librerías que necesita OpenCV, se ejecuta con un usuario sin privilegios y comprueba cada 30 segundos que la app responde. Los vídeos y la base de datos no van dentro de la imagen, se montan como volumen.

`docker-compose.yml` define tres servicios sobre la misma imagen.

| Servicio | Para qué |
|---|---|
| `app` | La aplicación en el puerto 8501 |
| `analisis` | Analizar un vídeo con el CLI |
| `jupyter` | Explorar los datos en el puerto 8888 |

### 4.7. Qué queda fuera y por qué

| Pieza | Por qué no se ha hecho ahora |
|---|---|
| Registro de modelos de MLflow | Solo hay un modelo en uso y no se reentrena. Tendrá sentido al ajustar el detector con vídeo amateur |
| API REST | La app y el CLI cubren el uso actual. Haría falta para que un club suba vídeos desde su web |
| Kubernetes | Un solo usuario y un solo contenedor no lo necesitan |
| Monitorización continua | Ahora el drift se lanza a mano. Con vídeos llegando a diario se programaría sobre el log JSON |
| LLMOps | Llegará con el resumen redactado por un modelo de lenguaje |

---

## 5. Cómo reproducirlo

```bash
uv sync
# Datos de PadelTracker100 en data/bronze/padeltracker100/ (ver README)
uv run python src/padel_vision/pipeline/silver.py
uv run python -m padel_vision.analisis.simetria
uv run python -m padel_vision.pipeline.gold
uv run python -m padel_vision.modelos.inferencia      # unos 35 minutos con GPU
uv run python -m padel_vision.modelos.evaluar
uv run python -m padel_vision.modelos.parejas
uv run streamlit run app/app.py
```

El orden importa. `gold.py` crea la base de datos de cero, así que después hay que volver a ejecutar `evaluar.py` y `parejas.py`.

La parte de MLOps se lanza así.

```bash
uv run pytest                                                   # tests
uv run python -m padel_vision.pipeline.catalogo                 # catálogo de vídeos
uv run python -m padel_vision.modelos.experimentos              # experimentos en MLflow
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db        # ver los experimentos
uv run python -m padel_vision.vision.marcar_pista data/amateur/amateur_1.mp4 1800
uv run python scripts/analizar_partido.py data/amateur/amateur_1.mp4 salida/amateur_1 --minutos 10
uv run scripts/drift.py salida/pt100_F salida/amateur_1         # drift
docker compose up app                                           # la app con Docker
```

---

## 6. Limitaciones

- **Con la cámara a la altura de una persona no funciona.** Se ha comprobado con un vídeo amateur. Necesita una cámara elevada que vea la pista entera.
- **El seguimiento de parejas necesita distinguir a los cuatro jugadores por su ropa.** No hace falta que los dos jugadores de una pareja vistan igual, pero si un jugador viste casi igual que uno de la otra pareja el sistema puede confundirlos. En ese caso la aplicación sigue funcionando por lado.
- **El porcentaje incluye los momentos entre puntos.** Al jugador de la prueba le interesa más el tiempo de juego.
- **La calibración de la pista es manual.** Hay que marcar los puntos de la pista una vez por vídeo.
- **La prueba con usuarios es de una sola persona.** Ver `docs/validacion_usuarios.md`.

---

## 7. Trabajo futuro

| Mejora | Cómo se haría |
|---|---|
| Fijar la altura mínima de la cámara | Grabar el mismo partido a varias alturas y repetir el análisis de drift |
| Adaptar el detector a cámaras de club | Anotar frames de vídeo amateur, reentrenar YOLO y registrar las versiones en MLflow |
| Separar el tiempo de juego | Detectar los golpes o la bola. PadelTracker100 ya trae los golpes anotados para validarlo |
| Subir un vídeo desde la aplicación | El botón ya está en la barra lateral. Faltaría marcar los puntos de la pista con clics y lanzar el CLI |
| Resumen redactado por un modelo de lenguaje | Pasarle solo las cifras calculadas para que no invente conclusiones |
| Fijar el umbral de coordinación | Decidir la separación mínima junto con entrenadores |
| Exportar el informe en PDF | Para que el entrenador se lo pase a los jugadores |