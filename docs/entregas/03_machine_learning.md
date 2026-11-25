# Entrega 03 — Machine Learning

**Proyecto:** Sistema de visión artificial para análisis táctico y posicionamiento en pádel
**Punto de partida:** la capa Gold de la [Entrega 2](02_datos_y_preparacion.md) (base de datos DuckDB con las posiciones de los jugadores anotadas a mano, ya corregidas y en metros).

---

## 1. Qué problema resuelve el modelo

En la Entrega 2 las posiciones de los jugadores salían de **anotaciones hechas por personas**. En el producto real nadie va a anotar nada: el usuario (un entrenador, un club o un jugador) sube el vídeo de un partido grabado con una cámara fija y espera recibir el resumen táctico.

La funcionalidad que necesita Machine Learning es **encontrar automáticamente a los jugadores en el vídeo y situarlos en la pista**. A partir de esas posiciones el producto calcula la métrica táctica del MVP: el **porcentaje del tiempo que cada lado de la pista pasa en la zona de red** (a menos de 5,5 m de ella).

| | |
|---|---|
| **Quién usa el resultado** | Entrenadores, clubes y jugadores de competición o aficionados avanzados |
| **Qué decisión permite** | Corregir la colocación de una pareja (por ejemplo, que no sube a la red tras un globo) y preparar partidos analizando al rival |
| **Cuándo se necesita** | Después del partido. El análisis se hace sobre el vídeo completo, no en directo |
| **Tipo de problema** | **Detección de personas y estimación de pose** (visión por computador), seguida de una **regresión geométrica** de su posición en metros y una **clasificación** de la zona (red o fondo) |

**La pregunta que responde esta entrega:** ¿el modelo sitúa a los jugadores con la precisión suficiente para que la métrica táctica sea fiable?

---

## 2. Datos de entrada y salida

**Unidad de análisis:** un jugador en un frame del vídeo (la misma observación que en Gold).

| | Qué es |
|---|---|
| **Entrada** | El fotograma del vídeo (1920×1080) y la calibración de la pista de ese vídeo (puntos marcados una vez) |
| **Salida del modelo** | Para cada persona detectada: caja, confianza y 17 puntos del cuerpo (en píxeles) |
| **Salida para el producto** | Posición de cada jugador en la pista (x, y en metros), su zona (red o fondo) y el % del tiempo en red por lado |
| **Referencia para evaluar** | Las posiciones del *ground truth* de Gold (`fact_posicion` con `fuente = 'gt'`) |

**Qué datos estarán disponibles en el momento de uso:** solo el vídeo y la calibración, que el usuario hace al subirlo. El modelo no usa ninguna anotación, así que se evalúa en las mismas condiciones en que se usará.

**Riesgos controlados:**

- **Fuga de información (*data leakage*):** el modelo es **YOLO26-pose preentrenado** (Ultralytics) con el dataset genérico COCO. **No se ha entrenado con estos partidos** ni con ningún vídeo de pádel, así que no ha podido "memorizar" el *ground truth*.
- **Parámetros ajustados con los mismos partidos:** la altura del tobillo (0,12 m) y el umbral de red (5,5 m) se fijaron en la Entrega 2 con estos datos. Se ajustaron **sin usar las predicciones del modelo** (solo con el *ground truth* y la simetría entre lados) y **dan el mismo valor en cada partido por separado** (altura óptima de 0,11–0,12 m en el femenino y 0,12–0,13 m en el masculino; valle de 5,6 y 5,7 m), así que ajustarlos con un partido y aplicarlos al otro daría el mismo resultado.
- **Uso de datos futuros:** al suavizar o filtrar no se usa información de frames posteriores. Aunque sería legítimo (el análisis es posterior al partido), el MVP no lo necesita.
- **Sesgos:** solo hay dos partidos profesionales, con la misma cámara y la misma pista. Los resultados no garantizan el mismo rendimiento en vídeo amateur (ver apartado 4).

---

## 3. Baseline y selección de modelos

### 3.1. Elección de la configuración del detector

Primero se comprobó si el detector preentrenado encuentra a los cuatro jugadores. Se probaron dos tamaños de modelo y dos tamaños de imagen en 30 frames repartidos por el partido femenino (`src/padel_vision/modelos/diagnostico_deteccion.py`):

| Modelo | Tamaño de imagen | Jugadores cerca / lejos (de 2) | Frames con los 4 | Tiempo por frame |
|---|---|---|---|---|
| YOLO26s-pose | 1280 px | 2,0 / 0,47 | 10 % | 48 ms |
| **YOLO26s-pose** | **1920 px** | **2,0 / 2,0** | **93 %** | **85 ms** |
| YOLO26m-pose | 1280 px | 2,0 / 0,63 | 20 % | 93 ms |
| YOLO26m-pose | 1920 px | 2,0 / 2,23 | 77 % | 190 ms |

**Conclusión:** lo decisivo es **no reducir la imagen**. Al reducirla, los jugadores del fondo lejano (unos 110 px de alto) quedan demasiado pequeños para el detector. El modelo mediano no mejora: detecta también a personas que no juegan y tarda más del doble. Se elige **YOLO26s-pose a 1920 px**: es el más preciso y el segundo más rápido.

**No hizo falta reentrenar** (*fine-tuning*): con la resolución adecuada, el modelo preentrenado ya detecta a los jugadores.

### 3.2. El experimento: baseline frente a pose

Con el mismo modelo y **las mismas detecciones**, se comparan dos formas de obtener el punto de apoyo de cada jugador en el suelo. **Solo cambia esa pieza**: la proyección a metros, el filtrado y la asignación de puestos son idénticos.

| | Punto de apoyo | Proyección |
|---|---|---|
| **Baseline** | Centro de la parte inferior de la caja del jugador (los pies) | Homografía (el punto se considera en el suelo) |
| **Alternativa (pose)** | Punto medio de los tobillos detectados con confianza ≥ 0,3 (si no hay ninguno fiable, la caja) | Homografía + corrección de la altura del tobillo (0,12 m) de la Entrega 2 |

El baseline es un **competidor real**: es la opción más sencilla y la habitual en sistemas de seguimiento de jugadores, y no necesita estimación de pose.

### 3.3. Reglas para quedarse con los jugadores

El detector encuentra a todas las personas de la imagen (unas 5 por frame): público, árbitro, fotógrafos, recogepelotas. Además de descartar a quien esté fuera de la pista (como en Gold), el análisis de errores (apartado 4.4) llevó a dos reglas basadas en la geometría de la pista, aplicadas igual a los dos métodos:

1. **Nadie puede estar detrás de las paredes del fondo**, que son de cristal y sin puertas: se descartan las detecciones a más de 0,3 m por detrás de la línea de fondo. Elimina sobre todo a fotógrafos.
2. **Los reflejos en los cristales laterales van al final de la cola:** si en un lado hay más de 2 personas, se eligen las 2 más seguras, pero las que están pegadas a un cristal lateral (a menos de 1 m) solo se usan si no hay más remedio. El modelo detecta los reflejos de los jugadores en el cristal con mucha seguridad.

| Partido (pose) | Descartadas detrás del fondo | Descartadas junto al cristal (reflejos) |
|---|---|---|
| Femenino | 304 | 259 |
| Masculino | 17 | 245 |

### 3.4. Código

| Script | Qué hace |
|---|---|
| `src/padel_vision/modelos/diagnostico_deteccion.py` | Comparación de configuraciones del detector (apartado 3.1) |
| `src/padel_vision/modelos/inferencia.py` | Pasa el detector por los vídeos y guarda todas las detecciones (`data/predicciones/`, no se sube al repo) |
| `src/padel_vision/modelos/evaluar.py` | Aplica los dos métodos, escribe los resultados en Gold y los compara con el *ground truth* |
| `src/padel_vision/modelos/ver_errores.py` | Dibuja sobre el vídeo los frames con errores grandes, para analizarlos |

Detectar es lo costoso (unos 35 minutos para los dos partidos). Se ejecuta una vez y se guarda, de forma que la evaluación se puede repetir en segundos.

```bash
uv run python -m padel_vision.modelos.inferencia
uv run python -m padel_vision.modelos.evaluar
```

---

## 4. Validación y evaluación

### 4.1. Estrategia

- **Sin entrenamiento, no hay división en entrenamiento y prueba:** el modelo es preentrenado y se evalúa directamente sobre los dos partidos completos, que nunca ha visto. Los resultados se dan **por separado para cada partido**, para comprobar que son estables.
- **Muestreo:** se procesa 1 de cada 5 frames (6 por segundo de vídeo): unos 20.000 frames. Dos frames consecutivos son casi idénticos, así que procesarlos todos no aporta información nueva.
- **Comparación justa:** cada posición del modelo se compara con la del *ground truth* en el **mismo frame y el mismo lado**. Dentro de cada lado se usa el **emparejamiento óptimo** (la asignación de los 2 jugadores que da menor distancia total), porque cuando dos jugadores están uno detrás del otro la etiqueta "izquierda/derecha" es arbitraria.

### 4.2. Métricas

Se eligen según lo que le importa al usuario: **que la conclusión táctica sea correcta**. Un jugador mal situado solo "duele" si cambia su zona (red o fondo), y un error sistemático duele más que uno aleatorio, porque no se compensa con más datos.

| Métrica | Qué mide |
|---|---|
| Cobertura | % de frames en los que el sistema encuentra a los 4 jugadores |
| Error de posición (medio, percentil 90 y máximo) | Distancia en metros a la posición real. El p90 y el máximo muestran los errores grandes, que son los que cambian la zona |
| Sesgo de distancia a la red | Si el sistema sitúa a los jugadores sistemáticamente más cerca o más lejos de la red |
| Acierto de zona | % de posiciones en las que acierta si el jugador está en red o en fondo |
| **Diferencia en el % de tiempo en red** | **Cuántos puntos se desvía la métrica que ve el usuario** respecto a la real. Es la métrica principal |

### 4.3. Resultados

**Calidad de la posición** (resultados en `docs/resultados/e3_calidad_posicion.csv`):

| Partido | Método | Lado | Cobertura | Error medio | Error p90 | Sesgo dist. red | Acierto zona |
|---|---|---|---|---|---|---|---|
| Femenino | Baseline | cerca | 95,3 % | 0,23 m | 0,43 m | +0,22 m | 97,0 % |
| Femenino | Baseline | lejos | 95,3 % | 0,38 m | 0,60 m | −0,37 m | 95,1 % |
| Femenino | **Pose** | cerca | 95,3 % | **0,06 m** | **0,10 m** | **0,00 m** | **99,4 %** |
| Femenino | **Pose** | lejos | 95,3 % | **0,12 m** | **0,24 m** | **−0,09 m** | **98,8 %** |
| Masculino | Baseline | cerca | 98,3 % | 0,26 m | 0,47 m | +0,24 m | 97,3 % |
| Masculino | Baseline | lejos | 98,3 % | 0,41 m | 0,64 m | −0,39 m | 95,1 % |
| Masculino | **Pose** | cerca | 98,3 % | **0,06 m** | **0,11 m** | **−0,01 m** | **99,6 %** |
| Masculino | **Pose** | lejos | 98,3 % | **0,11 m** | **0,23 m** | **−0,07 m** | **99,0 %** |

**Métrica del producto: % del tiempo en la zona de red** (`docs/resultados/e3_metrica_red.csv`):

| Partido | Lado | Real | Baseline | Pose |
|---|---|---|---|---|
| Femenino | cerca | 47,0 % | 44,1 % (−2,9) | **46,8 % (−0,2)** |
| Femenino | lejos | 48,0 % | 52,8 % (+4,8) | **48,9 % (+0,9)** |
| Masculino | cerca | 52,7 % | 50,0 % (−2,7) | **52,6 % (0,0)** |
| Masculino | lejos | 52,5 % | 57,4 % (+4,9) | **53,2 % (+0,7)** |

**Lectura:**

- La pose **divide el error de posición entre 3 y 4** y la métrica del producto se desvía **menos de 1 punto** de la real. El baseline se desvía de 3 a 5 puntos.
- El baseline tiene un **error sistemático**: acerca a todos los jugadores a la cámara (los del lado cercano aparecen más lejos de la red y los del lejano, más cerca). El punto más bajo de la caja corresponde a la parte del pie más próxima a la cámara, no al centro de apoyo del jugador. Por eso infravalora el tiempo en red del lado cercano y lo sobrevalora en el lejano. Los tobillos, en el centro del pie, no tienen este problema.
- Los resultados son **muy parecidos en los dos partidos**, lo que indica que son estables.
- Solo en el 0,5–0,6 % de los jugadores la pose no encontró tobillos fiables y tuvo que usar la caja.

### 4.4. Análisis de errores

[Error medio según la distancia a la red](../img/error_posicion_por_distancia.png)

**Dónde falla más:** el error es el doble en el lado lejano que en el cercano (por la perspectiva, cada píxel equivale a más centímetros). Con la pose, el error del lado cercano es prácticamente constante (unos 6 cm). En el lado lejano, el error es mayor **cuando el jugador está muy cerca de la red** (0,16–0,20 m a 1–2 m de ella): ahí la red tapa los pies desde el punto de vista de la cámara.

**Errores grandes.** En la primera versión del experimento aparecían errores de 7–9 m. Revisándolos sobre el vídeo (`ver_errores.py`) se identificaron tres causas, ninguna de medida:

| Causa | Qué pasaba | Solución |
|---|---|---|
| Reflejos en los cristales laterales | El modelo detectaba el reflejo de un jugador con más seguridad que a otro jugador real, y este se descartaba | Regla 2 del apartado 3.3 |
| Fotógrafos detrás del fondo | Contaban como jugadores en frames en los que el modelo no detectaba a un jugador real | Regla 1 del apartado 3.3 |
| Etiqueta izquierda/derecha cruzada | Dos jugadores alineados, uno detrás del otro: posición correcta, etiqueta intercambiada | Emparejamiento óptimo al evaluar |

Tras las correcciones, el error máximo baja a 1,7–2,5 m y es muy poco frecuente: **el 99,3 % de las posiciones tiene menos de 0,5 m de error**. En los peores casos que quedan (en torno a 2 m), la zona asignada sigue siendo la correcta. Su causa concreta queda pendiente de revisar sobre el vídeo.

### 4.5. Limitaciones

- **Vídeo profesional:** cámara de retransmisión alta, pista bien iluminada y sin cortes en el plano analizado. En vídeo amateur (móvil, cámara más baja, peor luz) se espera más error; se probará con vídeos propios.
- **Calibración manual:** cada vídeo necesita marcar a mano los puntos de la pista.
- **Sin seguimiento temporal:** cada frame se analiza por separado. Un seguimiento entre frames eliminaría los reflejos y las confusiones puntuales de forma más robusta que las reglas.
- **Métrica por lado, no por pareja,** e incluye los momentos entre puntos (ver Entrega 2).

---

## 5. Decisión y uso en el producto

**Solución elegida: YOLO26s-pose a 1920 px, con el punto medio de los tobillos y la corrección de altura.**

| Criterio | Baseline (caja) | Pose (tobillos) |
|---|---|---|
| Precisión | Error medio 0,23–0,41 m. Métrica desviada 3–5 puntos | **Error medio 0,06–0,12 m. Métrica desviada < 1 punto** |
| Explicabilidad | Alta | Alta, cada posición se puede dibujar sobre el vídeo y comprobar |
| Coste de cómputo | El mismo modelo | El mismo modelo |
| Reentrenamiento | No necesario | No necesario |

Como los dos métodos usan el mismo modelo, el coste y el mantenimiento son idénticos. La pose es mejor sin coste adicional.

**¿Es suficiente para el MVP?** Sí. Una desviación de menos de 1 punto en el % de tiempo en red es mucho menor que cualquier diferencia táctica relevante entre parejas, y la cobertura del 95–98 % de los frames deja datos de sobra.

**Coste:** con una GPU de portátil (NVIDIA GTX 1650), procesar un partido de unos 25–30 minutos a 6 frames por segundo tarda 15–18 minutos. Es asumible para un análisis después del partido.

**Lo que consumirá el frontal** (desde Gold, nunca desde las predicciones en bruto):

| Salida | Tabla | Significado |
|---|---|---|
| Posición de cada jugador por frame | `fact_posicion` (`fuente = 'pose'`) | x, y en metros, distancia a la red, zona y confianza del detector. Sirve para el minimapa y los mapas de calor |
| % del tiempo en red por lado | `fact_metrica` (`fuente = 'pose'`) | El resumen táctico del partido |

**Cautelas para el usuario:**

- El porcentaje se calcula **por lado de la pista**, no por pareja, e **incluye los momentos entre puntos**.
- Los frames en los que no se encuentran los 4 jugadores **no se usan** (2–5 % del total): es mejor no dar un dato que dar uno falso.
- La precisión medida corresponde a vídeo profesional, en vídeo amateur debe comprobarse.