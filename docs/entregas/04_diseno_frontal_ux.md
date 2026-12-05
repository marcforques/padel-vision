# Entrega 04 · Diseño del frontal y experiencia de usuario

**Proyecto** · Sistema de visión artificial para análisis táctico y posicionamiento en pádel

Esta entrega explica cómo usará el producto un entrenador o un jugador y por qué la pantalla está diseñada así. El mockup no es un dibujo aparte. Es la propia aplicación en Streamlit funcionando con los datos de Gold. Es una primera versión del diseño y la idea es seguir mejorándola de cara al MVP final, así que algunos elementos pueden cambiar o ampliarse.

---

## 1. Utilidad y valor del producto

**A quién va dirigido.** A entrenadores de pádel, clubes y academias, y a jugadores de competición o aficionados avanzados que graban sus partidos.

**Qué problema resuelve.** Hoy el análisis de un partido depende del ojo del entrenador. Es subjetivo y además el ojo se equivoca con la perspectiva. Al construir el sistema vimos una jugadora que en el vídeo parecía pegada a la red y en realidad estaba a casi 4 metros. El producto convierte el vídeo en posiciones medidas en metros y en un resumen táctico objetivo.

**Funcionalidades esenciales del MVP**

- Elegir un partido analizado
- Ver qué porcentaje del tiempo pasa cada lado de la pista en la zona de red
- Ver dónde han estado los jugadores con un mapa de calor sobre la pista
- Ver cómo cambia la presencia en la red a lo largo del partido
- Elegir un momento concreto y comprobar en el vídeo que los jugadores están donde dice el sistema
- Saber con qué fiabilidad se ha hecho el análisis

**Qué podrá decidir el usuario.** Un entrenador puede ver si una pareja no sube a la red, o si en una fase del partido dejó de hacerlo, y preparar el entrenamiento para corregirlo. Antes de un partido puede analizar cómo se coloca el rival. Y con el momento a momento puede enseñar al jugador el instante exacto en el que estaba mal colocado, con el dato y la imagen a la vez.

---

## 2. Flujo de usuario

El flujo es corto a propósito. El usuario no tiene que configurar nada para obtener el resultado.

**Flujo del MVP (lo que se enseñará el 9 de diciembre)**

1. El usuario abre la aplicación y elige un partido ya analizado en la barra lateral.
2. Ve la cabecera con la duración del vídeo y la calidad del análisis. Si es fiable aparece en verde y si no lo es aparece en naranja con un aviso.
3. En la pestaña Resumen lee las dos cifras principales, una frase que las resume, el mapa de calor y la evolución a lo largo del partido.
4. Si quiere comprobar algo pasa a la pestaña Momento a momento, mueve el deslizador hasta el instante que le interesa y ve el vídeo junto al minimapa con los cuatro jugadores.
5. Si tiene dudas sobre qué significa una cifra abre la pestaña Cómo se calcula.

**Flujo completo del producto (mejora futura)**

1. El usuario sube el vídeo de su partido grabado con cámara fija.
2. La aplicación le enseña un fotograma y le pide que haga clic en cuatro puntos conocidos de la pista, por ejemplo las esquinas. Esto solo se hace una vez por vídeo y lleva un par de minutos.
3. El sistema procesa el vídeo. Con una GPU de portátil tarda algo menos que la duración del partido.
4. El usuario recibe el mismo informe del MVP.

```
Elegir partido ──► Ver calidad del análisis ──► Resumen (cifras, frase, mapa, evolución)
                                                     │
                                                     ├──► Momento a momento (vídeo + minimapa)
                                                     └──► Cómo se calcula (qué mide y con qué error)
```

---

## 3. Diseño del frontal

La aplicación tiene una cabecera fija y tres pestañas. Las imágenes son capturas de la aplicación con los datos reales del partido femenino.

**Pestaña Resumen (pantalla principal)**

![Pantalla principal con el resumen del partido](../img/mockup_resumen.png)

Arriba están las dos tarjetas con el porcentaje del tiempo en la red de cada lado, cada una con su color. Debajo va la frase que resume el partido. En la parte inferior están el mapa de calor sobre la pista, con la zona de red sombreada en verde, y la gráfica de evolución en tramos de dos minutos.

**Pestaña Momento a momento**

![Vídeo junto al minimapa de un momento concreto](../img/mockup_momento.png)

Un deslizador permite elegir el segundo del vídeo. A la izquierda se ve el fotograma y a la derecha la pista vista desde arriba con los cuatro jugadores. Al pasar el ratón por un jugador se ve a cuántos metros está de la red.

**Pestaña Cómo se calcula**

![Explicación de qué mide el porcentaje y con qué precisión](../img/mockup_metodo.png)

Explica en lenguaje sencillo qué mide el porcentaje de red y cuál es la precisión medida en la Entrega 3.

---

## 4. Experiencia de usuario

**Lo más importante, arriba.** Un entrenador con poco tiempo tiene lo esencial sin hacer scroll. Primero ve si el análisis es fiable y después las dos cifras y la frase que las resume. El detalle queda para quien lo busque.

**Pocas cifras y bien explicadas.** El producto podría mostrar muchas estadísticas, pero el MVP se centra en una sola métrica bien validada. Cada tarjeta da el porcentaje, una barra que lo hace visual y una línea de contexto con el tiempo en el fondo y la distancia media a la red.

**El texto explica el dato, no lo decide.** La frase del resumen se construye a partir de las cifras y solo dice lo que dicen los números. Sirve para quien no quiere interpretar un gráfico. Ahora se genera con una plantilla y en el MVP final se podrá redactar con un modelo de lenguaje, siempre usando como base las cifras calculadas y nunca inventando conclusiones nuevas.

**Gráficos elegidos por la pregunta que responden**

| Pregunta del usuario | Elemento |
|---|---|
| ¿Cuánto tiempo han estado en la red? | Tarjetas con el porcentaje y una barra |
| ¿Dónde han estado? | Mapa de calor sobre la pista dibujada a escala |
| ¿Ha cambiado durante el partido? | Gráfica de líneas por tramos de dos minutos |
| ¿Me lo creo? | Vídeo junto al minimapa en el mismo instante |

**Colores coherentes.** El lado cercano es siempre amarillo y el lejano siempre naranja, en las tarjetas, en la gráfica y en el minimapa. El verde lima, el color de la bola, marca la zona de red y los elementos activos. Así el usuario no tiene que volver a mirar la leyenda.

**Lenguaje del usuario, no del modelo.** No aparecen términos como homografía, keypoints o frames. Se habla de lado cercano y lado lejano, de abajo y arriba en el vídeo, de zona de red y de metros.

**Gestión de resultados inciertos**

- La cabecera indica en qué porcentaje del vídeo se ha encontrado a los cuatro jugadores. Si baja del 80 % la etiqueta se vuelve naranja y aparece un aviso de que el resultado puede ser menos fiable.
- Los momentos en los que no se encuentra a los cuatro jugadores no se usan. Es mejor no dar un dato que dar uno falso.
- Debajo de la frase del resumen una nota recuerda que el porcentaje es por lado de la pista y no por pareja, y que incluye los momentos entre puntos. 
- La pestaña Cómo se calcula da el error medido (6 cm en el lado cercano y 12 cm en el lejano) y avisa de que la precisión se ha medido con vídeo profesional.
- El momento a momento existe para generar confianza. El usuario puede comprobar con sus propios ojos que el sistema ve lo mismo que él.

**Si falta algo, la aplicación no se rompe.** Si no hay partidos analizados aparece un mensaje que explica qué hacer. Si el vídeo original no está en el equipo se muestra solo el minimapa.

---

## 5. Continuidad hacia el MVP final

**Cómo se conecta con las entregas anteriores**

```
Vídeo ──► Detección (Entrega 3) ──► Gold en DuckDB (Entrega 2) ──► Backend del informe ──► Frontal
          modelos/inferencia.py     fact_posicion, fact_metrica     src/padel_vision/          app/app.py
          modelos/evaluar.py        fuente = 'pose'                 informe.py                 app/graficos.py
```

- El frontal solo lee de la capa Gold, nunca de Silver ni de las predicciones en bruto, como se pidió en clase.
- Usa las posiciones calculadas por el modelo (`fuente = 'pose'`), no las anotaciones. Lo que se ve es exactamente lo que vería un usuario real.
- El backend (`src/padel_vision/informe.py`) hace las consultas SQL y los cálculos. El frontal (`app/`) solo presenta. Si mañana se cambiara Streamlit por otra tecnología, el backend seguiría sirviendo igual.
- Los parámetros vienen de las entregas anteriores y no se escriben a mano en la pantalla. El umbral de 5,5 m sale del análisis de la Entrega 2 y el error de 6 y 12 cm, de la Entrega 3.

**Un diseño en evolución**

El frontal de esta entrega es una primera versión. Sirve para fijar el flujo, la información que se muestra y cómo se explica, pero la intención es mejorarlo antes de la entrega final, tanto en el aspecto visual como en las funcionalidades. La prueba con un jugador ayudará a decidir qué cambiar.

**Qué estará en la presentación final**

| Funcionalidad | Estado |
|---|---|
| Elegir partido analizado | Implementado |
| Calidad del análisis con aviso | Implementado |
| Tarjetas con el porcentaje de red por lado | Implementado |
| Resumen en texto | Implementado con plantilla, con un modelo de lenguaje si da tiempo |
| Mapa de calor y evolución | Implementado |
| Momento a momento con vídeo y minimapa | Implementado |
| Cómo se calcula | Implementado |

**Mejoras futuras**

- Subir un vídeo nuevo y marcar los puntos de la pista desde la propia aplicación (el botón ya aparece desactivado en la barra lateral)
- Separar el tiempo de juego de los momentos entre puntos
- Seguir a cada pareja aunque cambie de lado, para dar el resultado por pareja y no por lado
- Nuevas métricas como la coordinación de la pareja al subir y bajar
- Exportar el informe en PDF para compartirlo con los jugadores

**Cómo ejecutarlo**

```bash
uv run streamlit run app/app.py
```