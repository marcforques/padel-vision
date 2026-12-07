# Prueba con un usuario

Siguiendo la recomendación, antes de añadir más métricas se ha comprobado con un jugador de pádel si el resumen del sistema coincide con lo que él ve en el vídeo y si le resulta útil.

---

## Cómo se ha hecho

**Participante.** Un jugador amateur con más de 10 años de experiencia. 

**Material.** Cinco fragmentos de 30 segundos del partido femenino, elegidos de forma automática para que fueran variados (un lado dominando la red, el otro lado dominándola, los dos parecidos y un tramo con muchas subidas y bajadas). Los fragmentos se generan con `src/padel_vision/analisis/fragmentos.py` a partir de las posiciones calculadas por el modelo, es decir, lo mismo que vería un usuario real.

**Desarrollo**

1. Primero vio los cinco fragmentos **sin ningún resultado** y dijo qué lado había estado más en la red y, aproximadamente, qué parte del tiempo (casi nada, un cuarto, la mitad, tres cuartos o casi todo).
2. Después volvió a verlos **con el minimapa y los porcentajes del sistema** y comentó si coincidían con lo que había visto.
3. Por último respondió unas preguntas sobre el producto.

Las respuestas se han pedido por rangos y no en porcentajes exactos, porque nadie puede calcular un 47 % a ojo.

---

## Resultados

**¿Qué lado ha estado más en la red?**

| Fragmento | Lo que dijo el jugador | Lo que dice el sistema (arriba · abajo) | ¿Coincide? |
|---|---|---|---|
| 1 | Abajo | Abajo (8 % · 78 %) | ✅ |
| 2 | Parecido | Parecido (62 % · 68 %) | ✅ |
| 3 | Abajo | Abajo (10 % · 68 %) | ✅ |
| 4 | Arriba | Arriba (81 % · 3 %) | ✅ |
| 5 | Parecido | Parecido (47 % · 49 %) | ✅ |

**El sistema coincide con el jugador en los 5 fragmentos.** El sistema considera que los dos lados están parecidos cuando la diferencia es menor de 10 puntos.

**¿Qué parte del tiempo?**

| Fragmento | Arriba (jugador · sistema) | Abajo (jugador · sistema) |
|---|---|---|
| 1 | casi nada · casi nada | casi todo · tres cuartos |
| 2 | la mitad · la mitad | la mitad · tres cuartos |
| 3 | casi nada · casi nada | casi todo · tres cuartos |
| 4 | casi todo · tres cuartos | casi nada · casi nada |
| 5 | la mitad · la mitad | la mitad · la mitad |

En 6 de las 10 estimaciones el jugador y el sistema eligen el mismo rango, y en las otras 4 se diferencian solo en un rango. En esos casos el jugador **exagera el dominio** de la pareja que está en la red (dice "casi todo" donde el sistema mide un 68–81 %). Es esperable, porque a simple vista se recuerda la imagen dominante y no el tiempo real. Justamente ese es el valor de medirlo.

**Comprobación visual.** Al ver el minimapa junto al vídeo, el jugador no encontró ningún momento en el que un punto estuviera fuera de su sitio.

**Otras respuestas**

| Pregunta | Respuesta del jugador |
|---|---|
| ¿Subían y bajaban coordinados? | Normalmente sí, pero en algún momento ha subido uno solo |
| ¿Dónde pondría la frontera entre red y fondo? | A unos 5 metros de la red |
| ¿Coincide el resumen con lo que había visto? | Sí |
| ¿Entiende qué significa el porcentaje? | "El tiempo del vídeo que la pareja está en la red" |
| ¿Tiempo entre puntos o solo tiempo de juego? | Le interesa más el tiempo de juego |
| ¿Para qué lo usaría? | Para analizar la coordinación de la pareja y ver en qué otros momentos se puede subir a la red |
| ¿Qué querría saber primero? | El tiempo en la red |
| ¿Cómo lo preferiría ver? | Primero el número y después el mapa para comprobarlo |
| ¿Graba sus partidos? | Todavía no, pero va a empezar a grabarlos con una GoPro |

Además comentó que ve potencial en la aplicación si funciona bien en todo tipo de niveles.

---

## Conclusiones

**Lo que confirma la prueba**

- **El resumen coincide con lo que ve un jugador.** Acierta el lado dominante en los 5 fragmentos y la proporción de tiempo con como mucho un rango de diferencia.
- **El umbral de red tiene sentido para un jugador.** Él pondría la frontera a unos 5 metros de la red, muy cerca de los 5,5 m que se eligieron con los datos en la Entrega 2.
- **El orden de la pantalla es el adecuado.** Quiere ver primero el número y después el mapa para comprobarlo, que es como está diseñada la pestaña Resumen.
- **La fuente de datos del producto es realista.** El propio jugador va a empezar a grabar sus partidos con una GoPro, que es exactamente el tipo de vídeo que usaría el producto.

**Lo que hay que mejorar, y coincide con lo que señaló el profesor**

- **Seguir a cada pareja.** Al explicar el porcentaje, el jugador habló de "la pareja", aunque la aplicación lo calcula por lado de la pista. Es lo natural para un usuario y confirma que hay que seguir a cada pareja aunque cambie de lado.
- **Separar el tiempo de juego.** Al jugador le interesa más el tiempo de juego que el tiempo total con los momentos entre puntos.
- **Siguiente métrica, la coordinación de la pareja.** Es lo primero para lo que usaría la herramienta, y él mismo observó momentos en los que solo subió un jugador.

**Limitaciones de la prueba.** Ha participado una sola persona, con fragmentos de un partido profesional. Para generalizar haría falta probarlo con más jugadores y entrenadores y, sobre todo, con vídeos amateur de distintos niveles, como el propio jugador apuntó.
---

## Qué se ha hecho a partir de la prueba

Las dos primeras mejoras que salieron de la prueba ya están en el MVP final ([entrega final](entregas/05_mvp_final.md)).

- **Los resultados ahora son por pareja.** El sistema reconoce a cada pareja por el color de su ropa y la sigue aunque cambie de lado. Se ha comprobado en los 18 tramos entre cambios de lado de los dos partidos.
- **La coordinación de la pareja ya se mide.** Es el porcentaje del tiempo en que un jugador está en la red y su compañero al fondo. Aparece como experimental hasta decidir con entrenadores a partir de qué separación cuenta como un error táctico.

Separar el tiempo de juego queda como trabajo futuro.