# Caminatas aleatorias, difusión estocástica y física de polímeros

Código de las simulaciones Monte Carlo del trabajo de **Física Estadística** (Grado en Física, Universidad de Córdoba, curso 2026/2027).

**Autores:** Mario Álvarez, Julio Ballesteros, Daniel Cazallo, Alejandro Cañero y Alejandro Gómez.

## Qué hace

Un único script, `simulaciones_random_walk.py`, genera las cuatro figuras del trabajo y calcula todos los resultados numéricos que aparecen en el texto y en las tablas:

| Función | Sección del trabajo | Qué calcula |
|---|---|---|
| `generar_figura_1` | 2.3 | Trayectorias 1D con envolventes ±√N y caminatas en la red Z² |
| `generar_figura_2` | 3.3 | Convergencia a la gaussiana, curtosis y test χ² ($M = 10^5$) |
| `generar_figura_3` | 4.5 | MSD de los regímenes browniano, persistente, CTRW y caminata de Lévy; exponentes con su error (método de bloques); browniano frente a vuelo de Lévy en 2D |
| `generar_figura_4` | 5.4 | Cadenas ideales frente a caminatas autoevitantes (algoritmo Pivot) en 2D y 3D; exponente de Flory |
| `verificar_polya` | 2.3.2 | Fracción de caminantes que vuelve al origen en d = 1, 2 y 3 |

## Cómo ejecutarlo

Requiere Python 3.9 o superior.

```bash
pip install -r requirements.txt
python simulaciones_random_walk.py
```

Tarda menos de un minuto en un ordenador normal. Las figuras se guardan en la carpeta `IMAGENES/` y los resultados numéricos se imprimen por pantalla.

## Reproducibilidad

El script usa una semilla fija (`numpy.random.default_rng(42)`), así que cada ejecución da **exactamente** las mismas figuras y los mismos números que aparecen en el trabajo. El archivo `salida_de_referencia.txt` contiene la salida completa de una ejecución, para poder compararla.

El cálculo de las incertidumbres de los exponentes de la Sección 4 usa un generador aleatorio independiente (`default_rng(1)`), de modo que no altera la secuencia aleatoria del resto de simulaciones.
