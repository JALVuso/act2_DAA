# Planificación multiobjetivo de rutas de drones en entornos urbanos

Repositorio de la Actividad 2 de Diseño Avanzado de Algoritmos.

- **Enlace del repositorio:** `[COMPLETAR CON URL DE GITHUB / GITLAB]`
- **Fecha de entrega:** `[COMPLETAR FECHA DE ENTREGA]`

## Estructura del proyecto

- `common/`: geometría 2D, grafo de visibilidad con Dijkstra, evaluación con recargas y dominancia de Pareto.
- `exact_bb/`: búsqueda con retroceso y ramificación/poda multiobjetivo.
- `geo_heuristic/`: heurística geométrica guiada por visibilidad y pesos distancia/riesgo.
- `metaheuristic/`: *Simulated Annealing* multiobjetivo con escala de iteraciones dependiente de `N`.
- `experiments/`: generación de instancias (`N = 10, 15, 20, 25`) y benchmark de 5 réplicas con gráficas.
- `tests/`: pruebas unitarias (`python3 -m unittest discover -s tests -v`).

## Ejecución rápida

```bash
make generate
make benchmark
make run INPUT=data/instance_N10.json