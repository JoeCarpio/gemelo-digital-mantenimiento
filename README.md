# 🛠️ Gemelo digital para mantenimiento predictivo — demo interactivo

Demo de la Actividad 2 (grupal) del Máster en IA aplicada a Procesos Industriales y Manufactura (UNIR).
`[Nombres del grupo]` · `[Profesor/a]` · `[Asignatura]`

Gemelo digital de una flota de equipos rotativos (datos **NASA C-MAPSS FD001**) que:
1. **Monitoriza** cada equipo ciclo a ciclo: RUL estimado por un LSTM con incertidumbre (MC Dropout) y semáforo de decisión.
2. **Simula** la flota completa (N equipos + taller de capacidad K) con Monte Carlo bajo distintas políticas de mantenimiento.
3. **Optimiza** la política (umbral θ, robustez k, intervalo T) y cuantifica coste, fallos, disponibilidad y vida desperdiciada.
4. **Explica** qué sensores usa el modelo (importancia por permutación).

## Ejecutar en local
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Contenido
| Archivo | Descripción |
|---|---|
| `streamlit_app.py` | Aplicación (5 pestañas) |
| `gemelo.py` | Núcleo del gemelo: políticas y simulador de flota con taller |
| `data/flota_FD001.parquet` | 100 trayectorias run-to-failure con RUL estimado fuera de muestra (CV 5-fold) |
| `data/importancia_permutacion.csv` | Explicabilidad del LSTM |
| `data/resultados_offline.json` | Resultados del estudio completo |

## Supuestos
- **Costes y tiempos de taller son ficticios** (editables en la barra lateral).
- Las estimaciones de RUL están precalculadas (el LSTM no se ejecuta en la nube, para que el demo sea ligero).

## Fuente de datos
Saxena, A., Goebel, K., Simon, D. y Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation*. PHM 2008, IEEE. NASA Prognostics Center of Excellence (datos abiertos).
