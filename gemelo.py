"""Gemelo digital de una flota de equipos rotativos con mantenimiento basado en condición.

Capas del gemelo
----------------
1. Activo físico      → trayectorias reales run-to-failure de CMAPSS (sensores ciclo a ciclo).
2. Sincronización     → en cada ciclo el gemelo recibe el nuevo dato del equipo.
3. Modelo virtual     → LSTM: RUL estimado (media μ) + incertidumbre (σ, MC Dropout).
4. Decisión           → política de mantenimiento (correctiva, preventiva, predictiva, predictiva-robusta).
5. Simulación         → flota de N posiciones de operación + taller con capacidad K (Monte Carlo).
6. KPIs               → coste por ciclo, fallos, vida útil desperdiciada, disponibilidad.

Todos los costes y tiempos son SUPUESTOS FICTICIOS (CMAPSS no incluye datos económicos).
"""
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

INF = 10 ** 9


@dataclass
class Parametros:
    n_posiciones: int = 20        # equipos operando en paralelo (tamaño de la flota)
    capacidad_taller: int = 2     # equipos que se pueden intervenir a la vez
    horizonte: int = 5000         # ciclos simulados
    replicas: int = 30            # réplicas Monte Carlo
    coste_plan: float = 25_000    # USD — overhaul planificado          (FICTICIO)
    coste_fallo: float = 150_000  # USD — reparación tras fallo en servicio (FICTICIO)
    coste_parada: float = 2_000   # USD por ciclo con la posición sin equipo operando (FICTICIO)
    dur_plan: int = 5             # ciclos de taller — intervención planificada
    dur_fallo: int = 20           # ciclos de taller — reparación tras fallo
    ruido_extra: float = 0.0      # σ adicional en el RUL estimado (what-if: sensores degradados)
    semilla: int = 42


@dataclass
class Politica:
    tipo: str                     # 'correctiva' | 'preventiva' | 'predictiva' | 'robusta' | 'oraculo'
    T: float = INF                # preventiva: edad de intervención (ciclos)
    umbral: float = 0.0           # predictiva: intervenir si RUL estimado ≤ umbral
    k: float = 0.0                # robusta: usa el límite inferior μ − k·σ

    @property
    def nombre(self):
        return {"correctiva": "Correctiva (hasta el fallo)",
                "preventiva": f"Preventiva (cada {int(self.T)} ciclos)",
                "predictiva": f"Predictiva (μ ≤ {self.umbral:g})",
                "robusta": f"Predictiva robusta (μ−{self.k:g}σ ≤ {self.umbral:g})",
                "oraculo": "Oráculo (RUL perfecto)"}[self.tipo]


class Flota:
    """Biblioteca de trayectorias: para cada equipo, μ y σ del RUL estimado en cada ciclo de su vida."""

    def __init__(self, oof: pd.DataFrame):
        self.unidades = []
        for u, d in oof.sort_values(["unit", "cycle"]).groupby("unit"):
            self.unidades.append({"unit": int(u), "vida": int(d.cycle.max()),
                                  "mu": d.mu.values.astype(float), "sd": d.sd.values.astype(float)})
        self.vidas = np.array([e["vida"] for e in self.unidades])

    def ciclo_disparo(self, pol: Politica, ruido=None):
        """Edad (ciclo) en que la política pediría la intervención de cada equipo (INF = nunca)."""
        t = np.full(len(self.unidades), INF, dtype=np.int64)
        for i, e in enumerate(self.unidades):
            if pol.tipo == "correctiva":
                continue
            if pol.tipo == "oraculo":
                t[i] = e["vida"] - 1
            elif pol.tipo == "preventiva":
                t[i] = int(pol.T)
            else:
                mu = e["mu"] if ruido is None else np.clip(e["mu"] + ruido[i][: len(e["mu"])], 0, None)
                est = mu - (pol.k * e["sd"] if pol.tipo == "robusta" else 0)
                idx = np.flatnonzero(est <= pol.umbral)
                if len(idx):
                    t[i] = idx[0] + 1      # ciclo = índice + 1
        return t


def simular(flota: Flota, pol: Politica, p: Parametros, registrar=False):
    """Simulación de eventos discretos (paso = 1 ciclo), vectorizada sobre réplicas × posiciones."""
    rng = np.random.default_rng(p.semilla)
    R, N, H = p.replicas, p.n_posiciones, p.horizonte
    ruido = None
    if p.ruido_extra > 0 and pol.tipo in ("predictiva", "robusta"):
        ruido = [rng.normal(0, p.ruido_extra, e["vida"]) for e in flota.unidades]
    disparo = flota.ciclo_disparo(pol, ruido)
    vidas = flota.vidas
    nE = len(vidas)

    equipo = rng.integers(0, nE, (R, N))
    edad = np.zeros((R, N), dtype=np.int64)
    estado = np.zeros((R, N), dtype=np.int8)       # 0 operando · 1 en taller · 2 averiado esperando taller
    resta = np.zeros((R, N), dtype=np.int64)       # ciclos restantes de taller
    dur_pend = np.zeros((R, N), dtype=np.int64)    # duración del trabajo que espera taller
    k = dict(ciclos_op=np.zeros(R), fallos=np.zeros(R), planificadas=np.zeros(R),
             vida_desp=np.zeros(R), ciclos_parada=np.zeros(R))
    log = [] if registrar else None

    for t in range(H):
        op = estado == 0
        edad[op] += 1
        k["ciclos_op"] += op.sum(1)
        v = vidas[equipo]
        falla = op & (edad >= v)
        pide = op & ~falla & (edad >= disparo[equipo])

        # Fallos: el equipo queda parado y entra en cola de taller (prioridad)
        if falla.any():
            k["fallos"] += falla.sum(1)
            if registrar:
                for r, n in zip(*np.nonzero(falla)):
                    if r == 0: log.append((t, n, "fallo", int(edad[r, n])))
            estado[falla] = 2; dur_pend[falla] = p.dur_fallo

        # Asignación del taller: primero averiados, luego peticiones planificadas
        ocup = (estado == 1).sum(1)
        libre = p.capacidad_taller - ocup
        for r in np.flatnonzero(libre > 0):
            cola = list(np.flatnonzero(estado[r] == 2)) + list(np.flatnonzero(pide[r]))
            for n in cola[: libre[r]]:
                if estado[r, n] == 0:   # planificada
                    k["planificadas"][r] += 1
                    k["vida_desp"][r] += vidas[equipo[r, n]] - edad[r, n]
                    resta[r, n] = p.dur_plan
                    if registrar and r == 0: log.append((t, n, "plan", int(edad[r, n])))
                else:
                    resta[r, n] = dur_pend[r, n]
                estado[r, n] = 1
        # (peticiones planificadas no atendidas: el equipo sigue operando y lo reintenta el próximo ciclo)

        parado = estado != 0
        k["ciclos_parada"] += parado.sum(1)
        taller = estado == 1
        resta[taller] -= 1
        fin = taller & (resta <= 0)
        if fin.any():   # se instala un equipo nuevo/renovado (trayectoria aleatoria de la biblioteca)
            estado[fin] = 0; edad[fin] = 0
            equipo[fin] = rng.integers(0, nE, fin.sum())

    coste = (k["fallos"] * p.coste_fallo + k["planificadas"] * p.coste_plan
             + k["ciclos_parada"] * p.coste_parada)
    res = pd.DataFrame({
        "coste_por_ciclo": coste / k["ciclos_op"],
        "fallos_por_1000": k["fallos"] / k["ciclos_op"] * 1000,
        "planificadas_por_1000": k["planificadas"] / k["ciclos_op"] * 1000,
        "vida_desp_media": np.where(k["planificadas"] > 0, k["vida_desp"] / np.maximum(k["planificadas"], 1), 0),
        "disponibilidad_%": k["ciclos_op"] / (N * H) * 100,
        "vida_util_media": k["ciclos_op"] / np.maximum(k["fallos"] + k["planificadas"], 1),
        "coste_total_MUSD": coste / 1e6,
    })
    return (res, log) if registrar else res


def resumir(res: pd.DataFrame, nombre: str):
    """Media e IC95 % (t de Student aprox. 1,96·s/√R) de cada KPI."""
    m, s = res.mean(), res.std(ddof=1) / np.sqrt(len(res))
    fila = {"politica": nombre}
    for c in res.columns:
        fila[c] = m[c]; fila[c + "_ic"] = 1.96 * s[c]
    return fila
