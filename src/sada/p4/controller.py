"""Controllerele pentru frecvență. TODO (GHID.md, pașii 4–5).

Ambele lucrează pe ferestre de 15 minute simulate, primesc un
`sada.p4.system.TransitSystem` și păstrează constant totalul de ore-vehicul
(folosiți system.move_trip, care convertește prin ore-vehicul). Diferă doar în
etapa P (cum calculează noua alocare).
"""
from __future__ import annotations

import numpy as np
from sada.p4.ga_alloc import allocate
from pathlib import Path

from sada.mapek import Controller
from sada.p4.deadhead import deadhead_to

class SimpleRuleController(Controller):
    """P: mută o cursă de pe linia cea mai puțin încărcată pe cea mai încărcată,
    respectând intervalul maxim (config: max_headway_min)."""

    # ---- M: Masurare ----------------------------------------------------
    def __init__(self, config: dict | None = None, log_path: str | Path | None = None,
                 log_every_step: bool = False):
        super().__init__(config, log_path, log_every_step)
        self.window_min = None

    def monitor(self, system, t):
        open_routes = [r for r in system.routes if r not in system.closed]
        return {
            "window": system.window,
            "load": {r: system.load_factor(r) for r in open_routes},
            "trips": {r: system.trips[r] for r in open_routes},
            "headway": {r: system.headway_min(r) for r in open_routes},
            "vehicle_hours": system.used_vehicle_hours(),
        }

    # ---- A: Analiza ce înseamnă măsurătorile ----------------------------------------
    def analyze(self, m, t):
        hi = self.k.config.get("overload", 0.85)
        lo = self.k.config.get("underuse", 0.30)
        over = sorted((r for r, lf in m["load"].items() if lf > hi), key=lambda r: -m["load"][r])
        under = sorted((r for r, lf in m["load"].items() if lf < lo), key=lambda r: m["load"][r])
        return {"over": over, "under": under, "load": m["load"], "trips": m["trips"]}

    # ---- P: ce facem ---------------------------------------------------------
    def min_trips(self, r, a) -> float:
        """Cel mai mic număr de curse care respectă intervalul maxim. Dacă linia
        e deja sub el în S0, nu o coborâm mai jos decât e acum."""
        need = self.window_min / self.k.config.get("max_headway_min", 20)
        return min(need, a["trips"][r])

    def plan(self, a, t):
        if not a["over"] or not a["under"]:
            return None
        dst = a["over"][0]                                   # linia cea mai încărcată
        for src in a["under"]:                               # de la cea mai goală în sus
            room = a["trips"][src] - self.min_trips(src, a)
            n = min(1.0, room)
            if n > 1e-9:
                return {"move": n, "from": src, "to": dst,
                        "load_from": round(a["load"][src], 3), "load_to": round(a["load"][dst], 3)}
        return None                                          # nicio linie nu mai poate ceda curse

    # ---- E: Execute ----------------------------------------------------------
    def execute(self, system, action, t):
        system.move_trip(action["from"], action["to"], action["move"])

    def step(self, system, t):
        self.window_min = system.window_min
        return super().step(system, t)


class GAController(SimpleRuleController):
        """La fel ca SimpleRuleController (M și A sunt aceleași), dar P rulează un
        algoritm genetic care caută alocarea întreagă de curse pe toate liniile
        deodată (ga_alloc.allocate), nu doar o mutare."""

        def __init__(self, config: dict | None = None, log_path: str | Path | None = None,
                     log_every_step: bool = False, rng=None):
            super().__init__(config, log_path, log_every_step)
            self.rng = rng if rng is not None else np.random.default_rng(self.k.config.get("seed"))

        # ---- M: în plus pasageri, costuri, capacitati
        def monitor(self, system, t):
            m = super().monitor(system, t)#se mostenetese de la regula simpla
            open_routes = list(m["load"])
            if "s0_trips" not in self.k.state:  # K: e nev de orarul s0
                self.k.state["s0_trips"] = {r: system.trips[r] for r in system.routes}
            m["pax"] = {r: system.passengers(r) for r in open_routes}
            m["vh_per_trip"] = {r: system.vh_per_trip[r] for r in open_routes}
            m["capacity"] = {r: system.capacity[r] for r in open_routes}
            m["budget_vh"] = system.budget_vh
            m["deadhead_to"] = deadhead_to(system.deadhead_h, open_routes)
            return m

        def analyze(self, m, t):
            a = super().analyze(m, t) #se mostenetese de la regula simpla
            a["m"] = m  # GA mai primeste inclusiv toate masuratorile
            return a

        # ---- P: algoritm genetic
        def plan(self, a, t):
            if not a["over"]:  # daca nu e aglomerare nu se schimba nimic
                return None
            m = a["m"]
            state = {
                "routes": list(m["load"]),
                "trips": m["trips"],
                "s0_trips": self.k.state["s0_trips"],
                "pax": m["pax"],
                "vh_per_trip": m["vh_per_trip"],
                "capacity": m["capacity"],
                "budget_vh": m["budget_vh"],
                "window_min": self.window_min,
                "deadhead_to": m["deadhead_to"],
                "scale": 16,
            }
            new = allocate(state, self.k.config, self.rng)
            changes = {r: round(float(new[r] - m["trips"][r]), 4)
                       for r in new if abs(new[r] - m["trips"][r]) > 1e-9}
            if not changes:
                return None
            return {"allocation": new, "changes": changes}

        # ---- E: Execute
        def execute(self, system, action, t):
            dh = deadhead_to(system.deadhead_h, list(action["allocation"]))
            for r, n in action["allocation"].items():
                system.deadhead_vh += max(0.0, n - system.trips[r]) * dh[r]  # drum în gol pentru cursele adăugate
                system.trips[r] = n
            rest = system.budget_vh - system.used_vehicle_hours() - system.deadhead_vh
            if rest > 1e-9:
                worst = max(action["allocation"], key=lambda r: system.load_factor(r))
                add = rest / (system.vh_per_trip[worst] + dh[worst])
                system.trips[worst] += add
                system.deadhead_vh += add * dh[worst]