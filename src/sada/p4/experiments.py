"""O rulare a experimentului principal, apelată de scripts/run_all.py. TODO (GHID.md, pasul 8).

Schița:
    cfg = scenario["_cfg"]
    s0 = pd.read_csv(cfg["data"]["s0"])           # din scripts/baseline_s0.py
    loads = pd.read_csv(cfg["data"]["loads"])      # încărcările din pachet
    system = starea: curse pe linie, capacități, încărcări pe ferestre de 15 min
    perturbări după scenario: line_closure, demand_increase
    ctrl = după variant["controller"]: fixed (S0) / rule / ga
    pentru fiecare fereastră de 15 min între 07:00 și 09:00: aplică perturbările active,
        ctrl.step(system, t), calculează metricile ferestrei
    return {"overcrowded_trip_pct": ..., "mean_wait_min": ...,
            "vehicle_hours": ..., "coverage_pct": ...}
"""
from __future__ import annotations


import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from sada.p4 import deadhead
from sada.p4.baseline import headways
from sada.p4.system import TransitSystem
from sada.p4.controller import SimpleRuleController, GAController
from sada.p4.coverage import load_coverage_data, coverage_now

def route_id_of(system, name: str) -> str:
    """numele liniei este preluat prescurtat, adica 9 pentru tramvai si este transformat in denumire completa"""
    if name in system.routes:
        return name
    by_name = {str(v).lower(): r for r, v in getattr(system, "short_name", {}).items()}
    return by_name[str(name).lower()]

def stop_zones(stop_routes: pd.DataFrame, population: pd.DataFrame, max_dist_m: float = 150.0) -> pd.Series:
    """Zona fiecărui rând din stop_routes (sau None dacă stația nu e lângă nicio celulă)."""
    cells = population.dropna(subset=["zone"]) #populatie_grile.csv se scoate ce este null zone_min_pop: 1500, cartierele mai mici se ignoră default.yaml
    puncte_patrate = cells[["x_m", "y_m"]].to_numpy()  # coordonatele patratelor
    puncte_statii = stop_routes[["x_m", "y_m"]].to_numpy()  # coordonatele statiilopr

    tree = cKDTree(puncte_patrate)  # arbore de cautare
    dist, idx = tree.query(puncte_statii, k=1)  # pentru fiecare stație: cel mai apropiat pătrat
    #idx este indexul patratului si dist e distanta de la statie

    all_zones = cells["zone"].to_numpy()  # ["Ronaț", "Ronaț", "Cetate", "Cetate"]
    idx_s = np.minimum(idx, len(cells) - 1)  # [0, 3, 3]

    found_zone = all_zones[idx_s]  # ["Ronaț", "Cetate", "Cetate"]
    zones = np.where(dist <= max_dist_m, found_zone, None)
    return pd.Series(zones, index=stop_routes.index)


def routes_in_zone(stop_routes, population, zone: str, routes) -> list:
    """Liniile controlate care au cel putin o statie în zona."""
    z = stop_zones(stop_routes, population)
    return sorted(set(stop_routes[(z == zone) & stop_routes.route_id.isin(routes)].route_id))

def window_of(time_str: str, start: str = "07:00:00", window_min: int = 15) -> int:
    """'07:30:00' -> 2."""
    minutes = (pd.Timedelta(time_str) - pd.Timedelta(start)).total_seconds() / 60
    return int(minutes // window_min)

def closure_shares(stop_routes, closed: str, routes) -> dict:
    """ce facem cand se inchide o linie, unde merg pasagerii"""
    stops = lambda r: set(stop_routes.loc[stop_routes.route_id == r, "stop_id"])
    mine = stops(closed)
    common = {r: len(mine & stops(r)) for r in routes if r != closed}
    common = {r: n for r, n in common.items() if n > 0}
    total = sum(common.values())
    return {r: n / total for r, n in common.items()} if total else {}

def apply_perturbations(system, scenario: dict, w: int, stop_routes, population,
                        n_windows: int = 8, start: str = "07:00:00") -> list:
    """se aplica perturbarile care incep in fereastra w"""
    events = []

    lc = scenario.get("line_closure")#scenariu de inchidere linie
    if lc and window_of(lc["from"], start, system.window_min) == w: #startul de inchidere a liniei, daca 7.30, w este 2
        r = route_id_of(system, lc["route"]) #se ia ruta completa
        shares = closure_shares(stop_routes, r, system.routes) #redistribuirea pasagerilor
        for ww in range(w, n_windows):
            pax = system.demand.get((r, ww), 0.0) #se verifica cati pasageri are linia
            for dst, s in shares.items(): #pentru fiecare destinatie, cu pondere s, se adauga pasageri pe o linie
                system.demand[(dst, ww)] = system.demand.get((dst, ww), 0.0) + s * pax
            system.demand[(r, ww)] = 0.0 #linia afectata are 0 pasageri acum
        system.close_route(r, release_vehicles=lc.get("release_vehicles", True))#linia se inchide si vehiculele sunt eliberate
        events.append({"closed": r, "passengers_to": {k: round(v, 3) for k, v in shares.items()}})

    di = scenario.get("demand_increase") # creste cererea
    if di and window_of(di["from"], start, system.window_min) == w: #fereastra in care are loc perturbarea
        hit = routes_in_zone(stop_routes, population, di["zone"], system.routes)#liniile care au cel putin o statie in zona
        for r in hit:
            system.demand_factor[r] = system.demand_factor.get(r, 1.0) * di["factor"] # factorul de cerere este de 1.2, adica acel 20%
        events.append({"demand_x": di["factor"], "zone": di["zone"], "routes": hit})

    return events

def run_one(scenario: dict, variant: dict, rng, seed: int, trace:list|None = None) -> dict:
    cfg = scenario["_cfg"]
    ctrl_cfg = cfg["controller"]
    n_windows = 8

    system = TransitSystem.from_files(cfg)
    if cfg["experiment"].get("demand_noise") == "poisson":
        demand_rng = np.random.default_rng(seed=seed)
        for key, mean in system.demand.items(): # ("R_AB_13", 0): 117.4 in paranteza este linia cu fereasta, mean este medie de pasageri IN CEA MAI AGLOMERATA SECTIUNE'

            system.demand[key] = float(demand_rng.poisson(mean))
    stop_routes, population =  load_coverage_data(cfg)


    #aici este definit tipul de controller
    kind = variant["controller"]
    if kind == "fixed":
        ctrl = None
    elif kind == "rule":
        ctrl = SimpleRuleController(ctrl_cfg)
    elif kind == "ga":
        ctrl = GAController(ctrl_cfg, rng=rng)
    else:
        raise ValueError("Unknown controller type")
    trips_total = 0.0
    trips_over = 0.0
    wait_x_pax = 0.0
    pax_total = 0.0
    vh_total = 0.0
    coverages = []

    for w in range(n_windows):
        system.window = w
        apply_perturbations(system, scenario, w, stop_routes, population)
        dh_now = system.deadhead_vh
        system.deadhead_vh = 0

        for r in system.routes:
            if r in system.closed:
                continue
            pax = system.passengers(r)
            trips = system.trips[r]
            load = system.load_factor(r)
            trips_total += trips
            if load > 1:
                trips_over += trips
            wait_x_pax += pax * system.headway_min(r) / 2
            pax_total += pax
            if trace is not None:
                trace.append({"window":w, "route":r, "line": system.short_name.get(r, r),
                              "pax": pax,
                              "trips": trips,
                              "load": load,
                              "headway": system.headway_min(r),
                              "deadheah_vh":dh_now,
                              })
        vh_total += system.used_vehicle_hours()
        vh_total+=dh_now
        coverages.append(coverage_now(system, stop_routes, population, ctrl_cfg))

        if ctrl is not None:
            ctrl.step(system, w)

    return {
            "overcrowded_trip_pct": trips_over / max(trips_total, 1e-9) * 100,
        "mean_wait_min": wait_x_pax / max(pax_total,1e-9),
        "vehicle_hours": vh_total,
        "coverage_pct": np.mean(coverages) * 100,
        }
