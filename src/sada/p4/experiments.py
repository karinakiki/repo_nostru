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