"""Acoperirea: ponderea populației la cel mult 400 m de o stație cu interval de
cel mult 20 de minute. TODO (GHID.md, pasul 6). Proiecția stațiilor în metri e
gata: gtfs_io.stops_xy(feed).

Sugestie: scipy.spatial.cKDTree pe coordonatele (x_m, y_m) ale stațiilor bine
deservite, apoi tree.query_ball_point(punctele_populației, r=400).
"""
from __future__ import annotations
import numpy as np
import math
from scipy.spatial import cKDTree

def coverage_share(population_points, stops_ok_xy, radius_m: float = 400.0) -> float:
    """population_points: DataFrame cu x_m, y_m, population. stops_ok_xy: stațiile
    cu interval <= 20 min, cu x_m, y_m. Întoarce ponderea populației acoperite (0..1)."""
    pop = population_points["population"].to_numpy(dtype=float)
    total = pop.sum()
    if total == 0 or len(stops_ok_xy) == 0:
        return 0.0
    tree = cKDTree(stops_ok_xy[["x_m", "y_m"]].to_numpy(dtype=float))
    pts = population_points[["x_m", "y_m"]].to_numpy(dtype=float)
    dist, _ = tree.query(pts, k=1, distance_upper_bound=radius_m)   # inf dacă nu e nicio stație în rază
    return float(pop[np.isfinite(dist)].sum() / total)

def load_coverage_data(cfg: dict):
    """Citeste o singura data datele pentru acoperire"""
    import pandas as pd
    stop_routes = pd.read_csv(cfg["data"]["stop_routes"])
    population = pd.read_csv(cfg["data"]["population"])
    return stop_routes, population


def well_served_stops(stop_routes, headway: dict, max_headway_min: float = 20.0):
    """statiile prin care trece cel putin o linie cu interval <= 20 min.

    headway: {route_id: interval_în_minute} pentru liniile controlate (din sistem, acum).
"""
    h = stop_routes["route_id"].map(headway).fillna(stop_routes["headway_min"])
    ok = stop_routes[h <= max_headway_min + 1e-9]
    return ok.drop_duplicates("stop_id")[["stop_id", "x_m", "y_m"]] # se scot duplicarile despre linii care trec prin acveeasi stattie, adica se ia statia o singura data
    #codu statiei stop_id, si x si y is coordonare

def coverage_now(system, stop_routes, population, ctrl_cfg: dict) -> float:
    """Acoperirea sistemului în starea curentă (0..1). O linie închisă are interval infinit."""
    headway = {}
    for r in system.routes:  # pentru fiecare dintre cele 15 linii
        if r in system.closed:  # linia e inchisa (perturbarea de la pasul 7)
            headway[r] = math.inf  # → interval infinit
        else:
            headway[r] = system.headway_min(r)
    stops = well_served_stops(stop_routes, headway, ctrl_cfg.get("coverage_headway_min", 20))#statii bine deservite
    return coverage_share(population, stops, ctrl_cfg.get("coverage_radius_m", 400))