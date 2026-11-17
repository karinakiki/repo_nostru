"""Acoperirea: ponderea populației la cel mult 400 m de o stație cu interval de
cel mult 20 de minute. TODO (GHID.md, pasul 6). Proiecția stațiilor în metri e
gata: gtfs_io.stops_xy(feed).

Sugestie: scipy.spatial.cKDTree pe coordonatele (x_m, y_m) ale stațiilor bine
deservite, apoi tree.query_ball_point(punctele_populației, r=400).
"""
from __future__ import annotations
import numpy as np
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