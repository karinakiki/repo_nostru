from __future__ import annotations

from functools import lru_cache

import numpy as np

from .baseline import trips_in_window
from .gtfs_io import active_service_ids, load_feed, stops_xy


@lru_cache(maxsize=4)
def _matrix(gtfs_dir: str, date: str, t0: str, t1: str, routes: tuple,
            speed_kmh: float, detour: float) -> dict:
    feed = load_feed(gtfs_dir)
    trips = trips_in_window(feed, active_service_ids(feed, date), t0, t1, route_ids=list(routes))
    xy = stops_xy(feed).set_index("stop_id")[["x_m", "y_m"]]

    ends = {}                                   # linie -> coordonatele capetelor ei
    for r, g in trips.groupby("route_id"):
        ids = set(g["first_stop"]) | set(g["last_stop"])
        ends[r] = xy.loc[sorted(ids & set(xy.index))].to_numpy()

    out = {} #distanta
    for src in routes:
        for dst in routes:
            if src == dst or src not in ends or dst not in ends:
                continue
            d = np.sqrt(((ends[src][:, None, :] - ends[dst][None, :, :]) ** 2).sum(axis=2)).min()
            out[(src, dst)] = d * detour / 1000 / speed_kmh        # ore
    return out


def deadhead_matrix(cfg: dict, routes) -> dict:
    """{(src, dst): ore de drum in gol pentru un vehicul mutat de pe src pe dst}.
    Dezactivat daca controller.deadhead.enabled e false."""
    d = (cfg.get("controller", {}) or {}).get("deadhead") or {}
    if not d.get("enabled", False):
        return {}
    g = cfg["gtfs"]
    return _matrix(g["dir"], g["date"], g["window"][0], g["window"][1], tuple(sorted(routes)),
                   float(d.get("speed_kmh", 20)), float(d.get("detour", 1.3)))


def deadhead_to(matrix: dict, routes) -> dict:
    """Alg genetic va sti timpul mediu pentru fiecare linie de a ajunge de la punctul de pornire până la destinație."""
    out = {}
    for dst in routes:
        vals = [h for (s, d), h in matrix.items() if d == dst and s in routes]
        out[dst] = float(np.mean(vals)) if vals else 0.0
    return out