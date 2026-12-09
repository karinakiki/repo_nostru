"""Figurile P4 din simulare (GHID.md, pasul 8 — figuri recomandate; M4).
Figuri recomandate: intervalele pe linie în S0 vs. după controller (bare grupate);
 încărcarea pe linie și fereastră ca hartă termică (linii × ferestre), înainte și după;
 o hartă cu stațiile și zonele acoperite.
    Pentru demonstrație: încărcarea liniei afectate de perturbare în timp, cu deciziile controllerului marcate.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from sada.config import load_config
from sada.p4.coverage import load_coverage_data, well_served_stops
from sada.p4.experiments import run_one
from sada.p4.experiments import closure_shares, route_id_of, routes_in_zone, window_of
from sada.p4.system import TransitSystem


VARIANTS = {"orar_fix": ("Orar fix (S0)", "C0"),
            "regula": ("Regula simplă", "C1"),
            "alg_genetic": ("Algoritm genetic", "C2")}
LOAD_CMAP = "RdYlGn_r"
LOAD_VMIN, LOAD_VMAX = 0.0, 1.5
TIMES = ["07:00", "07:15", "07:30", "07:45", "08:00", "08:15", "08:30", "08:45"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def simulate(cfg, scenario_name, variant_name, seed):

    scenario = {**(cfg["scenarios"][scenario_name] or {}), "_cfg": cfg}
    trace = []
    run_one(scenario, cfg["variants"][variant_name], np.random.default_rng(seed), seed, trace=trace)
    return pd.DataFrame(trace)


def line_order(df):

    first = df.drop_duplicates("route").set_index("route")["line"]
    mode_rank = {"TV": 0, "TB": 1, "AB": 2}
    return sorted(first.index, key=lambda r: (mode_rank.get(r.split("_")[1], 9), str(first[r]).zfill(3)))


# ------------------------------------------------------------------ 1. heatmap
def fig_heatmap(traces, scenario_name, out):
    order = line_order(traces["orar_fix"])
    names = traces["orar_fix"].drop_duplicates("route").set_index("route")["line"]

    fig, axes = plt.subplots(1, len(traces), figsize=(4.2 * len(traces) + 1, 6.2), sharey=True)
    for ax, (v, t) in zip(axes, traces.items()):
        grid = t.pivot(index="route", columns="window", values="load").reindex(order).reindex(columns=range(8))
        im = ax.imshow(grid.to_numpy(), cmap=LOAD_CMAP, vmin=LOAD_VMIN, vmax=LOAD_VMAX, aspect="auto")
        for i in range(grid.shape[0]):                       # valorile peste 100% scrise în celulă
            for j in range(grid.shape[1]):
                val = grid.iat[i, j]
                if np.isnan(val):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=9, color="#999999")
                elif val > 1.0:
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7,
                            color="white" if val > 1.3 else "#191919")
        ax.set_title(VARIANTS[v][0], fontsize=11)
        ax.set_xticks(range(8), TIMES, rotation=45)
        ax.set_yticks(range(len(order)), [f"{names[r]}" for r in order])
        ax.tick_params(length=0)
    axes[0].set_ylabel("Linia")
    fig.text(0.5, -0.02, "Valorile peste 1,0 (supraaglomerat) sunt scrise în celulă, inclusiv cele peste capătul scalei (1,5); – = linie închisă.",
             ha="center", fontsize=8.5, color="#666666")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Grad de încărcare (pasageri / locuri)")
    cb.ax.axhline(1.0, color="#191919", lw=1)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5], labels=["0", "0,25", "0,5", "0,75", "1,0", "1,25", "≥ 1,5"])
    fig.suptitle(f"Gradul de încărcare pe linii și ferestre de 15 minute — scenariul {scenario_name}", fontsize=12)
    save(fig, out)


# ------------------------------------------------------------------ 2. intervale
def fig_headways(traces, out, max_headway):
    order = line_order(traces["orar_fix"])
    names = traces["orar_fix"].drop_duplicates("route").set_index("route")["line"]
    x = np.arange(len(order))
    width = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for k, (v, t) in enumerate(traces.items()):
        h = t.groupby("route")["headway"].mean().reindex(order)
        ax.bar(x + (k - 1) * width, h.to_numpy(), width - 0.03, color=VARIANTS[v][1], label=VARIANTS[v][0])
    ax.axhline(max_headway, color="#a8201a", lw=1, ls="--")
    ax.text(len(order) - 0.5, max_headway + 0.4, f"interval maxim admis ({max_headway:g} min)",
            ha="right", va="bottom", fontsize=8.5, color="#a8201a")
    ax.set_xticks(x, [str(names[r]) for r in order])
    ax.set_xlabel("Linia (tramvai · troleibuz · autobuz)")
    ax.set_ylabel("Interval mediu 07:00–09:00 [min]")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title("Cât de des trece fiecare linie: orarul fix față de controllere (scenariul normal)", fontsize=11)
    save(fig, out)


# ------------------------------------------------------------------ 3. inchiderea in timp
def fig_timeline(traces, routes, event_window, event_label, vh_per_trip, budget_vh, title, out):
    """Pentru fiecare linie afectata: incarcarea (sus) si cursele pe fereastra (jos), cu deciziile
    algoritmului genetic marcate; in dreapta, orele-vehicul folosite fata de buget."""
    n = len(routes)
    fig = plt.figure(figsize=(3.3 * n + 3.6, 6.2))
    gs = fig.add_gridspec(2, n + 1, height_ratios=[3, 2], width_ratios=[1] * n + [1.1], hspace=0.12, wspace=0.32)
    names = traces["orar_fix"].drop_duplicates("route").set_index("route")["line"]
    draw_order = ["regula", "alg_genetic", "orar_fix"]          # orarul fix ultimul

    for k, r in enumerate(routes):
        ax_load = fig.add_subplot(gs[0, k])
        ax_trip = fig.add_subplot(gs[1, k], sharex=ax_load)
        for v in draw_order:
            t = traces[v][traces[v].route == r].set_index("window").reindex(range(8))
            style = dict(color=VARIANTS[v][1], lw=2, ls=":" if v == "orar_fix" else "-",
                         zorder=3 if v == "orar_fix" else 2)
            ax_load.plot(range(8), t["load"].to_numpy(), marker="o", ms=3.5, label=VARIANTS[v][0], **style)
            ax_trip.step(range(8), t["trips"].to_numpy() * 4, where="mid", **style)   # curse pe ora, pe sens

        # decizii GA
        ga = traces["alg_genetic"][traces["alg_genetic"].route == r].set_index("window").reindex(range(8))
        delta = ga["trips"].diff() * 4
        for w in range(1, 8):
            d = delta.iloc[w]
            if np.isfinite(d) and abs(d) > 0.05:
                ax_trip.annotate(f"{d:+.1f}", (w, ga["trips"].iloc[w] * 4), xytext=(0, 7 if d > 0 else -11),
                                 textcoords="offset points", ha="center", fontsize=7.5, color=VARIANTS["alg_genetic"][1])
                ax_load.plot(w, ga["load"].iloc[w], marker="^" if d > 0 else "v", ms=8,
                             color=VARIANTS["alg_genetic"][1], zorder=4)

        for ax in (ax_load, ax_trip):
            ax.axvline(event_window - 0.5, color="#191919", lw=1, ls="--")
            ax.grid(axis="y", color="#e5e5e5", lw=0.8)
            ax.set_axisbelow(True)
        ax_load.axhline(1.0, color="#999999", lw=0.8)
        ax_load.set_title(f"Linia {names[r]}", fontsize=11)
        ax_load.tick_params(labelbottom=False)
        ax_trip.set_xticks(range(8), TIMES, rotation=45)
        ax_trip.set_ylim(bottom=0)
        if k == 0:
            ax_load.set_ylabel("Grad de încărcare")
            ax_trip.set_ylabel("Curse pe oră, pe sens")
            ax_load.annotate(event_label, (event_window - 0.45, 0.98), xycoords=("data", "axes fraction"),
                             fontsize=8.5, va="top")

    # buget: orele-vehicul folosite în fiecare fereastra
    ax_b = fig.add_subplot(gs[:, n])
    for v in draw_order:
        t = traces[v]
        used = (t["trips"] * t["route"].map(vh_per_trip)).groupby(t["window"]).sum()
        if "deadhead_vh" in t:
            used = used + t.groupby("window")["deadhead_vh"].first()
        used = used.reindex(range(8))
        ax_b.plot(range(8), used.to_numpy(), marker="o", ms=3.5, lw=2, color=VARIANTS[v][1],
                  ls=":" if v == "orar_fix" else "-", label=VARIANTS[v][0], zorder=3 if v == "orar_fix" else 2)
    ax_b.axhline(budget_vh, color="#a8201a", lw=1, ls="--")
    ax_b.text(0, budget_vh * 1.03, f"buget S0 = {budget_vh:.2f}", color="#a8201a", fontsize=8.5, va="bottom")
    ax_b.axvline(event_window - 0.5, color="#191919", lw=1, ls="--")
    ax_b.set_ylim(0, budget_vh * 1.15)
    ax_b.set_xticks(range(8), TIMES, rotation=45)
    ax_b.set_ylabel("Ore-vehicul folosite pe fereastră, inclusiv in gol (deadhead)")
    ax_b.yaxis.set_label_position("right")
    ax_b.yaxis.tick_right()
    ax_b.spines["right"].set_visible(True)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_title("Bugetul", fontsize=11)
    ax_b.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax_b.legend(frameon=False, loc="lower left", fontsize=8.5)

    fig.suptitle(title, fontsize=12, y=0.99)
    fig.text(0.5, -0.04, "▲▼ = decizie a algoritmului genetic (cursele pe oră adăugate / scoase pe linie, "
             "aplicate din fereastra marcată); linia punctată verticală = începutul perturbării.",
             ha="center", fontsize=8.5, color="#666666")
    save(fig, out)


# ------------------------------------------------------------------ 4. harta acoperirii
def covered_cells(trace, window, stop_routes, population, ctrl_cfg):
    """Ce celule de populatie sunt acoperite, cu intervalele din fereastra data."""
    t = trace[trace.window == window]
    headway = dict(zip(t.route, t.headway))
    for r in trace.route.unique():                           # liniile inchise nu mai apar
        headway.setdefault(r, np.inf)
    stops = well_served_stops(stop_routes, headway, ctrl_cfg.get("coverage_headway_min", 20))
    tree = cKDTree(stops[["x_m", "y_m"]].to_numpy())
    dist, _ = tree.query(population[["x_m", "y_m"]].to_numpy(), k=1)
    return dist <= ctrl_cfg.get("coverage_radius_m", 400), stops

def weak_zone_outlines(path):
    """Contururile zonelor cu acces slab, proiectate în Stereo 70 in km."""
    import json
    from pyproj import Transformer
    to_m = Transformer.from_crs("EPSG:4326", "EPSG:3844", always_xy=True)
    out = []
    for f in json.load(open(path, encoding="utf-8"))["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        rings = []
        for poly in polys:
            lon, lat = np.array(poly[0]).T
            xm, ym = to_m.transform(lon, lat)
            rings.append((np.asarray(xm) / 1000, np.asarray(ym) / 1000))
        out.append((f["properties"]["zone"], rings))
    return out

def fig_coverage(traces, stop_routes, population, ctrl_cfg, out, window=4, weak_zones=None):
    base, _ = covered_cells(traces["orar_fix"], window, stop_routes, population, ctrl_cfg)
    ga, stops = covered_cells(traces["alg_genetic"], window, stop_routes, population, ctrl_cfg)
    pop = population["population"].to_numpy()
    total = pop.sum()
    x, y = population["x_m"].to_numpy() / 1000, population["y_m"].to_numpy() / 1000
    size = 4 + 40 * pop / pop.max()

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    groups = [(~base & ~ga, "#d9d9d9", "neacoperită"),
              (base & ga, "#84b9f3", "acoperită în ambele"),
              (~base & ga, "C2", "câștigată de GA"),
              (base & ~ga, "#a8201a", "pierdută cu GA")]
    for mask, color, label in groups:
        if mask.any():
            ax.scatter(x[mask], y[mask], s=size[mask], c=color, marker="s", lw=0,
                       label=f"{label} ({pop[mask].sum() / total:.1%} din populație)")
    ax.scatter(stops.x_m / 1000, stops.y_m / 1000, s=5, c="#191919", lw=0, label="stație bine deservită (GA)")
    for k, (name, rings) in enumerate(weak_zones or []):
        for xs, ys in rings:
            ax.plot(xs, ys, color="#191919", lw=1.2, ls="--", label="zonă cu acces slab" if k == 0 and xs is rings[0][0] else None)
        xs, ys = max(rings, key=lambda r: len(r[0]))
        ax.text(xs.mean(), ys.mean(), name, fontsize=7.5, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_aspect("equal")
    ax.set_xlabel("x [km, Stereo 70]")
    ax.set_ylabel("y [km, Stereo 70]")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, markerscale=1.5)
    ax.set_title(f"Populația la ≤ 400 m de o stație cu interval ≤ 20 min, la {TIMES[window]}\n"
                 f"orar fix {pop[base].sum() / total:.1%} · algoritm genetic {pop[ga].sum() / total:.1%}",
                 fontsize=11)
    save(fig, out)

def save(fig, out):
    """salveaza PNG  și PDF  LaTeX,."""
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(Path(out).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["experiment"]["base_seed"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stop_routes, population = load_coverage_data(cfg)

    all_traces = {}
    for sc in cfg["scenarios"]:
        all_traces[sc] = {v: simulate(cfg, sc, v, seed) for v in VARIANTS}
        fig_heatmap(all_traces[sc], sc, out / f"p4_heatmap_{sc}.png")
        print("salvat", out / f"p4_heatmap_{sc}.png")

    normal = next(iter(cfg["scenarios"]))
    fig_headways(all_traces[normal], out / "p4_intervale.png", cfg["controller"].get("max_headway_min", 20))
    fig_coverage(all_traces[normal], stop_routes, population, cfg["controller"], out / "p4_acoperire_harta.png", weak_zones = weak_zone_outlines(cfg["data"]["weak_zones"]))
    print("salvat", out / "p4_intervale.png", "și", out / "p4_acoperire_harta.png")

    system = TransitSystem.from_files(cfg)
    for sc, spec in cfg["scenarios"].items():
        spec = spec or {}
        if "line_closure" in spec:
            lc = spec["line_closure"]
            closed = route_id_of(system, lc["route"])
            shares = closure_shares(stop_routes, closed, system.routes)
            routes = sorted(shares, key=shares.get, reverse=True)[:3]
            label = f"linia {lc['route']} se inchide"
            title = f"Inchiderea liniei {lc['route']} la {lc['from'][:5]}: liniile care ii preiau pasagerii"
            ev = window_of(lc["from"])
        elif "demand_increase" in spec:
            di = spec["demand_increase"]
            routes = routes_in_zone(stop_routes, population, di["zone"], system.routes)
            label = f"+{di['factor'] - 1:.0%} cerere"
            title = f"Cererea crește cu {di['factor'] - 1:.0%} în zona {di['zone']} la {di['from'][:5]}"
            ev = window_of(di["from"])
        else:
            continue
        path = out / f"p4_timp_{sc}.png"
        fig_timeline(all_traces[sc], routes, ev, label, system.vh_per_trip, system.budget_vh, title, path)
        print("salvat", path)

if __name__ == "__main__":
    main()