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
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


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
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 3. inchiderea in timp
def fig_closure(traces, routes, closed_window, out):
    fig, axes = plt.subplots(1, len(routes), figsize=(4 * len(routes), 3.6), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), routes):
        for v in ["regula", "alg_genetic", "orar_fix"]:      # orarul fix ultimul
            t = traces[v]
            s = t[t.route == r].set_index("window")["load"].reindex(range(8))
            ax.plot(range(8), s.to_numpy(), marker="o", ms=4, lw=2, color=VARIANTS[v][1], label=VARIANTS[v][0],
                    ls=":" if v == "orar_fix" else "-", zorder=3 if v == "orar_fix" else 2)
        ax.axvline(closed_window - 0.5, color="#191919", lw=1, ls=":")
        ax.axhline(1.0, color="#999999", lw=0.8)
        name = traces["orar_fix"].loc[traces["orar_fix"].route == r, "line"].iloc[0]
        ax.set_title(f"Linia {name}", fontsize=11)
        ax.set_xticks(range(8), TIMES, rotation=45)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel("Grad de încărcare")
    np.atleast_1d(axes)[0].text(closed_window - 0.4, ax.get_ylim()[1] * 0.97, "linia 9 se închide",
                                fontsize=8.5, va="top")
    np.atleast_1d(axes)[-1].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle("Liniile care preiau pasagerii tramvaiului 9 după închidere", fontsize=12, y=1.04)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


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


def fig_coverage(traces, stop_routes, population, ctrl_cfg, out, window=4):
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
    ax.set_aspect("equal")
    ax.set_xlabel("x [km, Stereo 70]")
    ax.set_ylabel("y [km, Stereo 70]")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5, markerscale=1.5)
    ax.set_title(f"Populația la ≤ 400 m de o stație cu interval ≤ 20 min, la {TIMES[window]}\n"
                 f"orar fix {pop[base].sum() / total:.1%} · algoritm genetic {pop[ga].sum() / total:.1%}",
                 fontsize=11)
    fig.savefig(out, dpi=200, bbox_inches="tight")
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
    fig_coverage(all_traces[normal], stop_routes, population, cfg["controller"], out / "p4_acoperire_harta.png")
    print("salvat", out / "p4_intervale.png", "și", out / "p4_acoperire_harta.png")

    for sc, spec in cfg["scenarios"].items():               # figura pentru inchiderea unei linii
        lc = (spec or {}).get("line_closure")
        if not lc:
            continue
        from sada.p4.experiments import closure_shares, route_id_of, window_of
        from sada.p4.system import TransitSystem
        system = TransitSystem.from_files(cfg)
        closed = route_id_of(system, lc["route"])
        shares = closure_shares(stop_routes, closed, system.routes)
        targets = sorted(shares, key=shares.get, reverse=True)[:3]
        fig_closure(all_traces[sc], targets, window_of(lc["from"]), out / "p4_inchidere_timp.png")
        print("salvat", out / "p4_inchidere_timp.png")
        break


if __name__ == "__main__":
    main()