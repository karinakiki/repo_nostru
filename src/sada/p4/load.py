"""Încărcările pe linie și fereastră (GHID.md, pasul 3).

    capacitate_oferită = curse_în_fereastră × capacitate_vehicul(mod)
    grad_de_încărcare  = pasageri / capacitate_oferită"""

from __future__ import annotations
import pandas as pd

from sada.p4.system import TransitSystem

def load_table(system: TransitSystem, n_windows: int = 8) -> pd.DataFrame:
    rows =[]
    for r in system.routes:
        for w in range(n_windows):
            pax = system.passengers(r, w)
            offered = system.trips[r] * system.capacity[r]
            rows.append(
                {
                    "route_id": r,
                    "line": getattr(system, "short_name", {}).get(r, r),
                    "mode": getattr(system, "mode", {}).get(r, ""),
                    "window": w,
                    "passengers": pax,
                    "trips": system.trips[r],
                    "offered": offered,
                    "load": system.load_factor(r, w)
                }
            )
    return pd.DataFrame(rows)
def summary(table: pd.DataFrame, overload: float = 0.85, underuse:float = 0.3) -> pd.DataFrame:
    """grad de incarcare, clasificare """
    s = (table.groupby(["route_id", "line", "mode"])
         .agg(peak_load=("load", "max"), mean_load=("load", "mean"))
         .reset_index()
         .sort_values(by="mean_load", ascending=False))
    s["status"] = "ok"
    s.loc[s["peak_load"] < underuse, "status"] = "underuse"
    s.loc[s["peak_load"] > overload, "status"] = "overuse"
    return s
def main():
    from sada.config import load_config
    cfg = load_config("config/default.yaml")
    c = cfg["controller"]
    system = TransitSystem.from_files(cfg)
    s = summary(load_table(system), c["overload"], c["underuse"])
    pd.set_option("display.width", 120)
    print(s.round(2).to_string(index = False))
    n_over = (s.status == "overuse").sum()
    n_under = (s.status == "underuse").sum()
    print(f"\nPeste {c['overload']:.0%}: {n_over} linii · sub {c['underuse']:.0%}: {n_under} linii")
    if n_over ==0 or n_under == 0:
        print("Nu are loc relocare")

if __name__ == "__main__":
    main()