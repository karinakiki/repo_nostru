"""Alocarea curselor pe linii cu un algoritm genetic. TODO (GHID.md, pasul 5).

Individ: vector întreg, numărul de curse pe fiecare linie în fereastra următoare.
Constrângere: Σ curse_i × ore_vehicul_per_cursă_i ≤ totalul din S0 (flota).
Fitness: de exemplu, −(penalizare_mare × pasageri în curse supraaglomerate
         + timpul mediu de așteptare ponderat cu pasagerii).
Reparare: dacă depășește bugetul, scădeți curse de pe liniile cu cel mai mic câștig.
Limite: cel puțin atâtea curse cât să nu depășiți max_headway_min pe nicio linie.
"""
from __future__ import annotations

import numpy as np


"""individ este acel vector cu nr de curse pentru fiecare linie, adica orar"""
DEFAULTS = {
    "pop_size": 50,
    "generations": 80,
    "tournament": 3,
    "p_crossover": 0.9,
    "p_mutation": 0.3,
    "elite": 2,
    "penalty": 100.0,
    "max_factor": 3.0,
}


# ------------------------------------------------------------------ evaluare
def fitness(X: np.ndarray, st: dict, p: dict) -> np.ndarray:
    """Fitness pentru o populație întreagă X (rânduri = indivizi, coloane = linii).
    Mai mare = mai bun (de aceea minusul)."""
    trips = X / st["scale"] #din gene in curse
    offered = trips * st["cap"] #cate locurri oefra linua
    excess = np.maximum(0.0, st["pax"] - offered).sum(axis=1)#cati omanei nu incap
    with np.errstate(divide="ignore"):#seignora imprtirea la 0
        headway = np.where(trips > 0, st["window_min"] / trips, np.inf)#se  calculeaza intervalul in care vine autovehicolul
    wait = (st["pax"] * headway / 2).sum(axis=1) / max(st["pax"].sum(), 1e-9)##timp mediou de asteptare
    return -(p["penalty"] * excess + wait)



def cost_total(x: np.ndarray, st: dict) -> float:
    """Ore-vehicul pe trasee + drumul in gol al curselor adaugate fata de orarul de acum."""
    added = np.maximum(0, x - st["x_now"]) / st["scale"]
    return cost(x, st) + float((added * st["dh"]).sum())

def cost(x: np.ndarray, st: dict) -> float:
    """Ore-vehicul consumate de un individ intr-o fereastra."""
    return float((x / st["scale"] * st["vh"]).sum())


#  reparare
def repair(x: np.ndarray, st: dict, p: dict) -> np.ndarray:
    """Aduce individul în limite și în buget: scade cate o cursa de pe linia
    unde pierderea de fitness pe oră-vehicul economisită e cea mai mică."""
    x = np.clip(x, st["lo"], st["hi"])#vectorul de gene este incadrat in interval
    while cost_total(x, st) > st["budget"] + 1e-9: #se verfica care orare sunt peste buget
        can = np.where(x > st["lo"])[0] #daca este peste minim atunmic se poate taia doar
        if can.size == 0:
            break
        base = fitness(x[None, :], st, p)[0]#se da nota la orarul care este rezultat
        cand = np.repeat(x[None, :], can.size, axis=0)#cate linii pot fi taiate
        cand[np.arange(can.size), can] -= 1 # se face copie si aici se va taia o linie
        loss = (base - fitness(cand, st, p)) / (st["vh"][can] / st["scale"])#care este pierderea pentru fiecare ora castigata
        x[can[np.argmin(loss)]] -= 1 #pentru valorile cu loss mkinim se gface taierea pe bune
    return x


# operatori
def tournament(pop, fit, k, rng):
    idx = rng.integers(0, len(pop), size=k)
    return pop[idx[np.argmax(fit[idx])]]


def uniform_crossover(a, b, rng):
    mask = rng.random(a.size) < 0.5
    return np.where(mask, a, b), np.where(mask, b, a)


def move_mutation(x, st, rng):
    """Muta 1-3 curse de pe o linie pe alta (păstrează aproximativ bugetul)."""
    x = x.copy()
    for _ in range(rng.integers(1, 4)): #se muyta 1 2 3 sau 3 curse aleator intr-o copie
        src = rng.choice(np.where(x > st["lo"])[0]) if (x > st["lo"]).any() else None
        dst = rng.choice(np.where(x < st["hi"])[0]) if (x < st["hi"]).any() else None
        if src is None or dst is None or src == dst:
            continue
        x[src] -= 1
        x[dst] += 1
    return x


# ------------------------------------------------------------------ algoritmul
def allocate(state: dict, cfg: dict, rng) -> dict: #controller GA
    """Întoarce {route_id: curse_pe_sens_pe_fereastră} pentru fereastra următoare.

    state: routes, trips (acum), s0_trips, pax (pasageri observați), vh_per_trip,
           capacity, budget_vh, window_min, scale
    cfg:   controller-ul din config; parametrii GA în cfg["ga"] (altfel DEFAULTS)
    """
    p = {**DEFAULTS, **(cfg.get("ga") or {})} #acestea sunt defapt "setari" pentru alg, sau suprasciere
    routes = list(state["routes"])
    arr = lambda d: np.array([float(d[r]) for r in routes])
    scale = state["scale"]
    min_trips = state["window_min"] / cfg.get("max_headway_min", 20)

    st = {
        "scale": scale,
        "window_min": state["window_min"],
        "pax": arr(state["pax"]),
        "cap": arr(state["capacity"]),
        "vh": arr(state["vh_per_trip"]),
        "budget": float(state["budget_vh"]),
        "dh": arr(state.get("deadhead_to") or {r: 0.0 for r in routes}),#deadhead
    }
    s0 = arr(state["s0_trips"]) * scale
    st["lo"] = np.ceil(np.minimum(min_trips * scale, s0) - 1e-9).astype(int)
    spare = st["budget"] - cost(st["lo"], st)
    by_budget = st["lo"] + np.floor(spare / (st["vh"] / scale) + 1e-9)
    st["hi"] = np.maximum(st["lo"], np.minimum(np.floor(p["max_factor"] * s0), by_budget)).astype(int)

    st["x_now"] = np.rint(arr(state["trips"]) * scale).astype(int)  # orarul de acum, în gene
    x0 = repair(st["x_now"].copy(), st, p)
    pop = [x0] + [repair(move_mutation(x0, st, rng), st, p) for _ in range(p["pop_size"] - 1)]
    pop = np.array(pop)
    fit = fitness(pop, st, p)

    for _ in range(p["generations"]): ##se repetya de 80 de pori
        order = np.argsort(-fit) #sortare de la cel mai bun la cel mai slab
        children = [pop[i].copy() for i in order[:p["elite"]]]
        while len(children) < p["pop_size"]:
            a = tournament(pop, fit, p["tournament"], rng)
            b = tournament(pop, fit, p["tournament"], rng)
            if rng.random() < p["p_crossover"]:
                a, b = uniform_crossover(a, b, rng)
            for c in (a, b):
                if rng.random() < p["p_mutation"]:
                    c = move_mutation(c, st, rng)
                children.append(repair(c.copy(), st, p))
        pop = np.array(children[:p["pop_size"]])
        fit = fitness(pop, st, p)

    best = pop[np.argmax(fit)]
    return {r: float(best[i]) / scale for i, r in enumerate(routes)}