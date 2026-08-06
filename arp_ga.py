"""
arp_ga.py  |  Genetic Algorithm baseline for the ARP  (DEAP)
============================================================
Giant tour + Split, in the Prins (2004) tradition and in the same shape as the
MCVRP GA -- but the Split is rewritten, because the MCVRP one decodes against
distance alone and this problem's objective is

    cost = dist + lam * U + mu * dead              (arp_env.cost, mu -> lam)

A distance-only decoder cannot express either of the last two terms, so porting
it directly would optimise the wrong function and then be scored on this one.

The Split DP here is over (position, routes used) with two transitions:

    drop      V[i+1][k]   <- V[i][k] + lam                 (abandon patient i)
    open      V[i+L][k+1] <- V[i][k] + dur + mu * dead(L)  (a route of L <= cap)

terminating at min over k <= m of V[n][k]. So the chromosome is a plain
permutation and the decoder decides, optimally for that permutation, who is
abandoned, where the routes are cut, and how many vehicles are used. Route
duration comes from prefix sums (O(1) per block) and the death count from a
handful of vectorised comparisons, which is what makes the decoder cheap enough
for a real population.

FULL_SERVICE = True removes the drop transition; the decoder then must cover
everyone with <= m routes, so this row is the GA companion to
arp_ortools_full.py. FULL_SERVICE = False is the companion to
arp_ortools.solve_arp. At mu = lam the second one reproduces hard behaviour on
its own: fetching a doomed patient costs the same lam as abandoning him and
burns the distance too, so the decoder abandons.

Units: arp_data's normalised frame throughout, coords in [0,1]^2, f = 1,
distance IS time. Nothing is solved at one scale and scored at another.

Requires:  pip install deap

Run:  python arp_ga.py           (everything in the EDIT THIS block)
Writes arp_eval.py's JSON schema, so arp_compare.py reads it unchanged.
"""
import itertools
import json
import math
import os
import random
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from deap import base, creator, tools

from arp_data import load_test_set

# ======================================== EDIT THIS
TEST    = "./data/test_n50_1000.pt"
BUDGET  = 60.0                 # seconds per instance
N_INST  = 128
JOBS    = 8                    # parallel instances; 1 = serial
OUT     = "./result/n50/ga_128.json"
METHOD  = None                 # None -> "GA {BUDGET}s" / "GA full-service {BUDGET}s"

FULL_SERVICE = False           # True forbids abandonment (needs m*cap >= n)
MU           = None            # dead-in-transit penalty; None -> lam
SEED         = 20250           # per-instance seed is SEED + instance index

# --- GA knobs ----------------------------------------------------------
POP        = 100
CXPB       = 0.85              # ordered crossover (OX)
MUTPB      = 0.25
INDPB      = 0.10              # per-gene shuffle probability inside a mutation
TOURN      = 3
ELITE      = 5                 # individuals carried over untouched
NN_FRAC    = 0.5               # fraction of the initial population seeded by a
                               # randomised nearest-neighbour tour (the rest random)
NN_K       = 3                 # randomised-NN candidate width
LS_PROB    = 0.25              # per generation, run local search on the elite
LS_ELITE   = 3                 # how many elite individuals get it
LS_WINDOW  = 12                # 2-opt segment window on the giant tour
LS_ROUNDS  = 2

# --- reporting knobs ---------------------------------------------------
SOFT_TAG       = False         # regime group arp_compare.py files it under
WRITE_DEAD_KEY = True          # arp_compare.py:103 does stack(..., "dead")
BRUTE_MAX      = 6             # exact final route ordering up to this size
# ==================================================

TOL = 1e-9

if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMin)


# ---------------------------------------------------------------------------
class ARPInstance:
    """Distance matrix, survival times, and the Split decoder."""

    def __init__(self, coords, rho, m, cap, lam, mu, full_service):
        self.coords = coords
        self.rho = rho
        self.n = len(coords) - 1
        self.m = m
        self.cap = cap
        self.lam = lam
        self.mu = mu
        self.full = full_service
        self.D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        self.d0 = self.D[0]
        if full_service and m * cap < self.n:
            raise ValueError(f"FULL_SERVICE needs m*cap >= n ({m}*{cap} < {self.n})")

    # ---- block costs: duration + mu * deaths, for every (start, length) ----
    # NOTE: chromosomes are 0-based (genes 0..n-1) because DEAP's cxOrdered
    # indexes a hole-list by gene value; patient id is gene + 1.
    def _blocks(self, tour):
        n, cap, D, rho = self.n, self.cap, self.D, self.rho
        t = np.asarray(tour, dtype=np.int64) + 1
        d0 = self.d0[t]                                  # depot <-> each patient
        step = np.zeros(n)
        if n > 1:
            step[:-1] = D[t[:-1], t[1:]]                 # consecutive along the tour
        P = np.concatenate([[0.0], np.cumsum(step[:-1])])  # P[k] = sum of first k steps
        rt = rho[t]
        C = np.full((n, cap), np.inf)
        for L in range(1, cap + 1):
            hi = n - L + 1
            if hi <= 0:
                break
            idx = np.arange(hi)
            dur = d0[idx] + (P[idx + L - 1] - P[idx]) + d0[idx + L - 1]
            dead = np.zeros(hi)
            for s in range(L):
                dead += (rt[idx + s] < dur - TOL)
            C[:hi, L - 1] = dur + self.mu * dead
        return C

    # ---- Split DP over (position, routes used) -----------------------------
    def split(self, tour):
        n, m, cap, lam = self.n, self.m, self.cap, self.lam
        C = self._blocks(tour)
        INF = math.inf
        V = [[INF] * (m + 1) for _ in range(n + 1)]
        B = [[None] * (m + 1) for _ in range(n + 1)]
        V[0][0] = 0.0
        for i in range(n):
            Vi = V[i]
            Ci = C[i]
            for k in range(m + 1):
                base = Vi[k]
                if base == INF:
                    continue
                if not self.full:                          # abandon patient i
                    c = base + lam
                    if c < V[i + 1][k]:
                        V[i + 1][k] = c
                        B[i + 1][k] = (i, k, 0)
                if k < m:                                  # open a route of L
                    for L in range(1, min(cap, n - i) + 1):
                        c = base + Ci[L - 1]
                        if c < V[i + L][k + 1]:
                            V[i + L][k + 1] = c
                            B[i + L][k + 1] = (i, k, L)
        kb, vb = -1, INF
        for k in range(m + 1):
            if V[n][k] < vb:
                kb, vb = k, V[n][k]
        return vb, kb, B

    def fitness(self, tour):
        return (self.split(tour)[0],)

    def decode(self, tour):
        """Returns (routes, dropped) for the best split of this permutation."""
        _, k, B = self.split(tour)
        routes, dropped = [], []
        i = self.n
        while i > 0:
            pi, pk, L = B[i][k]
            if L == 0:
                dropped.append(int(tour[pi]) + 1)
            else:
                routes.append([int(x) + 1 for x in tour[pi:i]])
            i, k = pi, pk
        routes.reverse()
        dropped.reverse()
        return routes, dropped

    # ---- exact re-ordering of a finished route (cap is small) --------------
    def best_order(self, route):
        k = len(route)
        if k <= 1:
            return list(route)
        D = self.D
        if k <= BRUTE_MAX:
            best_p, best_d = None, math.inf
            # Only the REVERSAL symmetry may be quotiented out. Pinning
            # route[0] to the first stop forbids every tour that visits it in
            # the middle and overestimates duration on ~40% of 4-patient routes.
            for p in itertools.permutations(route):
                if p[0] > p[-1]:
                    continue
                d = D[0, p[0]] + D[p[-1], 0]
                for i in range(k - 1):
                    d += D[p[i], p[i + 1]]
                if d < best_d:
                    best_p, best_d = p, d
            return list(best_p)
        p = list(route)

        def dur(x):
            q = [0] + list(x) + [0]
            return sum(D[q[i], q[i + 1]] for i in range(len(q) - 1))

        best_d = dur(p)
        for _ in range(30):
            improved = False
            for i in range(k):
                for j in range(i + 1, k):
                    c = p[:i] + p[i:j + 1][::-1] + p[j + 1:]
                    d = dur(c)
                    if d < best_d - 1e-12:
                        p, best_d, improved = c, d, True
            if not improved:
                break
        return p


# ---------------------------------------------------------------------------
def randomized_nn(inst, rng, k=NN_K):
    """Returns a 0-based gene sequence (patient id = gene + 1)."""
    left = list(range(1, inst.n + 1))
    tour, cur = [], 0
    while left:
        left.sort(key=lambda x: inst.D[cur, x])
        pick = rng.choice(left[:min(k, len(left))])
        tour.append(pick - 1)
        left.remove(pick)
        cur = pick
    return tour


def local_search(inst, tour, deadline, window=LS_WINDOW, rounds=LS_ROUNDS):
    """Windowed 2-opt on the giant tour, evaluated through the Split decoder."""
    best = list(tour)
    best_f = inst.split(best)[0]
    n = len(best)
    for _ in range(rounds):
        improved = False
        for i in range(n - 1):
            if time.time() > deadline:
                return best, best_f
            for j in range(i + 2, min(i + window, n)):
                cand = best[:i] + best[i:j][::-1] + best[j:]
                f = inst.split(cand)[0]
                if f < best_f - 1e-12:
                    best, best_f, improved = cand, f, True
                    break
            if improved:
                break
        if not improved:
            break
    return best, best_f


def run_ga(coords, rho, m, cap, lam, mu, budget, seed):
    inst = ARPInstance(coords, rho, m, cap, lam, mu, FULL_SERVICE)
    rng = random.Random(seed)
    np.random.seed(seed % (2 ** 31))

    toolbox = base.Toolbox()
    toolbox.register("mate", tools.cxOrdered)
    toolbox.register("mutate", tools.mutShuffleIndexes, indpb=INDPB)
    toolbox.register("select", tools.selTournament, tournsize=TOURN)

    pop = []
    for i in range(POP):
        if i < int(NN_FRAC * POP):
            t = randomized_nn(inst, rng)
        else:
            t = list(range(inst.n))
            rng.shuffle(t)
        pop.append(creator.Individual(t))
    for ind in pop:
        ind.fitness.values = inst.fitness(ind)

    best_ind = tools.selBest(pop, 1)[0]
    best_f = best_ind.fitness.values[0]
    best_tour = list(best_ind)

    t0 = time.time()
    deadline = t0 + budget
    gen = 0
    while time.time() < deadline:
        gen += 1
        elite = [toolbox.clone(x) for x in tools.selBest(pop, ELITE)]

        offspring = [toolbox.clone(x) for x in toolbox.select(pop, POP - ELITE)]
        for a, b in zip(offspring[::2], offspring[1::2]):
            if rng.random() < CXPB:
                toolbox.mate(a, b)
                del a.fitness.values
                del b.fitness.values
        for ind in offspring:
            if rng.random() < MUTPB:
                toolbox.mutate(ind)
                del ind.fitness.values

        if rng.random() < LS_PROB:
            for ind in elite[:LS_ELITE]:
                if time.time() > deadline:
                    break
                t, f = local_search(inst, list(ind), deadline)
                ind[:] = t
                ind.fitness.values = (f,)

        for ind in offspring:
            if not ind.fitness.valid:
                ind.fitness.values = inst.fitness(ind)

        pop = elite + offspring
        cur = tools.selBest(pop, 1)[0]
        if cur.fitness.values[0] < best_f - 1e-12:
            best_f = cur.fitness.values[0]
            best_tour = list(cur)

    routes, dropped = inst.decode(best_tour)
    routes = [inst.best_order(r) for r in routes]   # free improvement, never worse
    return routes, dropped, gen


# ---------------------------------------------------------------------------
def audit(coords, rho, routes, pool, m, cap, n, tol=TOL):
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    out = {"err": None, "collected": 0, "unserved": 0, "dist": 0.0,
           "late_delivery": 0}
    if len(routes) > m:
        out["err"] = f"too many routes ({len(routes)} > {m})"
        return out
    seen = set()
    for r in routes:
        if len(r) > cap:
            out["err"] = f"capacity exceeded ({len(r)} > {cap})"
            return out
        if seen & set(r):
            out["err"] = "patient collected twice"
            return out
        seen |= set(r)
        p = [0] + list(r) + [0]
        dur = float(sum(D[p[i], p[i + 1]] for i in range(len(p) - 1)))
        out["dist"] += dur
        out["late_delivery"] += sum(1 for j in r if dur > rho[j] + tol)
    if seen & set(pool):
        out["err"] = "patient both collected and abandoned"
        return out
    if len(seen) + len(pool) != n:
        out["err"] = f"patients unaccounted for ({len(seen)}+{len(pool)} != {n})"
        return out
    out["collected"] = len(seen)
    out["unserved"] = len(pool)
    return out


def _job(a):
    i, C, R, m, cap, lam, mu = a
    routes, dropped, gen = run_ga(C, R, m, cap, lam, mu, BUDGET, SEED + i)
    au = audit(C, R, routes, dropped, m, cap, len(C) - 1)
    au["gen"] = gen
    return i, au


def _tick(k, N, t0):
    step = max(1, N // 8)
    if k % step == 0 or k == N:
        el = time.time() - t0
        print(f"  {k}/{N}  {el/60:.1f} min  eta {el/k*(N-k)/60:.1f} min", flush=True)


def main():
    coords, rho, cfg = load_test_set(TEST)
    n, m, cap, lam = cfg["n"], cfg["m"], cfg["cap"], cfg["lam"]
    mu = lam if MU is None else MU
    N = min(N_INST, coords.size(0))
    C = coords[:N].numpy().astype(np.float64)
    R = rho[:N].numpy().astype(np.float64)
    method = METHOD or (f"GA full-service {BUDGET:g}s" if FULL_SERVICE
                        else f"GA {BUDGET:g}s")

    print(f"{method} | n={n} m={m} cap={cap} kappa={m*cap/n:.2f} "
          f"lam={lam:g} mu={mu:g}")
    print(f"  {N} instances x {BUDGET:g}s, jobs={JOBS}, test={TEST}")
    print(f"  full_service={FULL_SERVICE}  pop={POP}  cx={CXPB:g}  mut={MUTPB:g}"
          f"  elite={ELITE}  ls_prob={LS_PROB:g}\n")

    jobs = [(i, C[i], R[i], m, cap, lam, mu) for i in range(N)]
    dist = np.full(N, np.nan)
    late = np.full(N, np.nan)
    unsv = np.full(N, np.nan)
    gens = np.full(N, np.nan)
    bad = 0
    t0 = time.time()

    def take(i, au):
        nonlocal bad
        if au["err"] is not None:
            bad += 1
            print(f"  !! instance {i}: AUDIT FAIL -- {au['err']}", flush=True)
            return
        dist[i] = au["dist"]
        late[i] = au["late_delivery"]
        unsv[i] = au["unserved"]
        gens[i] = au["gen"]

    if JOBS > 1:
        from multiprocessing import Pool
        with Pool(JOBS) as pool_:
            for k, (i, au) in enumerate(pool_.imap_unordered(_job, jobs), 1):
                take(i, au)
                _tick(k, N, t0)
    else:
        for k, a in enumerate(jobs, 1):
            i, au = _job(a)
            take(i, au)
            _tick(k, N, t0)

    served = n - unsv - late              # arp_eval convention
    cost = dist + lam * (n - served)
    el = time.time() - t0

    print(f"\n=== {method}  ({N} instances) ===")
    print(f"  served        : {np.nanmean(served):.3f} / {n} "
          f"= {100*np.nanmean(served)/n:.1f}%")
    print(f"    collected   : {np.nanmean(n - unsv):.3f}"
          f"    abandoned : {np.nanmean(unsv):.3f}")
    print(f"    late deliv. : {np.nanmean(late):.3f}"
          f"    (deadline violations on committed patients)")
    print(f"  distance      : {np.nanmean(dist):.4f}")
    print(f"  cost          : {np.nanmean(cost):.4f}   (dist + {lam:g} * unserved)")
    print(f"  generations   : {np.nanmean(gens):.0f} avg")
    print(f"  audit failures: {bad}" + ("   <-- BUG" if bad else "   ok"))
    if FULL_SERVICE and np.nanmax(unsv) > 0:
        print("  !! FULL_SERVICE requested but patients were abandoned")
    if not FULL_SERVICE and np.nanmean(late) > 0:
        print("  !! dead > 0 at mu = lam is suspicious -- abandoning is weakly "
              "cheaper and saves distance; check the objective")
    print(f"  {el/N:.2f} s/inst wall, {el/60:.1f} min total")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    rec = {"served": served.tolist(), "dist": dist.tolist(),
           "cost": cost.tolist(), "late_delivery": late.tolist(),
           "unserved": unsv.tolist(), "viol": int(bad)}
    if WRITE_DEAD_KEY:
        rec["dead"] = late.tolist()
    blob = {
        "config": {"n": n, "m": m, "cap": cap, "kappa": cfg.get("kappa"),
                   "mode": cfg.get("mode"), "lam": lam,
                   "T_horizon": cfg.get("T_horizon"), "beta": cfg.get("beta"),
                   "soft": bool(SOFT_TAG), "mu": mu,
                   "ckpt": f"ga_{BUDGET:g}s", "eval_n": n,
                   "trained_n": None, "n_inst": int(N), "seed": SEED,
                   "test": TEST, "budget": BUDGET,
                   "full_service": bool(FULL_SERVICE),
                   "pop": POP, "cxpb": CXPB, "mutpb": MUTPB},
        "methods": {method: rec},
    }
    with open(OUT, "w") as fh:
        json.dump(blob, fh, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()