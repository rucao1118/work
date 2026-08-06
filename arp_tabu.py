"""
arp_tabu.py  |  Tabu Search baseline for the ARP
=================================================
Classic route-based tabu search in the Taillard / Gendreau (TABUROUTE) style,
with Toth-Vigo granular neighbourhoods and Taillard's frequency-based
diversification. Written against THIS project's objective, not adapted from a
distance-only VRP code.

    cost = dist + lam * U + mu * dead          (arp_env.cost, mu defaults to lam)

so a tabu iteration is comparing exactly the number arp_eval will score it on.
No surrogate, no unit change: everything is arp_data's normalised frame, coords
in [0,1]^2, speed f = 1, distance IS time.

One implementation covers both baseline rows
--------------------------------------------
FULL_SERVICE = False   abandoning is allowed at cost lam. Companion to
                       arp_ortools.solve_arp. Note that with mu = lam this
                       reproduces hard behaviour on its own: fetching a patient
                       who will die costs the same lam as abandoning him AND
                       burns the distance, so the search abandons instead. If
                       this row ever reports dead > 0 at mu = lam, that is a
                       bug worth chasing, not a result.
FULL_SERVICE = True    nobody may be abandoned; U == 0 by construction and the
                       search minimises dist + mu * dead. Companion to
                       arp_ortools_full.

Structure
---------
solution   m routes of <= cap patients, plus a pool of abandoned patients
route cost every route is re-optimised EXACTLY when it changes -- cap <= 6 means
           brute force over orderings is cheap, and results are memoised on the
           member set, so repeated evaluations are dictionary lookups
moves      relocate (patient -> another route / the pool) and swap (two
           patients between routes), both restricted to geometric neighbours
tabu       attribute (patient, route): once j leaves route a it may not return
           for `tenure` iterations, unless doing so beats the incumbent
diversify  frequency penalty on often-repeated (patient, route) placements,
           applied only to non-improving moves; plus a perturbation restart
           from the incumbent after STAGNATION idle iterations

Run
---
    python arp_tabu.py

Everything is configured in the EDIT THIS block. Writes arp_eval.py's JSON
schema, so arp_compare.py reads it unchanged.
"""
import itertools
import json
import math
import os
import random
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from arp_data import load_test_set

# ======================================== EDIT THIS
TEST    = "./data/test_n50_1000.pt"
BUDGET  = 60.0                 # seconds per instance
N_INST  = 128
JOBS    = 8                    # parallel instances; 1 = serial
OUT     = "./result/n50/tabu_128.json"
METHOD  = None                 # None -> "Tabu {BUDGET}s" / "Tabu full-service {BUDGET}s"

FULL_SERVICE = False           # see the docstring; True forbids abandonment
MU           = None            # late-delivery coefficient; None -> lam
SEED         = 12345           # per-instance seed is SEED + instance index

# --- search knobs ------------------------------------------------------
GRANULAR_K   = 12              # only consider moving j into a route that holds
                               # one of j's K nearest patients (or an empty one)
TENURE_MIN   = 8               # tabu tenure drawn from [MIN, MAX], redrawn
TENURE_MAX   = 20              # every TENURE_REDRAW iterations
TENURE_REDRAW = 200
DIV_COEF     = 0.015           # frequency-penalty weight; 0 disables
STAGNATION   = 400             # idle iterations before a perturbation restart
PERTURB_FRAC = 0.20            # fraction of patients displaced on a restart
BRUTE_MAX    = 6               # exact route ordering up to this many patients;
                               # above it, nearest-neighbour + 2-opt + Or-opt

# --- reporting knobs ---------------------------------------------------
SOFT_TAG        = False        # regime group arp_compare.py files it under
WRITE_DEAD_KEY  = True         # arp_compare.py:103 does stack(..., "dead")
# ==================================================

TOL = 1e-9


# ---------------------------------------------------------------------------
class RouteEval:
    """Exact (for small routes) route ordering + duration + death count,
    memoised on the member set. This is where nearly all the time goes, so the
    cache is what makes the search fast enough to be a fair baseline."""

    __slots__ = ("D", "rho", "mu", "cache")

    def __init__(self, D, rho, mu):
        self.D = D
        self.rho = rho
        self.mu = mu
        self.cache = {}

    def _order(self, key):
        D = self.D
        k = len(key)
        if k <= BRUTE_MAX:
            best_p, best_d = None, math.inf
            # Only the REVERSAL symmetry may be quotiented out (p and p[::-1]
            # have equal length). Pinning key[0] to the first stop would also
            # forbid every tour that visits it in the middle, which silently
            # overestimates duration -- and therefore deaths -- on ~40% of
            # 4-patient routes.
            for p in itertools.permutations(key):
                if p[0] > p[-1]:
                    continue
                d = D[0, p[0]] + D[p[-1], 0]
                for i in range(k - 1):
                    d += D[p[i], p[i + 1]]
                if d < best_d:
                    best_p, best_d = p, d
            return best_p, best_d
        # fallback for large capacities: NN then 2-opt then Or-opt(1)
        left = list(key)
        p = [left.pop(int(np.argmin([D[0, x] for x in left])))]
        while left:
            nxt = int(np.argmin([D[p[-1], x] for x in left]))
            p.append(left.pop(nxt))

        def dur(x):
            q = [0] + list(x) + [0]
            return sum(D[q[i], q[i + 1]] for i in range(len(q) - 1))

        best_d = dur(p)
        for _ in range(50):
            improved = False
            for i in range(k):
                for j in range(i + 1, k):
                    c = p[:i] + p[i:j + 1][::-1] + p[j + 1:]
                    d = dur(c)
                    if d < best_d - 1e-12:
                        p, best_d, improved = c, d, True
            for i in range(k):
                for j in range(k):
                    if i == j:
                        continue
                    c = p[:i] + p[i + 1:]
                    c = c[:j] + [p[i]] + c[j:]
                    d = dur(c)
                    if d < best_d - 1e-12:
                        p, best_d, improved = c, d, True
            if not improved:
                break
        return tuple(p), best_d

    def route(self, members):
        """members: iterable of patient ids. Returns (order, duration, dead)."""
        key = tuple(sorted(members))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if not key:
            out = ((), 0.0, 0)
        else:
            order, d = self._order(key)
            dead = 0
            for j in key:
                if d > self.rho[j] + TOL:
                    dead += 1
            out = (order, d, dead)
        self.cache[key] = out
        return out

    def cost(self, members):
        _, d, dead = self.route(members)
        return d + self.mu * dead


# ---------------------------------------------------------------------------
def _initial(coords, m, cap, n, rng):
    """Angular sweep cut into blocks of cap. Serves everyone when m*cap >= n;
    the overflow, if any, starts in the pool."""
    ang = np.arctan2(coords[1:, 1] - coords[0, 1], coords[1:, 0] - coords[0, 0])
    order = [int(j) for j in (np.argsort(ang) + 1)]
    off = rng.randrange(n)                       # rotate so seeds differ
    order = order[off:] + order[:off]
    routes = [order[v * cap:(v + 1) * cap] for v in range(m)]
    pool = order[m * cap:]
    return [set(r) for r in routes], set(pool)


def _granular(D, n, k):
    """For each patient, its k nearest other patients."""
    near = {}
    for j in range(1, n + 1):
        d = [(D[j, i], i) for i in range(1, n + 1) if i != j]
        d.sort()
        near[j] = [i for _, i in d[:k]]
    return near


def tabu_search(coords, rho, m, cap, lam, mu, budget, seed):
    """Returns (routes, pool) with routes as ordered lists of patient ids."""
    n = len(coords) - 1
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    ev = RouteEval(D, rho, mu)
    rng = random.Random(seed)
    near = _granular(D, n, min(GRANULAR_K, n - 1))

    routes, pool = _initial(coords, m, cap, n, rng)
    if FULL_SERVICE and pool:
        raise ValueError(f"FULL_SERVICE needs m*cap >= n ({m}*{cap} < {n})")

    def total(rs, pl):
        return sum(ev.cost(r) for r in rs) + lam * len(pl)

    cur = total(routes, pool)
    best_routes = [set(r) for r in routes]
    best_pool = set(pool)
    best = cur

    tabu = {}                       # (patient, route) -> iteration it expires
    freq = {}                       # (patient, route) -> how often placed there
    tenure = rng.randint(TENURE_MIN, TENURE_MAX)
    scale = float(D[0, 1:].mean())  # frequency penalty unit
    it = 0
    idle = 0
    t0 = time.time()

    POOL = -1                       # route id for the abandoned pool

    while time.time() - t0 < budget:
        it += 1
        if it % TENURE_REDRAW == 0:
            tenure = rng.randint(TENURE_MIN, TENURE_MAX)

        where = {}
        for v, r in enumerate(routes):
            for j in r:
                where[j] = v
        for j in pool:
            where[j] = POOL

        # ---- build the candidate list -------------------------------------
        cands = []          # (delta, penalised_delta, kind, payload)
        for j in range(1, n + 1):
            a = where[j]
            base_a = ev.cost(routes[a]) if a != POOL else lam * len(pool)
            rest_a = (routes[a] - {j}) if a != POOL else None
            new_a = ev.cost(rest_a) if a != POOL else lam * (len(pool) - 1)

            # targets: routes holding a geometric neighbour, plus empties
            targets = set()
            for i in near[j]:
                b = where[i]
                if b != POOL and b != a:
                    targets.add(b)
            for v, r in enumerate(routes):
                if v != a and not r:
                    targets.add(v)
                    break
            # ---- relocate j -> b ----
            for b in targets:
                if len(routes[b]) >= cap:
                    continue
                delta = (new_a - base_a) + (ev.cost(routes[b] | {j})
                                            - ev.cost(routes[b]))
                pen = 0.0
                if DIV_COEF and delta >= 0:
                    pen = DIV_COEF * freq.get((j, b), 0) * scale * math.sqrt(n * m)
                cands.append((delta, delta + pen, "rel", (j, a, b)))
            # ---- relocate j -> pool ----
            if not FULL_SERVICE and a != POOL:
                delta = (new_a - base_a) + lam
                pen = 0.0
                if DIV_COEF and delta >= 0:
                    pen = DIV_COEF * freq.get((j, POOL), 0) * scale * math.sqrt(n * m)
                cands.append((delta, delta + pen, "rel", (j, a, POOL)))
            # ---- swap j <-> i in a different route ----
            if a == POOL:
                continue
            for i in near[j]:
                b = where[i]
                if b == POOL or b == a or i == j:
                    continue
                ra = (routes[a] - {j}) | {i}
                rb = (routes[b] - {i}) | {j}
                delta = (ev.cost(ra) - base_a) + (ev.cost(rb) - ev.cost(routes[b]))
                pen = 0.0
                if DIV_COEF and delta >= 0:
                    pen = DIV_COEF * (freq.get((j, b), 0) + freq.get((i, a), 0)) \
                          * scale * math.sqrt(n * m)
                cands.append((delta, delta + pen, "swp", (j, a, i, b)))

        if not cands:
            break

        # ---- pick the best admissible move --------------------------------
        pick = None
        pick_key = math.inf
        for delta, pdelta, kind, pl in cands:
            if kind == "rel":
                j, a, b = pl
                is_tabu = tabu.get((j, b), -1) > it
            else:
                j, a, i, b = pl
                is_tabu = (tabu.get((j, b), -1) > it) or (tabu.get((i, a), -1) > it)
            aspire = cur + delta < best - 1e-12
            if is_tabu and not aspire:
                continue
            key = delta if aspire else pdelta
            if key < pick_key:
                pick_key, pick = key, (delta, kind, pl)
        if pick is None:                          # everything tabu: take the least bad
            delta, pdelta, kind, pl = min(cands, key=lambda x: x[0])
            pick = (delta, kind, pl)

        delta, kind, pl = pick
        if kind == "rel":
            j, a, b = pl
            if a == POOL:
                pool.discard(j)
            else:
                routes[a].discard(j)
            if b == POOL:
                pool.add(j)
            else:
                routes[b].add(j)
            tabu[(j, a)] = it + tenure            # j may not go back to a
            freq[(j, b)] = freq.get((j, b), 0) + 1
        else:
            j, a, i, b = pl
            routes[a].discard(j); routes[a].add(i)
            routes[b].discard(i); routes[b].add(j)
            tabu[(j, a)] = it + tenure
            tabu[(i, b)] = it + tenure
            freq[(j, b)] = freq.get((j, b), 0) + 1
            freq[(i, a)] = freq.get((i, a), 0) + 1
        cur += delta

        if it % 500 == 0:                      # 增量记账的对账
            ref = total(routes, pool)
            assert abs(ref - cur) < 1e-6, f"cost drift {cur:.6f} vs {ref:.6f}"
            cur = ref

        if cur < best - 1e-12:
            best = cur
            best_routes = [set(r) for r in routes]
            best_pool = set(pool)
            idle = 0
        else:
            idle += 1

        # ---- perturbation restart -----------------------------------------
        if idle >= STAGNATION:
            routes = [set(r) for r in best_routes]
            pool = set(best_pool)
            movable = [j for v in range(m) for j in routes[v]]
            rng.shuffle(movable)
            for j in movable[:max(2, int(PERTURB_FRAC * n))]:
                a = next(v for v in range(m) if j in routes[v])
                opts = [v for v in range(m) if v != a and len(routes[v]) < cap]
                if opts:
                    b = rng.choice(opts)
                    routes[a].discard(j); routes[b].add(j)
            cur = total(routes, pool)
            tabu.clear()
            idle = 0

    out = []
    for r in best_routes:
        if r:
            order, _, _ = ev.route(r)
            out.append(list(order))
    return out, sorted(best_pool)


# ---------------------------------------------------------------------------
def audit(coords, rho, routes, pool, m, cap, n, tol=TOL):
    """Independent recomputation. Returns dict(err, collected, unserved, dist,
    late_delivery)."""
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
    routes, pool = tabu_search(C, R, m, cap, lam, mu, BUDGET, SEED + i)
    return i, audit(C, R, routes, pool, m, cap, len(C) - 1)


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
    method = METHOD or (f"Tabu full-service {BUDGET:g}s" if FULL_SERVICE
                        else f"Tabu {BUDGET:g}s")

    hope = int(((2 * np.linalg.norm(C[:, 1:] - C[:, :1], axis=2)) > R[:, 1:]).sum())
    print(f"{method} | n={n} m={m} cap={cap} kappa={m*cap/n:.2f} "
          f"lam={lam:g} mu={mu:g}")
    print(f"  {N} instances x {BUDGET:g}s, jobs={JOBS}, test={TEST}")
    print(f"  full_service={FULL_SERVICE}  granular_k={GRANULAR_K}  "
          f"tenure=[{TENURE_MIN},{TENURE_MAX}]  div={DIV_COEF:g}  "
          f"stagnation={STAGNATION}")
    print(f"  structurally hopeless patients here: {hope} "
          f"({100*hope/(N*n):.2f}%)\n")

    jobs = [(i, C[i], R[i], m, cap, lam, mu) for i in range(N)]
    dist = np.full(N, np.nan)
    late = np.full(N, np.nan)
    unsv = np.full(N, np.nan)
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

    # arp_eval convention: a patient delivered dead is not saved
    served = n - unsv - late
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
    print(f"  cost          : {np.nanmean(cost):.4f}   "
          f"(dist + {lam:g} * unserved)")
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
                   "ckpt": f"tabu_{BUDGET:g}s", "eval_n": n,
                   "trained_n": None, "n_inst": int(N), "seed": SEED,
                   "test": TEST, "budget": BUDGET,
                   "full_service": bool(FULL_SERVICE),
                   "granular_k": GRANULAR_K, "div_coef": DIV_COEF},
        "methods": {method: rec},
    }
    with open(OUT, "w") as fh:
        json.dump(blob, fh, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()