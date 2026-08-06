"""
arp_lns.py -- set-level destroy-and-repair for the ARP.

WHY THIS EXISTS
---------------
`arp_repair` only ever moves ONE patient at a time (reseat / insert / relocate),
so every operator it owns preserves the partition of patients into routes.
Measured on n=50, beta=0.35: it closes 0.062 of the 0.578 patients/instance gap
to the exact optimum -- 10.7%.  The other 89.3% is not "an empty seat POMO
failed to fill", it is a DIFFERENT PARTITION.  No single-patient move reaches it.

This module destroys k whole routes and re-solves that sub-problem to proved
optimality.  Because route feasibility depends only on the patient SET and not
on the visiting order (single hospital, all deliveries at return time), the
sub-problem is a small set-packing instance:

    route S is feasible  <=>  optimal tour  hosp -> S -> hosp  <=  min_{j in S} rho_j

so it can be solved by complete column enumeration + a tiny MIP, exactly the
machinery `arp_exact` already uses at full scale.

INTERFACE
---------
    lns(routes, coords, rho, m, cap, lam, ...) -> (routes, stats)

mirrors `arp_repair.repair`.  Call it AFTER repair (reseat gives every route its
optimal tour, which makes the incumbent cost honest before LNS compares).

CONVENTIONS (asserted at entry)
    coords[0] is the hospital;  patients are 1..n
    routes    is a list of lists of patient indices, pairwise disjoint
    unserved  is inferred, never passed
    cost      = total distance + lam * (n - served)     [lower is better]
"""

import itertools
import numpy as np

try:
    import gurobipy as gp
    from gurobipy import GRB
    _HAS_GUROBI = True
except ImportError:
    _HAS_GUROBI = False


# --------------------------------------------------------------------------
#  route primitives.  cap is small (5), so the TSP is brute force and exact.
# --------------------------------------------------------------------------

def best_tour(S, D):
    """Shortest closed tour hosp(0) -> S -> hosp(0).  Returns (length, order).

    Only permutations with p[0] < p[-1] are examined: a tour and its reverse
    have identical length, and skipping one of each pair is the correct
    symmetry fix (pinning S[0] as the first stop is NOT -- that forbids tours
    in which S[0] is visited second or later).
    """
    S = list(S)
    if not S:
        return 0.0, []
    if len(S) == 1:
        j = S[0]
        return 2.0 * D[0, j], [j]
    best, arg = np.inf, None
    for p in itertools.permutations(S):
        if p[0] > p[-1]:
            continue                       # reverse of a tour already seen
        L = D[0, p[0]] + sum(D[p[i], p[i + 1]] for i in range(len(p) - 1)) + D[p[-1], 0]
        if L < best:
            best, arg = L, list(p)
    return best, arg


def route_ok(S, D, rho):
    """(feasible, length, order).  Every patient in S is delivered at return
    time, so the single binding constraint is  tour_length <= min rho."""
    L, order = best_tour(S, D)
    if not S:
        return True, 0.0, []
    return (L <= min(rho[j] for j in S) + 1e-9), L, order


def solution_cost(routes, D, n, lam):
    dist = sum(best_tour(r, D)[0] for r in routes)
    served = sum(len(r) for r in routes)
    return dist + lam * (n - served), dist, served


# --------------------------------------------------------------------------
#  column generation on a POOL of patients (complete enumeration, pruned)
# --------------------------------------------------------------------------

def enumerate_columns(pool, D, rho, cap):
    """All feasible subsets of `pool` of size 1..cap, as (frozenset, dist, order).

    Monotone DFS pruning is exact here: adding a patient can only lengthen the
    tour (triangle inequality) and can only lower min-rho, so an infeasible set
    has no feasible superset.  This is the same argument that makes the
    death-free column set complete w.r.t. the true optimum.
    """
    pool = sorted(pool)
    cols = []

    def extend(cur, start):
        for idx in range(start, len(pool)):
            j = pool[idx]
            nxt = cur + [j]
            ok, L, order = route_ok(nxt, D, rho)
            if not ok:
                continue                   # and no superset can be feasible
            cols.append((frozenset(nxt), L, order))
            if len(nxt) < cap:
                extend(nxt, idx + 1)

    extend([], 0)
    return cols


# --------------------------------------------------------------------------
#  sub-problem: pick <= K disjoint columns minimising  dist + lam * uncovered
# --------------------------------------------------------------------------

def _solve_gurobi(cols, pool, K, lam, time_limit):
    mdl = gp.Model()
    mdl.Params.OutputFlag = 0
    mdl.Params.TimeLimit = time_limit
    x = mdl.addVars(len(cols), vtype=GRB.BINARY)
    # coefficient: taking column c costs its distance but saves lam per patient
    mdl.setObjective(gp.quicksum((cols[c][1] - lam * len(cols[c][0])) * x[c]
                                 for c in range(len(cols))), GRB.MINIMIZE)
    mdl.addConstr(gp.quicksum(x[c] for c in range(len(cols))) <= K)
    for j in pool:
        touching = [c for c in range(len(cols)) if j in cols[c][0]]
        if touching:
            mdl.addConstr(gp.quicksum(x[c] for c in touching) <= 1)
    mdl.optimize()
    if mdl.SolCount == 0:
        return None
    return [cols[c] for c in range(len(cols)) if x[c].X > 0.5]


def _solve_bruteforce(cols, K, lam):
    """Fallback when Gurobi is unavailable.  Exponential in K; fine for K<=3."""
    best = (0.0, [])                       # (saving, chosen)   saving > 0 is good

    def rec(start, used, chosen, saving):
        nonlocal best
        if saving > best[0] + 1e-12:
            best = (saving, list(chosen))
        if len(chosen) == K:
            return
        for c in range(start, len(cols)):
            S, L, _ = cols[c]
            if S & used:
                continue
            gain = lam * len(S) - L
            if gain <= 0:
                continue                   # a column that costs more than it saves
            chosen.append(cols[c])
            rec(c + 1, used | S, chosen, saving + gain)
            chosen.pop()

    rec(0, frozenset(), [], 0.0)
    return best[1]


# --------------------------------------------------------------------------
#  the LNS loop
# --------------------------------------------------------------------------

def lns(routes, coords, rho, m, cap, lam,
        iters=40, k=2, pool_cap=16, time_limit=1.0, seed=0, verbose=False):
    """Destroy k routes, re-solve exactly, keep if better.  Returns (routes, stats)."""
    rng = np.random.default_rng(seed)
    n = len(coords) - 1
    C = np.asarray(coords, dtype=float)
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    rho = np.asarray(rho, dtype=float)

    routes = [list(r) for r in routes if len(r) > 0]
    flat = [j for r in routes for j in r]
    assert len(flat) == len(set(flat)), "routes overlap"
    assert all(1 <= j <= n for j in flat), "coords[0] must be the hospital"

    cost, dist, served = solution_cost(routes, D, n, lam)
    stats = {"accepted": 0, "served_gain": 0.0, "dist_gain": 0.0,
             "cost_in": cost, "iters": iters, "cols_max": 0}

    for _ in range(iters):
        if len(routes) == 0:
            break
        # ---- destroy: a seed route plus its k-1 nearest neighbours by centroid
        cent = np.array([C[r].mean(axis=0) for r in routes])
        seed_i = int(rng.integers(len(routes)))
        order = np.argsort(np.linalg.norm(cent - cent[seed_i], axis=1))
        victims = sorted(order[:min(k, len(routes))].tolist())

        kept = [routes[i] for i in range(len(routes)) if i not in victims]
        covered = {j for r in kept for j in r}
        unserved = [j for j in range(1, n + 1) if j not in covered
                    and j not in {p for i in victims for p in routes[i]}]
        pool = [p for i in victims for p in routes[i]]

        # ---- admit unserved patients nearest the destroyed region, up to pool_cap
        if unserved and len(pool) < pool_cap:
            hub = C[pool].mean(axis=0) if pool else C[0]
            near = sorted(unserved, key=lambda j: float(np.linalg.norm(C[j] - hub)))
            pool += near[:pool_cap - len(pool)]

        # ---- route budget: the slots we freed, plus any never used
        K = len(victims) + (m - len(routes))

        cols = enumerate_columns(pool, D, rho, cap)
        stats["cols_max"] = max(stats["cols_max"], len(cols))
        if not cols:
            continue

        if _HAS_GUROBI:
            picked = _solve_gurobi(cols, pool, K, lam, time_limit)
        else:
            picked = _solve_bruteforce(cols, K, lam)
        if picked is None:
            continue

        cand = kept + [sorted(S) for S, _, _ in picked]
        c_new, d_new, s_new = solution_cost(cand, D, n, lam)
        if c_new < cost - 1e-9:
            stats["accepted"] += 1
            if s_new > served:
                stats["acc_served"] = stats.get("acc_served", 0) + 1
            stats["served_gain"] += s_new - served
            stats["dist_gain"] += dist - d_new
            routes, cost, dist, served = cand, c_new, d_new, s_new
            if verbose:
                print(f"    accept  cost {c_new:9.3f}  served {s_new:3d}  dist {d_new:7.3f}")

    # ---- final audit: never hand back an infeasible route
    for r in routes:
        ok, _, _ = route_ok(r, D, rho)
        assert ok, f"LNS produced an infeasible route: {r}"

    stats.update(cost_out=cost, dist_out=dist, served_out=served)
    return routes, stats


# ==========================================================================
#  VALIDATION: on instances small enough to solve exactly, LNS started from a
#  deliberately bad partition must reach the proved optimum.
# ==========================================================================
if __name__ == "__main__":
    from arp_gen import estimate_Tref, gen_instance, exact_lex_opt, sweep_partition

    n, m, cap, lam = 10, 2, 5, 100.0
    rng = np.random.default_rng(0)
    Tref = estimate_Tref(n, m, cap, rng)

    hit = 0
    trials = 30
    for t in range(trials):
        coords, rho = gen_instance(n, m, cap, Tref, alpha=0.35, width=0.30, rng=rng)[:2]
        D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

        opt_served, opt_dist = exact_lex_opt(coords, rho, m, cap)[:2]
        opt_cost = opt_dist + lam * (n - opt_served)

        # start from an angular sweep, dropping patients that break feasibility
        start = []
        for part in sweep_partition(coords, m, cap):
            S = list(part)
            while S and not route_ok(S, D, rho)[0]:
                S.pop()
            if S:
                start.append(S)

        c0 = solution_cost(start, D, n, lam)[0]
        out, st = lns(start, coords, rho, m, cap, lam, iters=30, k=2, seed=t)
        if st["cost_out"] <= opt_cost + 1e-6:
            hit += 1
        print(f"inst {t:2d}  sweep {c0:8.2f} -> lns {st['cost_out']:8.2f}   "
              f"opt {opt_cost:8.2f}   accepted {st['accepted']:2d}  "
              f"cols<= {st['cols_max']}")

    print(f"\nreached the proved optimum on {hit}/{trials} instances")
    print("solver:", "gurobi" if _HAS_GUROBI else "brute force (no gurobi found)")
