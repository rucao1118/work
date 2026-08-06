"""
ARP-hard  |  OR-Tools baseline  (PDPTW + disjunction)
======================================================
Ahmadi (IET ITS 2026, Sec. 4.4) states that constraint-programming frameworks
"cannot natively model that delivery time for onboard patient J depends on all
subsequent routing decisions", and therefore approximates the survival
constraint by a conservative pickup deadline that "either over-constrains ...
or under-constrains". This file is the counter-example: the nested constraint
is expressed exactly, with no approximation, in a textbook PDPTW model.

Encoding
--------
  node 0          hospital / depot, start and end of every vehicle
  node 1..n       patient pickups, at the patient coordinates
  node n+1..2n    patient deliveries, at the HOSPITAL coordinates

  time dimension  transit = Euclidean distance (speed f = 1)
  delivery j      time window [0, rho_j]
  pairing         AddPickupAndDelivery(j, n+j) + same vehicle + precedence
  phase dimension counts deliveries seen so far; forced to 0 at every pickup,
                  which makes every route  depot -> pickups -> deliveries -> depot
                  i.e. exactly the single-trip formulation
  capacity        +1 at a pickup, -1 at a delivery, vehicle capacity = cap
  disjunction     dropping patient j (both nodes) costs lambda

Because all delivery nodes sit on the hospital and are visited consecutively at
the end of the route, the arrival time at every one of them IS the moment the
vehicle returns. The window [0, rho_j] therefore states
        route_end_time <= rho_j   for every patient j on the route
which is precisely  route_duration <= min_j rho_j  -- the nested constraint,
native, exact, no conservative surrogate anywhere.

The objective OR-Tools minimises here is arc cost + dropped-node penalties,
i.e. exactly the scalarised lexicographic objective  L + lambda * U  that the
policy is trained on and that the MILP states. Same number on all three sides.
"""
import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

SCALE = 100_000          # float -> integer conversion for the CP solver


def solve_arp(coords, rho, m, cap, lam, time_limit_s=10, first_solution="PARALLEL_CHEAPEST_INSERTION",
              metaheuristic="GUIDED_LOCAL_SEARCH", log=False):
    """coords (n+1,2) with coords[0] = hospital, rho (n+1) with rho[0] = inf.
    Returns dict(served, distance, cost, routes)."""
    n = len(coords) - 1
    N = 2 * n + 1                                   # depot + pickups + deliveries

    # node coordinates: deliveries are co-located with the hospital
    xy = np.zeros((N, 2))
    xy[0] = coords[0]
    xy[1:n + 1] = coords[1:]
    xy[n + 1:] = coords[0]
    D = (np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1) * SCALE).astype(np.int64)

    mgr = pywrapcp.RoutingIndexManager(N, m, 0)
    routing = pywrapcp.RoutingModel(mgr)

    # ---- arc cost = travel time ----
    def dist_cb(i, j):
        return int(D[mgr.IndexToNode(i), mgr.IndexToNode(j)])
    dist_idx = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(dist_idx)

    # ---- time dimension (same transit; f = 1) ----
    horizon = int(np.nanmax(np.where(np.isinf(rho), 0, rho)) * SCALE) + SCALE
    routing.AddDimension(dist_idx, 0, horizon, True, "Time")
    time_dim = routing.GetDimensionOrDie("Time")

    # ---- capacity: +1 on pickup, -1 on delivery ----
    def dem_cb(i):
        nd = mgr.IndexToNode(i)
        return 1 if 1 <= nd <= n else (-1 if nd > n else 0)
    dem_idx = routing.RegisterUnaryTransitCallback(dem_cb)
    routing.AddDimensionWithVehicleCapacity(dem_idx, 0, [cap] * m, True, "Load")

    # ---- phase: no pickup may follow any delivery (=> single trip) ----
    def phase_cb(i, j):
        return 1 if mgr.IndexToNode(i) > n else 0
    phase_idx = routing.RegisterTransitCallback(phase_cb)
    routing.AddDimension(phase_idx, 0, n + 1, True, "Phase")
    phase_dim = routing.GetDimensionOrDie("Phase")

    solver = routing.solver()
    for j in range(1, n + 1):
        pi, di = mgr.NodeToIndex(j), mgr.NodeToIndex(n + j)
        routing.AddPickupAndDelivery(pi, di)
        solver.Add(routing.VehicleVar(pi) == routing.VehicleVar(di))
        solver.Add(time_dim.CumulVar(pi) <= time_dim.CumulVar(di))
        solver.Add(phase_dim.CumulVar(pi) == 0)                 # all pickups first
        # survival deadline: arrival at the hospital copy
        time_dim.CumulVar(di).SetRange(0, int(rho[j] * SCALE))
        # rejecting a patient drops BOTH of its nodes and costs lambda
        routing.AddDisjunction([pi, di], int(lam * SCALE), 2)

    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = getattr(routing_enums_pb2.FirstSolutionStrategy, first_solution)
    p.local_search_metaheuristic = getattr(
        routing_enums_pb2.LocalSearchMetaheuristic, metaheuristic)
    p.time_limit.FromSeconds(time_limit_s)
    p.log_search = log

    sol = routing.SolveWithParameters(p)
    if sol is None:
        return {"served": 0, "distance": 0.0, "cost": lam * n, "routes": [], "status": "INFEASIBLE"}

    routes, served, dist = [], 0, 0.0
    for v in range(m):
        idx, route = routing.Start(v), []
        while not routing.IsEnd(idx):
            nd = mgr.IndexToNode(idx)
            if 1 <= nd <= n:
                route.append(nd); served += 1
            nxt = sol.Value(routing.NextVar(idx))
            dist += D[mgr.IndexToNode(idx), mgr.IndexToNode(nxt)] / SCALE
            idx = nxt
        if route:
            routes.append(route)
    return {"served": served, "distance": dist,
            "cost": dist + lam * (n - served), "routes": routes, "status": "OK"}


# ---------------------------------------------------------------------------
def audit(coords, rho, routes, m, cap):
    """Independent feasibility check of a returned solution -- does NOT trust
    OR-Tools. Every route must satisfy duration <= min rho and |route| <= cap."""
    Dm = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    if len(routes) > m:
        return f"too many routes ({len(routes)} > {m})"
    seen = set()
    for r in routes:
        if len(r) > cap:
            return f"capacity exceeded ({len(r)} > {cap})"
        if seen & set(r):
            return "patient served twice"
        seen |= set(r)
        p = [0] + r + [0]
        dur = sum(Dm[p[i], p[i + 1]] for i in range(len(p) - 1))
        tight = min(rho[j] for j in r)
        if dur > tight + 1e-6:
            return f"deadline violated (duration {dur:.4f} > min rho {tight:.4f})"
    return None


if __name__ == "__main__":
    import time, torch
    from arp_data import ARPConfig, make_test_set
    from arp_gen import exact_lex_opt

    cfg = ARPConfig(n=10, mode="calibrated", lam=100.0)
    test = make_test_set(cfg, 60, seed=99999)
    C, R = test["coords"].numpy().astype(np.float64), test["rho"].numpy().astype(np.float64)

    print(cfg.describe())
    print("\nValidating the PDPTW encoding against the exact lexicographic optimum")
    print("(n=10, m=2: the only size where ground truth is available)\n")
    print(f"{'inst':>5} {'opt srv':>8} {'ort srv':>8} {'opt dist':>9} {'ort dist':>9} {'audit':>8}")
    print("-" * 56)

    t0 = time.time()
    bad_audit = mism_srv = worse = better = 0
    gaps = []
    for i in range(len(C)):
        o_srv, o_dist = exact_lex_opt(C[i], R[i], cfg.m, cfg.cap)
        r = solve_arp(C[i], R[i], cfg.m, cfg.cap, cfg.lam, time_limit_s=5)
        err = audit(C[i], R[i], r["routes"], cfg.m, cfg.cap)
        bad_audit += err is not None
        mism_srv += r["served"] != o_srv
        o_cost = o_dist + cfg.lam * (cfg.n - o_srv)
        if r["cost"] < o_cost - 1e-4:
            better += 1
        elif r["cost"] > o_cost + 1e-4:
            worse += 1
        gaps.append((r["cost"] - o_cost) / o_cost)
        if i < 10:
            print(f"{i:5d} {o_srv:8d} {r['served']:8d} {o_dist:9.4f} {r['distance']:9.4f} "
                  f"{'FAIL:'+err if err else 'ok':>8}")

    print(f"\n{len(C)} instances in {time.time()-t0:.0f}s")
    print(f"  audit failures (infeasible solutions returned) : {bad_audit}"
          + ("  <-- ENCODING BUG" if bad_audit else "  ✓"))
    print(f"  served count != exact optimum                  : {mism_srv}")
    print(f"  objective strictly BETTER than exact optimum   : {better}"
          + ("  <-- IMPOSSIBLE, encoding too loose" if better else "  ✓"))
    print(f"  objective strictly worse than exact optimum    : {worse}")
    print(f"  mean objective gap to optimum                  : {100*np.mean(gaps):+.3f}%")
