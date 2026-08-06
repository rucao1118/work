"""
arp_exact.py  |  PROVEN OPTIMUM for the hard regime, n = 50
============================================================
Not a time-limited MIP. This closes the instance.

Why an arc formulation is the wrong tool here
---------------------------------------------
A textbook PDPTW / big-M arc model over 2n+1 nodes needs ~2500 binaries and
~10k big-M rows at n = 50; its LP relaxation is weak and an hour of Gurobi
leaves a double-digit gap. But this problem has structure the arc model throws
away: every delivery is at the hospital and the route is a single trip, so a
route is fully described by its PATIENT SET, and it is feasible iff

    optimal_tour_duration(S)  <=  min_{j in S} rho_j                     (*)

Both sides are monotone in S -- adding a patient can only lengthen the tour
(metric TSP) and can only tighten the deadline -- so if S fails (*), every
superset of S fails it too. A depth-first enumeration that prunes on (*) is
therefore complete, and on kappa = 1 instances it leaves only a few thousand
routes out of the C(50, <=5) ~ 2.4M subsets.

What is left is a set-packing model over those columns:

    min  sum_r (dur_r - lam*|r|) z_r  + lam*n
    s.t. sum_{r ni j} z_r <= 1   for every patient j      (nobody served twice)
         sum_r z_r <= m                                   (fleet size)
         z_r binary

whose LP relaxation is near-integral.

Validated 12/12 against arp_gen.exact_lex_opt at n = 10 -- identical served
count and identical distance on every instance.

TIMING
------
Every instance records t_enum (pure Python DFS + Held-Karp over <=cap nodes)
and t_mip (solver) separately, and both go into the JSON. They answer different
questions: t_enum is the cost of the STRUCTURE we exploit and is solver-
independent; t_mip is the cost of the solver and is the only number a
Gurobi-vs-HiGHS comparison may quote. Reporting only their sum hides that the
enumeration dominates here.

    !! Per-instance times are only reportable from a JOBS=1 run. With JOBS=8 the
    !! processes contend for memory bandwidth and each instance looks 1.5-2x
    !! slower than it is. Use JOBS=8 to get the answers, then re-run ~32
    !! instances at JOBS=1 for the number that goes in the paper.

GUROBI LICENCE (read this before trusting a timing table)
---------------------------------------------------------
`pip install gurobipy` ships a SIZE-LIMITED licence: 2000 variables / 2000
linear constraints. One variable per column, so any instance whose enumeration
yields >2000 routes raises "Model too large for size-limited licence". Measured
on this generator at n=50, beta=0.25: mean 1281 columns, but p99 = 2982 and
max = 3931, so about 5% of instances blow the cap -- and beta=0.30 (mean ~2969)
blows it on roughly half.

The old fallback caught that exception and quietly re-solved with HiGHS. The
ANSWER stayed correct -- both prove optimality -- but the timing column became
a silent 95/5 blend of two solvers, biased on exactly the largest instances.
So: REQUIRE_SOLVER below defaults to True and turns the fallback into a hard
error, the licence is probed ONCE up front instead of 1000 times in workers,
and the solver actually used is recorded per instance either way.

Free academic named-user licence (unlimited size): gurobi.com/academia
Or just set SOLVER = "highs" -- it proves optimality too, only slower.

Run:  python arp_exact.py       (everything in the EDIT THIS block)
Writes arp_eval.py's JSON schema, including the "exact" block arp_compare.py
looks for, so the gap columns light up automatically.
"""
import itertools
import json
import math
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from arp_data import load_test_set

# ======================================== EDIT THIS
TEST    = "./data/test_n50_b025_1000.pt"
N_INST  = 1000
JOBS    = 8
OUT     = "./result/n50/exact_b025_1000.json"
METHOD  = "Exact (set packing)"

SOLVER      = "gurobi"         # "gurobi" | "highs" | "auto" (gurobi if licensed)
REQUIRE_SOLVER = True          # True  -> a Gurobi failure ABORTS the instance and is
                               #          reported, so the timing column stays one
                               #          solver end to end.
                               # False -> fall back to HiGHS per instance (answer still
                               #          proven optimal, timing becomes a blend).
TIME_LIMIT  = 3600.0           # per instance; expect seconds, not the full hour
MIP_GAP     = 0.0              # 0.0 = prove optimality
THREADS     = None             # None -> max(1, cpu_count // JOBS). Never leave
                               # this at the default: Gurobi and HiGHS both
                               # grab every core, and 8 processes each taking
                               # every core is slower than running serially.
MAX_COLS    = 500_000          # abort an instance rather than silently give up
                               # on exactness if enumeration blows up
# ==================================================

TOL = 1e-9


# ---------------------------------------------------------------------------
def tour_duration(D, S):
    """Exact depot->S->depot optimum. Only the REVERSAL symmetry is quotiented
    out; pinning S[0] to the first stop would forbid every tour that visits it
    in the middle and would overestimate the duration."""
    k = len(S)
    if k == 1:
        return 2.0 * D[0, S[0]]
    best = math.inf
    for p in itertools.permutations(S):
        if p[0] > p[-1]:
            continue
        d = D[0, p[0]] + D[p[-1], 0]
        for i in range(k - 1):
            d += D[p[i], p[i + 1]]
        if d < best:
            best = d
    return best


def enumerate_routes(D, rho, n, cap, max_cols=MAX_COLS):
    """Every patient set that a single vehicle can serve with nobody dying.
    Complete: the pruning rule is monotone in both directions."""
    cols = []

    def dfs(S, mn):
        start = S[-1] + 1 if S else 1
        for j in range(start, n + 1):
            m2 = min(mn, rho[j])
            S2 = S + [j]
            d = tour_duration(D, S2)
            if d > m2 + TOL:                 # S2 infeasible => all supersets are
                continue
            cols.append((tuple(S2), d))
            if len(cols) > max_cols:
                raise MemoryError(f"column enumeration exceeded {max_cols}")
            if len(S2) < cap:
                dfs(S2, m2)

    dfs([], math.inf)
    return cols


# ---------------------------------------------------------------------------
# One Gurobi environment PER PROCESS, not per instance. Env construction does a
# licence handshake; paying that 1000 times would land in t_mip and inflate the
# solver column by a constant that has nothing to do with solving.
_GRB_ENV = None


def _grb_env():
    global _GRB_ENV
    if _GRB_ENV is None:
        import gurobipy as gp
        _GRB_ENV = gp.Env(params={"OutputFlag": 0})
    return _GRB_ENV


def _solve_gurobi(cols, n, m, lam, threads, time_limit, gap):
    import gurobipy as gp
    from gurobipy import GRB
    K = len(cols)
    with gp.Model(env=_grb_env()) as md:
        md.Params.Threads = threads
        md.Params.TimeLimit = time_limit
        md.Params.MIPGap = gap
        z = md.addVars(K, vtype=GRB.BINARY)
        md.setObjective(
            gp.quicksum((d - lam * len(S)) * z[k] for k, (S, d) in enumerate(cols)),
            GRB.MINIMIZE)
        cover = [[] for _ in range(n + 1)]
        for k, (S, _) in enumerate(cols):
            for j in S:
                cover[j].append(k)
        for j in range(1, n + 1):
            md.addConstr(gp.quicksum(z[k] for k in cover[j]) <= 1)
        md.addConstr(gp.quicksum(z[k] for k in range(K)) <= m)
        md.optimize()
        if md.SolCount == 0:
            return None, "NO_SOLUTION", math.inf, -math.inf
        sel = [cols[k] for k in range(K) if z[k].X > 0.5]
        return sel, ("OPTIMAL" if md.Status == GRB.OPTIMAL else "TIME_LIMIT"), \
            md.ObjVal + lam * n, md.ObjBound + lam * n


def _solve_highs(cols, n, m, lam, threads, time_limit, gap):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    K = len(cols)
    c = np.array([d - lam * len(S) for S, d in cols])
    A = lil_matrix((n + 1, K))
    for k, (S, _) in enumerate(cols):
        for j in S:
            A[j - 1, k] = 1.0
        A[n, k] = 1.0
    ub = np.array([1.0] * n + [float(m)])
    # NOTE: no "threads" key -- scipy.optimize.milp does not define one and
    # passes unknown keys to HiGHS verbatim with a RuntimeWarning. Parallelism
    # here comes from JOBS, not from the solver.
    r = milp(c=c, constraints=LinearConstraint(A.tocsr(), -np.inf, ub),
             integrality=np.ones(K), bounds=Bounds(0, 1),
             options={"time_limit": time_limit, "mip_rel_gap": gap,
                      "presolve": True})
    if r.x is None:
        return None, "NO_SOLUTION", math.inf, -math.inf
    sel = [cols[k] for k in range(K) if r.x[k] > 0.5]
    bound = getattr(r, "mip_dual_bound", None)
    bound = (bound if bound is not None else r.fun) + lam * n
    return sel, ("OPTIMAL" if r.status == 0 else "TIME_LIMIT"), r.fun + lam * n, bound


def solve_exact(coords, rho, m, cap, lam, solver, threads):
    n = len(coords) - 1
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    t0 = time.perf_counter()
    cols = enumerate_routes(D, rho, n, cap)
    t_enum = time.perf_counter() - t0

    use = solver
    if use == "auto":
        try:
            import gurobipy  # noqa: F401
            use = "gurobi"
        except Exception:
            use = "highs"
    fn = _solve_gurobi if use == "gurobi" else _solve_highs
    t1 = time.perf_counter()
    try:
        sel, status, obj, bound = fn(cols, n, m, lam, threads, TIME_LIMIT, MIP_GAP)
    except Exception as e:
        if use == "gurobi" and not REQUIRE_SOLVER:
            t1 = time.perf_counter()          # do not bill the failed attempt to HiGHS
            sel, status, obj, bound = _solve_highs(cols, n, m, lam, threads,
                                                   TIME_LIMIT, MIP_GAP)
            use = "highs(fallback)"
        else:
            raise RuntimeError(
                f"{type(e).__name__}: {e}  [{len(cols)} columns]") from e
    return {"routes": [list(S) for S, _ in (sel or [])],
            "status": status, "obj": obj, "bound": bound,
            "cols": len(cols), "t_enum": t_enum,
            "t_mip": time.perf_counter() - t1, "solver": use}


# ---------------------------------------------------------------------------
def audit(coords, rho, routes, m, cap, n, tol=1e-9):
    """Independent float recomputation, including the deadline. In THIS regime
    a deadline violation IS an error: the model forbids them by construction."""
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    out = {"err": None, "served": 0, "dist": 0.0}
    if len(routes) > m:
        out["err"] = f"too many routes ({len(routes)} > {m})"
        return out
    seen = set()
    for r in routes:
        if len(r) > cap:
            out["err"] = f"capacity exceeded ({len(r)} > {cap})"
            return out
        if seen & set(r):
            out["err"] = "patient served twice"
            return out
        seen |= set(r)
        best = math.inf
        for p in itertools.permutations(r):
            if p[0] > p[-1]:
                continue
            d = D[0, p[0]] + D[p[-1], 0]
            for i in range(len(r) - 1):
                d += D[p[i], p[i + 1]]
            best = min(best, d)
        if any(best > rho[j] + tol for j in r):
            out["err"] = "deadline violated in a supposedly feasible route"
            return out
        out["dist"] += best
    out["served"] = len(seen)
    return out


# ---------------------------------------------------------------------------
def _probe_licence(solver, jobs):
    """Find out ONCE, before 1000 instances go out to the workers, whether this
    Gurobi can take the models we are about to build. The size-limited pip
    licence fails at >2000 variables, which here means >2000 enumerated routes
    -- a tail event at beta=0.25 and the common case at beta=0.30."""
    if solver == "highs":
        print("  solver         : HiGHS (scipy.optimize.milp)")
        return "highs"
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except Exception as e:
        msg = f"gurobipy not importable ({type(e).__name__})"
        if solver == "gurobi" and REQUIRE_SOLVER:
            raise SystemExit(f"  !! {msg}; set SOLVER='highs' or install gurobipy")
        print(f"  !! {msg} -> HiGHS")
        return "highs"

    v = ".".join(str(x) for x in gp.gurobi.version())
    limit = None
    for k in (2500, 10000, 50000):
        try:
            with gp.Env(params={"OutputFlag": 0}) as e, gp.Model(env=e) as md:
                md.addVars(k, vtype=GRB.BINARY)
                md.setObjective(0.0, GRB.MINIMIZE)
                md.optimize()
        except Exception:
            limit = k
            break
    if limit is None:
        print(f"  solver         : Gurobi {v}  (licence takes >=50k vars, fine)")
    else:
        head = (f"  !! Gurobi {v} licence is SIZE-LIMITED (fails at {limit:,} "
                f"binaries).\n"
                f"  !! One binary per enumerated route: instances with more "
                f"columns than that\n  !! cannot be solved by this licence.")
        if REQUIRE_SOLVER:
            raise SystemExit(
                head + "\n  !! REQUIRE_SOLVER=True, so those instances would abort "
                       "rather than\n  !! silently switch solver and corrupt the timing "
                       "column.\n  !! Fix one of: free academic licence "
                       "(gurobi.com/academia) | SOLVER='highs'\n  !!              | "
                       "REQUIRE_SOLVER=False to accept a mixed-solver timing column.")
        print(head + "\n  !! REQUIRE_SOLVER=False -> those instances fall back to "
                     "HiGHS and are\n  !! reported separately; do NOT quote a single "
                     "s/inst from this run.")
    return "gurobi"


def _job(a):
    i, C, R, m, cap, lam, threads = a
    t0 = time.perf_counter()
    try:
        res = solve_exact(C, R, m, cap, lam, SOLVER, threads)
    except MemoryError as e:
        return i, {"err": f"enumeration: {e}"}, None
    except RuntimeError as e:
        return i, {"err": f"solver: {e}"}, None
    ta = time.perf_counter()
    au = audit(C, R, res["routes"], m, cap, len(C) - 1)
    res["t_audit"] = time.perf_counter() - ta
    res["t_wall"] = time.perf_counter() - t0
    return i, au, res


def _tick(k, N, t0):
    step = max(1, N // 20)
    if k % step == 0 or k == N:
        el = time.time() - t0
        print(f"  {k}/{N}  {el/60:.1f} min  eta {el/k*(N-k)/60:.1f} min", flush=True)


def _stat(name, v, unit="s"):
    v = v[~np.isnan(v)]
    if not len(v):
        return f"  {name:14} : -"
    return (f"  {name:14} : mean {v.mean():7.2f}{unit}  p50 {np.median(v):7.2f}{unit}"
            f"  p90 {np.percentile(v,90):7.2f}{unit}  max {v.max():7.2f}{unit}")


def main():
    import multiprocessing as mp
    coords, rho, cfg = load_test_set(TEST)
    n, m, cap, lam = cfg["n"], cfg["m"], cfg["cap"], cfg["lam"]
    N = min(N_INST, coords.size(0))
    C = coords[:N].numpy().astype(np.float64)
    R = rho[:N].numpy().astype(np.float64)
    threads = THREADS or max(1, (mp.cpu_count() or JOBS) // max(1, JOBS))

    print(f"{METHOD} | n={n} m={m} cap={cap} kappa={m*cap/n:.2f} lam={lam:g} "
          f"beta={cfg.get('beta')}")
    print(f"  {N} instances, jobs={JOBS}, threads/solve={threads}, "
          f"gap target={MIP_GAP:g}, time limit={TIME_LIMIT:g}s")
    print(f"  test={TEST}")
    _probe_licence(SOLVER, JOBS)
    if JOBS > 1:
        print(f"  !! JOBS={JOBS}: per-instance times below are CONTENDED and not "
              f"reportable.\n  !! Re-run ~32 instances at JOBS=1 for the s/inst "
              f"that goes in the paper.")
    print()

    jobs = [(i, C[i], R[i], m, cap, lam, threads) for i in range(N)]
    served = np.full(N, np.nan)
    dist = np.full(N, np.nan)
    bound = np.full(N, np.nan)
    ncols = np.full(N, np.nan)
    t_enum = np.full(N, np.nan)
    t_mip = np.full(N, np.nan)
    t_audit = np.full(N, np.nan)
    t_wall = np.full(N, np.nan)
    proven = np.zeros(N, bool)
    solver_of = [None] * N
    errs = {}
    bad = 0
    t0 = time.time()

    def take(i, au, res):
        nonlocal bad
        if res is None or au.get("err"):
            bad += 1
            e = (au or {}).get("err", "?")
            errs[i] = e
            print(f"  !! instance {i}: {e}", flush=True)
            return
        served[i] = au["served"]
        dist[i] = au["dist"]
        bound[i] = res["bound"]
        ncols[i] = res["cols"]
        t_enum[i] = res["t_enum"]
        t_mip[i] = res["t_mip"]
        t_audit[i] = res["t_audit"]
        t_wall[i] = res["t_wall"]
        proven[i] = res["status"] == "OPTIMAL"
        solver_of[i] = res["solver"]

    if JOBS > 1:
        with mp.Pool(JOBS) as pool:
            for k, (i, au, res) in enumerate(pool.imap_unordered(_job, jobs), 1):
                take(i, au, res)
                _tick(k, N, t0)
    else:
        for k, a in enumerate(jobs, 1):
            i, au, res = _job(a)
            take(i, au, res)
            _tick(k, N, t0)

    cost = dist + lam * (n - served)
    el = time.time() - t0
    ok = int(np.isfinite(served).sum())
    mix = {}
    for s in solver_of:
        if s:
            mix[s] = mix.get(s, 0) + 1

    print(f"\n=== {METHOD}  ({ok}/{N} instances solved) ===")
    print(f"  solver         : " + ", ".join(f"{k} x{v}" for k, v in sorted(mix.items())))
    print(f"  served         : {np.nanmean(served):.3f} / {n} "
          f"= {100*np.nanmean(served)/n:.2f}%")
    print(f"  all-served     : {100*np.nanmean(served == n):.1f}% of instances")
    print(f"  distance       : {np.nanmean(dist):.4f}")
    print(f"  OPTIMAL cost   : {np.nanmean(cost):.4f}   (dist + {lam:g} * unserved)")
    print(f"  proven optimal : {int(proven.sum())}/{ok}")
    if int(proven.sum()) < ok:
        g = (cost - bound) / np.maximum(np.abs(cost), 1e-9)
        print(f"    worst remaining gap on the rest: {100*np.nanmax(g):.3f}%")
    print(f"  columns/inst   : mean {np.nanmean(ncols):.0f}  p90 "
          f"{np.nanpercentile(ncols,90):.0f}  max {np.nanmax(ncols):.0f}   "
          f"(of C({n},<={cap}) ~ {sum(math.comb(n,k) for k in range(1,cap+1)):,})")
    print(f"  audit failures : {bad}" + ("   <-- CHECK" if bad else "   ok"))
    print()
    print(_stat("t_enum", t_enum))
    print(_stat("t_mip", t_mip))
    print(_stat("t_audit", t_audit))
    print(_stat("t_total", t_wall))
    frac = np.nansum(t_enum) / max(np.nansum(t_wall), 1e-9)
    print(f"  enumeration is {100*frac:.0f}% of the work; the MIP is "
          f"{100*np.nansum(t_mip)/max(np.nansum(t_wall),1e-9):.0f}%")
    print(f"  wall           : {el/60:.1f} min at JOBS={JOBS} "
          f"({N/max(el/60,1e-9):.1f} inst/min)")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    blob = {
        "config": {"n": n, "m": m, "cap": cap, "kappa": cfg.get("kappa"),
                   "mode": cfg.get("mode"), "lam": lam,
                   "T_horizon": cfg.get("T_horizon"), "beta": cfg.get("beta"),
                   "soft": False, "mu": None, "ckpt": "exact_setpack",
                   "eval_n": n, "trained_n": None, "n_inst": int(N),
                   "seed": 99999, "test": TEST,
                   "solver": SOLVER, "solver_mix": mix,
                   "require_solver": REQUIRE_SOLVER,
                   "jobs": JOBS, "threads_per_solve": threads,
                   "timing_contended": JOBS > 1,
                   "proven_optimal": int(proven.sum()),
                   "mean_columns": float(np.nanmean(ncols)),
                   "wall_sec": el,
                   "t_enum_mean": float(np.nanmean(t_enum)),
                   "t_mip_mean": float(np.nanmean(t_mip)),
                   "t_total_mean": float(np.nanmean(t_wall)),
                   "errors": errs},
        "methods": {METHOD: {"served": served.tolist(), "dist": dist.tolist(),
                             "cost": cost.tolist(),
                             "dead": np.zeros(N).tolist(),
                             "bound": bound.tolist(),
                             "proven": proven.tolist(),
                             "cols": ncols.tolist(),
                             "t_enum": t_enum.tolist(),
                             "t_mip": t_mip.tolist(),
                             "t_audit": t_audit.tolist(),
                             "t_total": t_wall.tolist(),
                             "solver_of": solver_of,
                             "viol": int(bad)}},
        # the block arp_compare.py looks for to switch on its gap columns
        "exact": {"served": served.tolist(), "dist": dist.tolist()},
    }
    with open(OUT, "w") as fh:
        json.dump(blob, fh, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()