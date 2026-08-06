"""
Exact beta re-calibration for the slack-deadline generator.

Replaces the OR-Tools-30s reference used in the original scan, which
under-estimates the optimal served count at n=50 by 7-10 percentage points.
The exact optimum is the true servability ceiling, so the 85-95% target band
should be judged against THIS, not against a heuristic.

Requires only numpy / scipy / torch (HiGHS ships with scipy).
Gurobi is NOT needed; if you have it, it changes nothing except speed.

    python exact_beta_rescan.py                     # default sweep
    python exact_beta_rescan.py --n 50 --betas 0.24 0.26 0.28 --n_inst 128
"""
import argparse, itertools, math, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from arp_data import ARPConfig, make_test_set
from arp_gen import dist_matrix

LAM = 100.0


# ---------------------------------------------------------------- enumeration
def _exact_hk(D, idx):
    """Minimum depot->idx->depot tour, exact Held-Karp. |idx| <= cap (tiny)."""
    K = len(idx)
    dp = {(1 << i, i): D[0, idx[i]] for i in range(K)}
    for msk in range(1, 1 << K):
        for i in range(K):
            if not (msk >> i) & 1:
                continue
            base = dp.get((msk, i))
            if base is None:
                continue
            for j in range(K):
                if (msk >> j) & 1:
                    continue
                nm, nv = msk | (1 << j), base + D[idx[i], idx[j]]
                if nv < dp.get((nm, j), math.inf):
                    dp[(nm, j)] = nv
    FULL = (1 << K) - 1
    return {idx[i]: dp[(FULL, i)] for i in range(K) if (FULL, i) in dp}


def enumerate_feasible_routes(D, rho, cap):
    """Every patient subset S, |S|<=cap, with minTour(S) <= min rho(S).

    Feasibility is ANTI-MONOTONE (adding a patient lengthens the tour and can
    only tighten the binding deadline), so an infeasible node prunes its whole
    subtree. This is what turns C(n,<=cap) into a few thousand columns.
    The resulting column set is COMPLETE -- the set-packing optimum over it is
    the true problem optimum (no pricing, no sampling, no heuristic filter).
    """
    n = len(rho) - 1
    routes, lens = [], []

    def rec(S, hk, minrho):
        tour = min(hk[last] + D[last, 0] for last in hk)
        if tour > minrho + 1e-12:
            return
        routes.append(tuple(S)); lens.append(tour)
        if len(S) == cap:
            return
        for j in range(S[-1] + 1, n + 1):
            Sj = S + [j]
            rec(Sj, _exact_hk(D, Sj), min(minrho, rho[j]))

    for j in range(1, n + 1):
        rec([j], {j: D[0, j]}, rho[j])
    return routes, np.array(lens)


def solve_setpacking(routes, lens, n, m, lam=LAM):
    R = len(routes)
    A = lil_matrix((n + 1, R))
    for r, S in enumerate(routes):
        for j in S:
            A[j - 1, r] = 1.0
        A[n, r] = 1.0                                  # fleet row
    ub = np.ones(n + 1); ub[n] = m
    c = lens - lam * np.array([len(S) for S in routes], float)
    res = milp(c=c, constraints=LinearConstraint(A.tocsr(), -np.inf, ub),
               bounds=Bounds(0, 1), integrality=np.ones(R))
    sel = [r for r in range(R) if res.x[r] > 0.5]
    served = sum(len(routes[r]) for r in sel)
    dist = float(sum(lens[r] for r in sel))
    return served, dist, dist + lam * (n - served), sel


def audit(D, rho, routes, sel, lens):
    """Independent re-check of every chosen route by exhaustive permutation."""
    for r in sel:
        S = routes[r]
        best = min(D[0, p[0]] + sum(D[p[i], p[i + 1]] for i in range(len(p) - 1))
                   + D[p[-1], 0] for p in itertools.permutations(S))
        if abs(best - lens[r]) > 1e-9 or best > min(rho[j] for j in S) + 1e-9:
            return False
    return True


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--cap", type=int, default=5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--betas", type=float, nargs="+",
                    default=[0.20, 0.25, 0.30, 0.35])
    ap.add_argument("--n_inst", type=int, default=128)
    ap.add_argument("--seed", type=int, default=99999)
    ap.add_argument("--band", type=float, nargs=2, default=[85.0, 95.0])
    args = ap.parse_args()

    print(f"EXACT beta calibration   n={args.n} cap={args.cap} kappa={args.kappa}"
          f"   {args.n_inst} instances (seed {args.seed})")
    print(f"target band: {args.band[0]:.0f}-{args.band[1]:.0f}% served, "
          f"and NO fully-served instances\n")
    print(f"{'beta':>6} {'sigma range':>17} {'served':>8} {'served%':>8} "
          f"{'all-srv%':>9} {'cols':>8} {'s/inst':>7}  flag")
    for beta in args.betas:
        cfg = ARPConfig(n=args.n, cap=args.cap, kappa=args.kappa,
                        beta=beta, mode="slack")
        blob = make_test_set(cfg, args.n_inst, seed=args.seed)
        C = blob["coords"].numpy().astype(float)
        Rho = blob["rho"].numpy().astype(float)
        srv, cols, ts, full, bad = [], [], [], 0, 0
        for i in range(args.n_inst):
            D = dist_matrix(C[i]); rho = Rho[i]
            t0 = time.time()
            rt, ln = enumerate_feasible_routes(D, rho, cfg.cap)
            s, d, c, sel = solve_setpacking(rt, ln, args.n, cfg.m)
            ts.append(time.time() - t0); srv.append(s); cols.append(len(rt))
            full += (s == args.n)
            bad += (not audit(D, rho, rt, sel, ln))
        pct = np.mean(srv) / args.n * 100
        flag = ""
        if args.band[0] <= pct <= args.band[1] and full == 0:
            flag = "<-- in band"
        elif full:
            flag = f"({full} instances saturate)"
        if bad:
            flag += f"  !! AUDIT FAILED on {bad}"
        print(f"{beta:>6.2f} {cfg.sigma_lo:>7.3f}-{cfg.sigma_hi:<9.3f} "
              f"{np.mean(srv):>8.3f} {pct:>7.1f}% {full/args.n_inst*100:>8.0f}% "
              f"{np.mean(cols):>8,.0f} {np.mean(ts):>7.1f}  {flag}")


if __name__ == "__main__":
    main()
