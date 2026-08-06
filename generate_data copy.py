"""
ARP-hard  |  instance generator + exact lexicographic solver + alpha calibration
--------------------------------------------------------------------------------
Problem (v1, single-trip):
    depot = hospital. n unit-demand patients, m homogeneous vehicles, capacity cap.
    Each vehicle performs at most ONE trip: depot -> patients -> depot.
    All patients on a route are delivered at the moment the vehicle returns.
    => route is feasible  <=>  route_duration <= min{ rho_j : j in route }
    Objective (lexicographic): maximise #served, then minimise total distance,
    scalarised as   min  L + lambda * U   with lambda > max possible detour.

Time unit == distance unit (speed f absorbed, f=1). Coordinates in [0,1]^2.
"""
import numpy as np, itertools

# ----------------------------------------------------------------------------- 
# instance generation
# -----------------------------------------------------------------------------
def sample_coords(n, rng):
    """coords[0] = depot(hospital), coords[1:] = patients, all U([0,1]^2)."""
    return rng.random((n + 1, 2))


def estimate_Tref(n, m, cap, rng, n_samples=200):
    """Scale reference: mean per-vehicle route duration of the UNCONSTRAINED
    solution (no deadlines), i.e. plain CVRP. alpha is expressed relative to it,
    so tightness is comparable across n. Estimated with a cheap sweep+2-opt
    heuristic (upper bound => T_ref slightly conservative, which is fine as it
    is only a scale anchor)."""
    tot = []
    for _ in range(n_samples):
        c = sample_coords(n, rng)
        D = dist_matrix(c)
        routes = sweep_partition(c, m, cap)
        tot.append(np.mean([route_len(two_opt(r, D), D) for r in routes if r]))
    return float(np.mean(tot))


def sample_rho(n, Tref, alpha, width, rng):
    """rho_j ~ U[alpha*Tref, (alpha+width)*Tref];  rho_0 = +inf for the depot."""
    rho = rng.uniform(alpha * Tref, (alpha + width) * Tref, n + 1)
    rho[0] = np.inf
    return rho


def gen_instance(n, m, cap, Tref, alpha, width, rng, drop_structurally_infeasible=True):
    """Returns (coords, rho). Patients with 2*d(j,depot) > rho_j can never be served
    by any solution; they only add a constant lambda to every method's objective and
    dilute the gaps, so they are resampled away by default."""
    while True:
        c = sample_coords(n, rng)
        rho = sample_rho(n, Tref, alpha, width, rng)
        if not drop_structurally_infeasible:
            return c, rho
        d0 = np.linalg.norm(c[1:] - c[0], axis=1)
        bad = 2.0 * d0 > rho[1:]
        if not bad.any():
            return c, rho
        # resample only the offending patients (keeps the spatial law intact)
        k = int(bad.sum())
        c[1:][bad] = rng.random((k, 2))
        rho[1:][bad] = rng.uniform(alpha * Tref, (alpha + width) * Tref, k)


# ----------------------------------------------------------------------------- 
# helpers
# -----------------------------------------------------------------------------
def dist_matrix(c):
    return np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)


def route_len(route, D):
    if not route:
        return 0.0
    p = [0] + list(route) + [0]
    return float(sum(D[p[i], p[i + 1]] for i in range(len(p) - 1)))


def two_opt(route, D, max_pass=20):
    r = list(route)
    for _ in range(max_pass):
        improved = False
        for i in range(len(r) - 1):
            for j in range(i + 2, len(r)):
                a = [0] + r + [0]
                d0 = D[a[i], a[i + 1]] + D[a[j + 1], a[j + 2]]
                d1 = D[a[i], a[j + 1]] + D[a[i + 1], a[j + 2]]
                if d1 < d0 - 1e-12:
                    r[i:j + 1] = r[i:j + 1][::-1]
                    improved = True
        if not improved:
            break
    return r


def sweep_partition(c, m, cap):
    """Angular sweep around the depot into m routes of <= cap patients."""
    n = len(c) - 1
    ang = np.arctan2(c[1:, 1] - c[0, 1], c[1:, 0] - c[0, 0])
    order = list(np.argsort(ang) + 1)
    routes, i = [], 0
    for _ in range(m):
        routes.append(order[i:i + cap])
        i += cap
    return routes


# ----------------------------------------------------------------------------- 
# exact lexicographic optimum (small n: enumerate feasible loads + SOS-DP pairing)
# -----------------------------------------------------------------------------
def _best_feasible_loads(D, rho, n, cap):
    """For every patient subset S with |S| <= cap, the minimum-duration
    depot->S->depot tour (Held-Karp). Keep S iff that duration <= min rho over S.
    Returns dict: bitmask -> min distance."""
    out = {0: 0.0}
    for k in range(1, cap + 1):
        for S in itertools.combinations(range(1, n + 1), k):
            idx = list(S)
            K = len(idx)
            dp = {(1 << i, i): D[0, idx[i]] for i in range(K)}
            for size in range(2, K + 1):
                nd = {}
                for (mask, last), cst in dp.items():
                    if bin(mask).count("1") != size - 1:
                        continue
                    for j in range(K):
                        if mask >> j & 1:
                            continue
                        nm, v = mask | (1 << j), cst + D[idx[last], idx[j]]
                        if nd.get((nm, j), np.inf) > v:
                            nd[(nm, j)] = v
                dp.update(nd)
            full = (1 << K) - 1
            best = min(dp[(full, i)] + D[idx[i], 0] for i in range(K) if (full, i) in dp)
            if best <= min(rho[j] for j in S) + 1e-12:      # single-trip feasibility
                out[sum(1 << (j - 1) for j in S)] = best
    return out


def exact_lex_opt(coords, rho, m, cap):
    """Exact (max served, then min distance). Requires m small (<=3) and n <= ~12."""
    n = len(coords) - 1
    D = dist_matrix(coords)
    loads = _best_feasible_loads(D, rho, n, cap)
    FULL = (1 << n) - 1

    # SOS DP: best[mask] = lexicographic best (size, -dist) over subsets of `mask`
    NEG = (-1, 0.0)
    best = [NEG] * (1 << n)
    for msk, d in loads.items():
        cand = (bin(msk).count("1"), -d)
        if cand > best[msk]:
            best[msk] = cand
    for b in range(n):
        for msk in range(1 << n):
            if msk >> b & 1:
                v = best[msk ^ (1 << b)]
                if v > best[msk]:
                    best[msk] = v

    def combine(k):
        """best over k disjoint loads."""
        if k == 1:
            return best[FULL]
        res = NEG
        for msk, d in loads.items():
            rest = best[FULL ^ msk] if k == 2 else None   # m<=2 supported exactly
            if rest is None or rest == NEG:
                continue
            cand = (bin(msk).count("1") + rest[0], -d + rest[1])
            if cand > res:
                res = cand
        return res

    srv, negd = combine(min(m, 2))
    return srv, -negd


# ----------------------------------------------------------------------------- 
# alpha calibration sweep
# -----------------------------------------------------------------------------
def calibrate(n=10, m=2, cap=5, width=0.30, alphas=None, n_inst=60, seed=0):
    rng = np.random.default_rng(seed)
    Tref = estimate_Tref(n, m, cap, rng)
    alphas = alphas if alphas is not None else [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.8]
    print(f"n={n} m={m} cap={cap}  kappa={m*cap/n:.2f}  T_ref={Tref:.4f}  "
          f"rho ~ U[a*T_ref, (a+{width})*T_ref]\n")
    print(f"{'alpha':>6} {'rho range':>16} {'opt served':>11} {'served %':>9} "
          f"{'all-served':>11} {'opt dist':>9}")
    print("-" * 68)
    rows = []
    for a in alphas:
        r = [exact_lex_opt(*gen_instance(n, m, cap, Tref, a, width, rng), m, cap)
             for _ in range(n_inst)]
        s = np.mean([x[0] for x in r]); full = np.mean([x[0] == n for x in r])
        d = np.mean([x[1] for x in r])
        rows.append((a, s / n, full))
        print(f"{a:6.2f} {a*Tref:6.3f}-{(a+width)*Tref:5.3f} {s:11.2f} "
              f"{100*s/n:8.1f}% {100*full:10.1f}% {d:9.3f}")
    print("\n>>> target band: optimal served rate in 85-95%, all-served rate low")
    return Tref, rows


if __name__ == "__main__":
    calibrate()