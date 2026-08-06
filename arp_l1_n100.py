"""
arp_l1_n100.py  |  L1 不剪枝穷举在 n=100 上还剩多少余地
========================================================
n=50 上穷举只要几分钟,不是意外,是 cap=5 的直接后果:

    路线空间 = C(n,<=cap) = Theta(n^cap)        <- 多项式
    若容量不设限          = 2^n                  <- 指数

    n=50 :  C(50,<=5) =      2,369,935     vs  2^50 = 1.13e15   (差 4.8e8 倍)
    n=100:  C(100,<=5)=     79,375,495     vs  2^100= 1.27e30

n 翻倍,穷举空间涨 33.5 倍(n^5 的直接体现),而剪枝版只涨 ~9 倍(实测
beta=0.25 时列数 1,391 -> 12,460)。所以**剪枝的相对优势随 n 增大**,
这条趋势本身就是论文里"结构可利用性"的量化证据。

两种模式
--------
  MODE="estimate"  只对每个 k 层测前 PROBE 个子集的速率,按 C(n,k) 加权外推。
                   一分钟出数,告诉你全量要跑多久,再决定要不要投。
                   tour_duration 的开销只取决于 k(排列数固定),与几何无关,
                   所以这个外推是准的,不是拍脑袋。
  MODE="full"      真跑完 79,375,495 个子集,并断言列集与剪枝版逐条相同。
                   按 n=50 的斜率外推大约 2-4 小时/实例,请用 nohup 挂后台。

用法:改 EDIT THIS,然后 python arp_l1_n100.py
"""
import itertools
import json
import math
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from arp_data import ARPConfig, make_test_set
import arp_exact as AX

# ======================================== EDIT THIS
N          = 100
BETA       = 0.35
CAP        = 5
KAPPA      = 1.00
INST       = 0             # 用冻结流里的第几个实例(seed 99999)
MODE       = "estimate"    # "estimate" | "full"
PROBE      = 200_000       # estimate 模式下每个 k 层测多少个子集
RUN_PRUNED = True          # 先跑剪枝版拿到答案和对照(n=100/beta=0.35 约几分钟)
SOLVER     = "gurobi"      # "gurobi" | "highs"
TIME_LIMIT = 3600.0
MIP_GAP    = 0.0
OUT        = "./result/n100/l1_n100_b035.json"
# ==================================================

TOL = 1e-9


def enumerate_pruned_counted(D, rho, n, cap):
    cols, seen = [], [0]

    def dfs(S, mn):
        start = S[-1] + 1 if S else 1
        for j in range(start, n + 1):
            m2 = min(mn, rho[j])
            S2 = S + [j]
            seen[0] += 1
            d = AX.tour_duration(D, S2)
            if d > m2 + TOL:
                continue
            cols.append((tuple(S2), d))
            if len(S2) < cap:
                dfs(S2, m2)

    dfs([], math.inf)
    return cols, seen[0]


def probe_unpruned_rate(D, rho, n, cap, probe):
    """逐层测速率并外推。tour_duration 的成本只随 k 变(k! /2 个排列),
    层内均匀,所以按 C(n,k) 加权求和即可。"""
    rows = []
    for k in range(1, cap + 1):
        Ck = math.comb(n, k)
        p = min(Ck, probe)
        it = itertools.combinations(range(1, n + 1), k)
        t0 = time.perf_counter()
        cnt = 0
        for S in it:
            AX.tour_duration(D, list(S))
            min(rho[j] for j in S)
            cnt += 1
            if cnt >= p:
                break
        dt = time.perf_counter() - t0
        per = dt / max(cnt, 1)
        rows.append({"k": k, "Ck": Ck, "probed": cnt, "sec_per_subset": per,
                     "est_sec": per * Ck})
    return rows


def enumerate_unpruned_full(D, rho, n, cap, report_every=5_000_000):
    cols, seen, t0 = [], 0, time.perf_counter()
    for k in range(1, cap + 1):
        Ck = math.comb(n, k)
        print(f"    k={k}  C({n},{k})={Ck:,}", flush=True)
        for S in itertools.combinations(range(1, n + 1), k):
            seen += 1
            d = AX.tour_duration(D, list(S))
            if d <= min(rho[j] for j in S) + TOL:
                cols.append((S, d))
            if seen % report_every == 0:
                el = time.perf_counter() - t0
                print(f"      {seen:,} examined  {el/60:.1f} min  "
                      f"{seen/el:,.0f} subsets/s  {len(cols):,} feasible", flush=True)
    return cols, seen


def main():
    cfg = ARPConfig(n=N, cap=CAP, kappa=KAPPA, mode="slack",
                    beta=BETA, width_rel=0.375, lam=100.0)
    blob = make_test_set(cfg, INST + 1, seed=99999)
    C = blob["coords"][INST].numpy().astype(np.float64)
    R = blob["rho"][INST].numpy().astype(np.float64)
    n, m, cap, lam = cfg.n, cfg.m, cfg.cap, cfg.lam
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    total = sum(math.comb(n, k) for k in range(1, cap + 1))

    print(f"L1 @ n={n} | m={m} cap={cap} beta={BETA} kappa={KAPPA} lam={lam:g}")
    print(f"  T_ref={cfg.T_ref:.4f}  sigma~U[{cfg.sigma_lo:.3f},{cfg.sigma_hi:.3f}]")
    print(f"  instance #{INST} of the seed-99999 stream, MODE={MODE}")
    print(f"  C({n},<={cap}) = {total:,}   "
          f"(n=50 was {sum(math.comb(50,k) for k in range(1,cap+1)):,}, "
          f"x{total/sum(math.comb(50,k) for k in range(1,cap+1)):.1f})")
    print(f"  若容量不设限则为 2^{n} = {2.0**n:.2e}\n")
    out = {"n": n, "m": m, "cap": cap, "beta": BETA, "kappa": KAPPA,
           "inst": INST, "mode": MODE, "total_subsets": total}

    cols_p = None
    if RUN_PRUNED:
        print("剪枝 DFS ...", flush=True)
        t0 = time.perf_counter()
        cols_p, seen_p = enumerate_pruned_counted(D, R, n, cap)
        tp = time.perf_counter() - t0
        out.update(t_pruned=tp, seen_pruned=seen_p, cols_pruned=len(cols_p))
        print(f"  examined {seen_p:,} 个子集 ({100*seen_p/total:.4f}% 的全空间)")
        print(f"  feasible {len(cols_p):,} 列")
        print(f"  {tp:.1f}s\n")

    if MODE == "estimate":
        print(f"不剪枝速率外推(每层探 {PROBE:,} 个)...", flush=True)
        rows = probe_unpruned_rate(D, R, n, cap, PROBE)
        out["probe"] = rows
        print(f"{'k':>3} {'C(n,k)':>14} {'probed':>10} {'us/subset':>11} {'est':>12}")
        for r in rows:
            e = r["est_sec"]
            s = f"{e:.1f}s" if e < 90 else (f"{e/60:.1f}min" if e < 5400 else f"{e/3600:.2f}h")
            print(f"{r['k']:>3} {r['Ck']:>14,} {r['probed']:>10,} "
                  f"{1e6*r['sec_per_subset']:>11.2f} {s:>12}")
        est = sum(r["est_sec"] for r in rows)
        out["est_unpruned_sec"] = est
        print(f"\n  不剪枝全量估计 : {est/60:.1f} min = {est/3600:.2f} h  (单实例,单核)")
        if RUN_PRUNED:
            print(f"  剪枝实测       : {out['t_pruned']:.1f}s")
            print(f"  比值           : {est/out['t_pruned']:,.0f}x "
                  f"(搜索量比 {total/out['seen_pruned']:,.0f}x)")
        print(f"\n  要真跑就把 MODE 改成 \"full\",建议 nohup 挂后台")
    else:
        print(f"不剪枝全量枚举 {total:,} 个子集 ...", flush=True)
        t0 = time.perf_counter()
        cols_u, seen_u = enumerate_unpruned_full(D, R, n, cap)
        tu = time.perf_counter() - t0
        out.update(t_unpruned=tu, seen_unpruned=seen_u, cols_unpruned=len(cols_u))
        print(f"  {tu/60:.1f} min,feasible {len(cols_u):,} 列")
        if cols_p is not None:
            da = {S: d for S, d in cols_p}
            db = {S: d for S, d in cols_u}
            same = set(da) == set(db) and all(
                abs(da[S] - db[S]) <= 1e-9 for S in da)
            out["identical"] = bool(same)
            print(f"  列集与剪枝版逐条相同 : {same}"
                  + ("   <-- 剪枝无损" if same else "   <-- !! 剪枝有 BUG"))
            print(f"  加速比 : {tu/out['t_pruned']:.0f}x")

    cols = cols_p if cols_p is not None else cols_u
    if cols is not None:
        print(f"\nset packing ({SOLVER}, {len(cols):,} 列) ...", flush=True)
        AX._probe_licence(SOLVER, 1)
        fn = AX._solve_gurobi if SOLVER == "gurobi" else AX._solve_highs
        t0 = time.perf_counter()
        try:
            sel, status, obj, bound = fn(cols, n, m, lam, 0, TIME_LIMIT, MIP_GAP)
            tm = time.perf_counter() - t0
            routes = [list(S) for S, _ in (sel or [])]
            au = AX.audit(C, R, routes, m, cap, n)
            out.update(t_mip=tm, status=status, served=au["served"],
                       dist=au["dist"], audit_err=au["err"], obj=obj, bound=bound)
            print(f"  status {status}  t_mip {tm:.2f}s")
            print(f"  served {au['served']}/{n} = {100*au['served']/n:.2f}%  "
                  f"dist {au['dist']:.4f}  cost {au['dist']+lam*(n-au['served']):.4f}")
            print(f"  audit  {au['err'] or 'ok'}")
        except Exception as e:
            out["mip_err"] = f"{type(e).__name__}: {e}"
            print(f"  !! MIP failed: {e}")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
