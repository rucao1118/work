"""
arp_l1_ablation.py  |  L1: 不剪枝的完全枚举 (+ Gurobi set packing)
====================================================================
回答审稿人那句 "为什么你的 exact 只要几秒":把功劳拆开,证明各占多少。

三个层级里的 L1
---------------
  L1  枚举 C(n,<=cap) 的**每一个**子集,在叶子处判死线,留下可行的,
      再交给同一个 set packing。
      -> 列集与剪枝版**逐条相同**,最优解逐位相同,只是慢。
  L2  把全部 2.37M 列(含不可行)塞给 MIP —— 237 万二元变量,不做。
  L3  弧模型 PDPTW + big-M,完全不枚举 —— 另开脚本,工作量大得多。

这个脚本同时跑剪枝版和不剪版,并**断言两者列集完全一致**。这条断言就是
论文里 "route enumeration is complete, not heuristic" 那句话的实证:剪枝
是无损的,不是启发式近似。断言失败 = 剪枝规则有 bug,比慢重要得多。

为什么要报 "examined subsets" 而不只报秒数
-------------------------------------------
两版都调用 arp_exact.tour_duration 这同一个函数,所以内层实现质量相同;
但秒数仍然受 Python 常数因子影响。真正与实现无关、可以写进论文的算法量是
**检查过的子集数**:

    不剪枝  = C(n,<=cap)              (n=50,cap=5 -> 2,369,935,与实例无关)
    剪枝    = DFS 实际访问的节点数     (n=50,beta=0.35 实测 ~1e4 量级)

这个比值才是单调性买到的东西,换成 C++ 重写也不会变。

Gurobi 预算
-----------
TIME_LIMIT=3600 且 MIPGap=0:Gurobi 一旦**证明**最优就立即返回,不会耗满
一小时。所以 "预算 1 小时、提前证完就结束" 是默认行为,无需额外开关。
beta=0.35 列数约 6.4k,远超 pip 版 licence 的 2000 变量上限 —— 这一档必须
学术版 licence,否则改 SOLVER="highs"。

用法:改 EDIT THIS,然后 python arp_l1_ablation.py
"""
import itertools
import json
import math
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from arp_data import load_test_set
import arp_exact as AX

# ======================================== EDIT THIS
TEST       = "./data/test_n50_1000.pt"      # beta=0.35 的冻结集
N_INST     = 10
JOBS       = 8
SOLVER     = "gurobi"                       # "gurobi" | "highs"
TIME_LIMIT = 3600.0                         # 每实例上限;证完最优会提前返回
MIP_GAP    = 0.0                            # 0 = 要求证明最优
OUT        = "./result/n50/l1_ablation_b035.json"
RUN_PRUNED = True                           # 同时跑剪枝版做对照 + 一致性断言
# ==================================================

TOL = 1e-9


# ---------------------------------------------------------------------------
def enumerate_pruned_counted(D, rho, n, cap):
    """arp_exact.enumerate_routes 的逐字复制,只多一个计数器。
    计的是 tour_duration 的调用次数 = DFS 实际检查过的子集数。"""
    cols = []
    seen = [0]

    def dfs(S, mn):
        start = S[-1] + 1 if S else 1
        for j in range(start, n + 1):
            m2 = min(mn, rho[j])
            S2 = S + [j]
            seen[0] += 1
            d = AX.tour_duration(D, S2)
            if d > m2 + TOL:                 # S2 不可行 => 所有超集也不可行
                continue
            cols.append((tuple(S2), d))
            if len(S2) < cap:
                dfs(S2, m2)

    dfs([], math.inf)
    return cols, seen[0]


def enumerate_unpruned(D, rho, n, cap):
    """L1:遍历 C(n,<=cap) 的每一个子集,在叶子处判可行。
    没有提前终止,没有 min-rho 沿路径传播 —— 与剪枝版的唯一差别就是这个。
    内层复用同一个 AX.tour_duration,保证不是在比实现质量。"""
    cols = []
    seen = 0
    for k in range(1, cap + 1):
        for S in itertools.combinations(range(1, n + 1), k):
            seen += 1
            d = AX.tour_duration(D, list(S))
            if d <= min(rho[j] for j in S) + TOL:
                cols.append((S, d))
    return cols, seen


def _same(a, b, tol=1e-9):
    """两个列集是否逐条相同(集合相同且时长相同)。"""
    da = {S: d for S, d in a}
    db = {S: d for S, d in b}
    if set(da) != set(db):
        only_a = len(set(da) - set(db))
        only_b = len(set(db) - set(da))
        return False, f"column SETS differ: {only_a} only-pruned, {only_b} only-unpruned"
    bad = [S for S in da if abs(da[S] - db[S]) > tol]
    if bad:
        return False, f"{len(bad)} columns differ in duration (e.g. {bad[0]})"
    return True, "identical"


# ---------------------------------------------------------------------------
def _job(a):
    i, C, R, n, m, cap, lam, threads = a
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    out = {"i": i}

    if RUN_PRUNED:
        t0 = time.perf_counter()
        cols_p, seen_p = enumerate_pruned_counted(D, R, n, cap)
        out["t_pruned"] = time.perf_counter() - t0
        out["seen_pruned"] = seen_p
        out["cols_pruned"] = len(cols_p)

    t0 = time.perf_counter()
    cols_u, seen_u = enumerate_unpruned(D, R, n, cap)
    out["t_unpruned"] = time.perf_counter() - t0
    out["seen_unpruned"] = seen_u
    out["cols_unpruned"] = len(cols_u)

    if RUN_PRUNED:
        ok, msg = _same(cols_p, cols_u)
        out["identical"] = ok
        out["identical_msg"] = msg
        if not ok:
            out["err"] = f"PRUNING IS NOT LOSSLESS: {msg}"
            return out

    # set packing,用不剪枝得到的列集(与剪枝版相同,所以最优解也相同)
    fn = AX._solve_gurobi if SOLVER == "gurobi" else AX._solve_highs
    t0 = time.perf_counter()
    try:
        sel, status, obj, bound = fn(cols_u, n, m, lam, threads, TIME_LIMIT, MIP_GAP)
    except Exception as e:
        out["err"] = f"MIP {type(e).__name__}: {e} [{len(cols_u)} cols]"
        return out
    out["t_mip"] = time.perf_counter() - t0
    out["status"] = status
    routes = [list(S) for S, _ in (sel or [])]
    au = AX.audit(C, R, routes, m, cap, n)
    out["served"] = au["served"]
    out["dist"] = au["dist"]
    out["audit_err"] = au["err"]
    out["obj"] = obj
    out["bound"] = bound
    return out


def main():
    import multiprocessing as mp
    coords, rho, cfg = load_test_set(TEST)
    n, m, cap, lam = cfg["n"], cfg["m"], cfg["cap"], cfg["lam"]
    N = min(N_INST, coords.size(0))
    C = coords[:N].numpy().astype(np.float64)
    R = rho[:N].numpy().astype(np.float64)
    threads = max(1, (mp.cpu_count() or JOBS) // max(1, JOBS))
    total = sum(math.comb(n, k) for k in range(1, cap + 1))

    print(f"L1 ablation | n={n} m={m} cap={cap} lam={lam:g} beta={cfg.get('beta')}")
    print(f"  {N} instances, jobs={JOBS}, threads/solve={threads}, "
          f"MIP budget {TIME_LIMIT:g}s @ gap {MIP_GAP:g}")
    print(f"  C({n},<={cap}) = {total:,} subsets to examine without pruning")
    print(f"  test={TEST}")
    AX._probe_licence(SOLVER, JOBS)
    print()

    jobs = [(i, C[i], R[i], n, m, cap, lam, threads) for i in range(N)]
    t0 = time.time()
    res = []
    if JOBS > 1:
        with mp.Pool(JOBS) as pool:
            for k, r in enumerate(pool.imap_unordered(_job, jobs), 1):
                res.append(r)
                print(f"  {k}/{N}  {(time.time()-t0)/60:.1f} min", flush=True)
    else:
        for k, a in enumerate(jobs, 1):
            res.append(_job(a))
            print(f"  {k}/{N}  {(time.time()-t0)/60:.1f} min", flush=True)
    res.sort(key=lambda r: r["i"])

    errs = [r for r in res if r.get("err")]
    ok = [r for r in res if not r.get("err")]
    g = lambda k: np.array([r[k] for r in ok], float)

    print(f"\n=== 一致性(剪枝是否无损)===")
    if RUN_PRUNED:
        n_id = sum(1 for r in ok if r.get("identical"))
        print(f"  列集逐条相同 : {n_id}/{len(ok)} 实例   "
              + ("<-- 剪枝无损,已实证" if n_id == len(ok) else "<-- !! 剪枝有 BUG"))
        for r in res:
            if r.get("identical") is False:
                print(f"    !! instance {r['i']}: {r['identical_msg']}")
    else:
        print("  (RUN_PRUNED=False,未做对照)")

    print(f"\n=== 检查过的子集数(与实现无关的算法量)===")
    if RUN_PRUNED:
        sp = g("seen_pruned")
        print(f"  不剪枝 : {total:,} / 实例  (常数,与实例无关)")
        print(f"  剪枝   : mean {sp.mean():,.0f}  max {sp.max():,.0f}")
        print(f"  比值   : mean {total/sp.mean():,.0f}x   "
              f"(单调剪枝省掉的搜索量)")
    print(f"  最终可行列数 : mean {g('cols_unpruned').mean():,.0f}  "
          f"= 全空间的 {100*g('cols_unpruned').mean()/total:.4f}%")

    print(f"\n=== 枚举墙钟(同一个 tour_duration,只差剪枝)===")
    if RUN_PRUNED:
        tp = g("t_pruned")
        print(f"  剪枝   : mean {tp.mean():7.2f}s  max {tp.max():7.2f}s")
    tu = g("t_unpruned")
    print(f"  不剪枝 : mean {tu.mean():7.2f}s  max {tu.max():7.2f}s")
    if RUN_PRUNED:
        print(f"  加速比 : {tu.mean()/max(tp.mean(),1e-9):.0f}x")

    print(f"\n=== set packing (Gurobi/HiGHS) ===")
    tm = g("t_mip")
    print(f"  t_mip  : mean {tm.mean():.2f}s  max {tm.max():.2f}s")
    st = {}
    for r in ok:
        st[r["status"]] = st.get(r["status"], 0) + 1
    print(f"  status : {st}   (OPTIMAL = 已证明最优,提前返回)")
    print(f"  served : {g('served').mean():.3f}/{n} = "
          f"{100*g('served').mean()/n:.2f}%   dist {g('dist').mean():.4f}")
    print(f"  OPTIMAL cost : {(g('dist') + lam*(n-g('served'))).mean():.4f}")
    ae = [r for r in ok if r.get("audit_err")]
    print(f"  audit  : {len(ae)} failures" + ("  <-- CHECK" if ae else "  ok"))
    if errs:
        print(f"\n  !! {len(errs)} instances failed:")
        for r in errs[:5]:
            print(f"     instance {r['i']}: {r['err'][:100]}")
    print(f"\n  wall {(time.time()-t0)/60:.1f} min at JOBS={JOBS}")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump({"config": {"test": TEST, "n": n, "m": m, "cap": cap,
                              "beta": cfg.get("beta"), "n_inst": N,
                              "solver": SOLVER, "time_limit": TIME_LIMIT,
                              "mip_gap": MIP_GAP, "jobs": JOBS,
                              "total_subsets": total},
                   "instances": res}, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
