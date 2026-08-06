"""
arp_lambda_min.py  |  把 lambda 的选取从"猜"变成"证"
======================================================
目标objective 是标量化的  cost = dist + lambda * U。lambda 必须大到让字典序
成立(先最大化服务数,再最小化距离),否则最优解会为省距离而放弃病人 ——
问题就被悄悄改掉了。但 lambda 又不能过大:POMO 的优势是同实例内起点之间
的 cost 差,起点间服务数差 1 就是 ±lambda,而距离差通常只有 0.1-0.5,
lambda=100 时距离梯度被压低两个数量级,策略学不到路由质量。

精确阈值
--------
设 k* = 最大可服务数,dist*(k) = 恰好服务 k 人时的最小距离。服务 k < k*
的解在标量目标下胜出,当且仅当

    dist*(k) + lambda*(n-k)  <  dist*(k*) + lambda*(n-k*)
    <=>  lambda  <  ( dist*(k*) - dist*(k) ) / (k* - k)

于是

    lambda_min(inst) = max_{k < k*}  ( dist*(k*) - dist*(k) ) / (k* - k)

任何 lambda > lambda_min 都严格保持字典序最优解不变。这个量的含义就是
"最后几个病人的平均边际距离代价"。

实现
----
在同一套枚举列上加一条基数约束 sum |r| z_r = k,对 k = k*, k*-1, ..., k*-KMAX
各解一次纯距离最小化。边际代价通常递增(越靠后的病人越难塞),所以最大值
一般落在 k = k*-1;脚本会报 argmax 的位置,若压在 k*-KMAX 边界上会提示调大
KMAX。

代价:每实例 KMAX+2 个 MIP,列集只枚举一次。n=50 beta=0.25 下约 1-2 s/实例。

用法:改 EDIT THIS,然后 python arp_lambda_min.py
"""
import json
import math
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from arp_data import load_test_set
import arp_exact as AX

# ======================================== EDIT THIS
TEST   = "./data/test_n50_b025_1000.pt"
N_INST = 128
JOBS   = 8
KMAX   = 5                 # 往下扫到 k*-KMAX
SOLVER = "gurobi"          # "gurobi" | "highs"
OUT    = "./result/n50/lambda_min_b025.json"
# ==================================================


def _solve(cols, n, m, lam_obj, threads, card=None, maximise_served=False):
    """在列集上解一个 MIP。
       maximise_served=True -> max sum |r| z_r
       否则 min sum (dur_r - lam_obj*|r|) z_r,可选基数约束 sum|r|z_r == card
    返回 (obj, served, dist) 或 None。"""
    if SOLVER == "gurobi":
        import gurobipy as gp
        from gurobipy import GRB
        with gp.Model(env=AX._grb_env()) as md:
            md.Params.Threads = threads
            md.Params.OutputFlag = 0
            K = len(cols)
            z = md.addVars(K, vtype=GRB.BINARY)
            if maximise_served:
                md.setObjective(gp.quicksum(len(S) * z[k] for k, (S, _) in enumerate(cols)),
                                GRB.MAXIMIZE)
            else:
                md.setObjective(gp.quicksum((d - lam_obj * len(S)) * z[k]
                                            for k, (S, d) in enumerate(cols)), GRB.MINIMIZE)
            cover = [[] for _ in range(n + 1)]
            for k, (S, _) in enumerate(cols):
                for j in S:
                    cover[j].append(k)
            for j in range(1, n + 1):
                md.addConstr(gp.quicksum(z[k] for k in cover[j]) <= 1)
            md.addConstr(gp.quicksum(z[k] for k in range(K)) <= m)
            if card is not None:
                md.addConstr(gp.quicksum(len(cols[k][0]) * z[k] for k in range(K)) == card)
            md.optimize()
            if md.SolCount == 0:
                return None
            sel = [cols[k] for k in range(K) if z[k].X > 0.5]
            return (md.ObjVal, sum(len(S) for S, _ in sel), sum(d for _, d in sel))
    else:
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import lil_matrix
        K = len(cols)
        rows = n + 1 + (1 if card is not None else 0)
        A = lil_matrix((rows, K))
        for k, (S, _) in enumerate(cols):
            for j in S:
                A[j - 1, k] = 1.0
            A[n, k] = 1.0
            if card is not None:
                A[n + 1, k] = float(len(S))
        lo = np.concatenate([np.full(n, -np.inf), [-np.inf]])
        up = np.concatenate([np.ones(n), [float(m)]])
        if card is not None:
            lo = np.concatenate([lo, [float(card)]])
            up = np.concatenate([up, [float(card)]])
        c = (np.array([-len(S) for S, _ in cols], float) if maximise_served
             else np.array([d - lam_obj * len(S) for S, d in cols]))
        r = milp(c=c, constraints=LinearConstraint(A.tocsr(), lo, up),
                 integrality=np.ones(K), bounds=Bounds(0, 1),
                 options={"presolve": True})
        if r.x is None:
            return None
        sel = [cols[k] for k in range(K) if r.x[k] > 0.5]
        return (r.fun, sum(len(S) for S, _ in sel), sum(d for _, d in sel))


def _job(a):
    i, C, R, n, m, cap, threads = a
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    try:
        cols = AX.enumerate_routes(D, R, n, cap)
    except MemoryError as e:
        return {"i": i, "err": str(e)}

    r = _solve(cols, n, m, 0.0, threads, maximise_served=True)
    if r is None:
        return {"i": i, "err": "no solution for max-served"}
    kstar = int(round(r[1]))

    dist = {}
    for k in range(max(0, kstar - KMAX), kstar + 1):
        rr = _solve(cols, n, m, 0.0, threads, card=k)
        if rr is not None:
            dist[k] = rr[2]
    if kstar not in dist:
        return {"i": i, "err": "no solution at k*"}

    ratios = {k: (dist[kstar] - dist[k]) / (kstar - k)
              for k in dist if k < kstar}
    if not ratios:
        return {"i": i, "kstar": kstar, "lambda_min": 0.0, "argmax": None,
                "dist": dist, "cols": len(cols)}
    am = max(ratios, key=ratios.get)
    return {"i": i, "kstar": kstar, "lambda_min": ratios[am], "argmax": am,
            "gap_to_kstar": kstar - am, "dist": dist, "cols": len(cols),
            "ratios": ratios}


def main():
    import multiprocessing as mp
    coords, rho, cfg = load_test_set(TEST)
    n, m, cap = cfg["n"], cfg["m"], cfg["cap"]
    N = min(N_INST, coords.size(0))
    C = coords[:N].numpy().astype(np.float64)
    R = rho[:N].numpy().astype(np.float64)
    threads = max(1, (mp.cpu_count() or JOBS) // max(1, JOBS))

    print(f"lambda_min | n={n} m={m} cap={cap} beta={cfg.get('beta')}  "
          f"{N} instances, KMAX={KMAX}")
    print(f"  test={TEST}")
    AX._probe_licence(SOLVER, JOBS)
    print()

    jobs = [(i, C[i], R[i], n, m, cap, threads) for i in range(N)]
    t0 = time.time()
    res = []
    if JOBS > 1:
        with mp.Pool(JOBS) as pool:
            for k, r in enumerate(pool.imap_unordered(_job, jobs), 1):
                res.append(r)
                if k % max(1, N // 10) == 0:
                    print(f"  {k}/{N}  {(time.time()-t0)/60:.1f} min", flush=True)
    else:
        for a in jobs:
            res.append(_job(a))

    ok = [r for r in res if not r.get("err")]
    lm = np.array([r["lambda_min"] for r in ok])
    boundary = sum(1 for r in ok if r.get("gap_to_kstar") == KMAX)
    at1 = sum(1 for r in ok if r.get("gap_to_kstar") == 1)

    print(f"\n=== lambda_min ({len(ok)}/{N} instances) ===")
    print(f"  mean {lm.mean():.3f}   p50 {np.median(lm):.3f}   "
          f"p90 {np.percentile(lm,90):.3f}   p99 {np.percentile(lm,99):.3f}   "
          f"MAX {lm.max():.3f}")
    print(f"  argmax 落在 k*-1 的实例: {100*at1/len(ok):.0f}%   "
          f"落在边界 k*-{KMAX}: {boundary}")
    if boundary:
        print(f"  !! {boundary} 个实例的最大值压在扫描边界上,把 KMAX 调大再跑")
    print(f"\n  >>> 安全下界: lambda > {lm.max():.3f} 即可保证字典序最优解不变")
    for cand in (10.0, 30.0, 50.0, 100.0):
        bad = int((lm >= cand).sum())
        print(f"      lambda={cand:6.1f} : {'安全' if bad==0 else f'!! {bad} 个实例会翻转'}")
    print(f"\n  注意:这是在本测试集上的经验上界,不是对整个分布的证明。"
          f"报告时写成 'over the 1000 frozen instances'。")
    print(f"  wall {(time.time()-t0)/60:.1f} min")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump({"config": {"test": TEST, "n": n, "m": m, "cap": cap,
                              "beta": cfg.get("beta"), "n_inst": N, "kmax": KMAX},
                   "lambda_min_max": float(lm.max()),
                   "lambda_min_mean": float(lm.mean()),
                   "instances": res}, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
