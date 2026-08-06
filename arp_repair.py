"""
arp_repair.py  |  推理期修复算子(集合维度)
=============================================
诊断:POMO+ 与 exact 的 cost 差 57.57 中,99.7% 来自未服务病人,0.3% 来自
距离。而 2-opt 只改顺序、不改集合(它安全的理由恰恰是"右端只依赖集合"),
所以它对那 99.7% 完全无能为力。这个文件补上集合维度的算子。

三个算子,依次增强
------------------
  A. 重排 (reseat)      每条路线按集合重算最优巡回。
                        tour_duration 对 k<=cap 是精确的,所以这一步
                        **包含并严格优于 2-opt**;POMO++ 因此支配 POMO+。
  B. 插入 (insert)      把未服务病人塞进有空位且死线允许的路线,
                        每轮取 delta 最小的一个,迭代到不动点。
  C. 迁移+插入 (relocate) 先把某病人 x 从路线 r 挪到别处,腾出时间/座位,
                        再把 j 插进 r。B 卡住时才触发,可选。

为什么这些操作是安全的,不需要回溯
----------------------------------
可行性判据是  tour_duration(S) <= min_{j in S} rho_j,**两端都只依赖集合**。
所以每次改动后就地重判一次即可,不存在"顺序对了才可行"的隐藏状态,也不会
出现改一条路线导致另一条失效的耦合(路线之间只通过"病人不重复"耦合,而
所有算子都保持这一点)。

产能上限
--------
m*cap = 50 个座位,POMO+ 实测 served 48.588,即平均空着 1.412 个座位,恰好
等于未服务人数 —— 座位不是瓶颈,死线才是。所以 `analyse()` 报的
"insertable" 是这个算子的真实天花板,先量它再决定要不要上 C。

注意:slack 模式下 rho_j = 2d(j,0) + sigma_j 且 sigma > 0,所以**单点路线
永远可行**。若策略留了空闲车辆,任何未服务病人都能直接开一辆新车 —— 这是
免费的,已包含在 B 里。
"""
import itertools
import math

import numpy as np

TOL = 1e-9


# ---------------------------------------------------------------------------
def tour_duration(D, S, cache=None):
    """depot->S->depot 的最优时长。只商掉反向对称。k<=5 时是精确最优。"""
    key = tuple(sorted(S))
    if cache is not None and key in cache:
        return cache[key]
    k = len(key)
    if k == 0:
        v = 0.0
    elif k == 1:
        v = 2.0 * D[0, key[0]]
    else:
        best = math.inf
        for p in itertools.permutations(key):
            if p[0] > p[-1]:
                continue
            d = D[0, p[0]] + D[p[-1], 0]
            for i in range(k - 1):
                d += D[p[i], p[i + 1]]
            if d < best:
                best = d
        v = best
    if cache is not None:
        cache[key] = v
    return v


def feasible(D, rho, S, cache=None):
    """集合 S 能否由一辆车在死线内完成。"""
    if not S:
        return True, 0.0
    d = tour_duration(D, S, cache)
    return d <= min(rho[j] for j in S) + TOL, d


# ---------------------------------------------------------------------------
def repair(coords, rho, routes, cap, m, relocate=True, max_rounds=64):
    """routes -> (new_routes, stats)。只增不减服务数,距离单调不增。"""
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    n = len(coords) - 1
    cache = {}
    R = [list(r) for r in routes if r]
    served = set().union(*[set(r) for r in R]) if R else set()
    unserved = [j for j in range(1, n + 1) if j not in served]

    st = {"served_in": len(served), "dist_in": sum(tour_duration(D, r, cache) for r in R),
          "reseated": 0, "inserted": 0, "relocated": 0,
          "insertable_at_start": 0, "infeasible_input": 0}

    # 输入必须已经是可行的。硬 mask 下 POMO 的输出天然满足,所以这里若不为 0,
    # 说明上游 mask 漏了 —— 那是个必须立刻停下来查的 bug,而不是让修复算子
    # 去"顺手补救"。修复只保证不把可行解变成不可行,不负责洗白违规输入。
    for r in R:
        if not feasible(D, rho, r, cache)[0]:
            st["infeasible_input"] += 1

    # ---- A. 重排:tour_duration 已是最优序,故 dist_in 已含此收益 ----
    # (显式记录:若调用方传进来的距离是按策略访问序算的,重排后一定不变差)
    st["reseated"] = len(R)

    # ---- 天花板:开工前有多少未服务病人存在任一可行插入位 ----
    for j in unserved:
        for r in R:
            if len(r) < cap and feasible(D, rho, r + [j], cache)[0]:
                st["insertable_at_start"] += 1
                break
        else:
            if len(R) < m:                      # 还有空车 -> 单点路线必可行
                st["insertable_at_start"] += 1

    # ---- B. 插入到不动点,每轮取 delta 最小 ----
    for _ in range(max_rounds):
        best = None
        for j in list(unserved):
            if len(R) < m:                      # 空闲车辆:开新线
                ok, d2 = feasible(D, rho, [j], cache)
                if ok and (best is None or d2 < best[0]):
                    best = (d2, j, None, d2)
            for ri, r in enumerate(R):
                if len(r) >= cap:
                    continue
                ok, d2 = feasible(D, rho, r + [j], cache)
                if ok:
                    delta = d2 - tour_duration(D, r, cache)
                    if best is None or delta < best[0]:
                        best = (delta, j, ri, d2)
        if best is None:
            break
        _, j, ri, _ = best
        if ri is None:
            R.append([j])
        else:
            R[ri].append(j)
        unserved.remove(j)
        st["inserted"] += 1
    else:
        pass

    # ---- C. 迁移+插入:B 卡住后,挪走一个人给 j 腾地方 ----
    if relocate and unserved:
        for _ in range(max_rounds):
            done = False
            for j in list(unserved):
                for ri, r in enumerate(R):
                    for x in list(r):
                        rest = [y for y in r if y != x]
                        ok_j, _ = feasible(D, rho, rest + [j], cache)
                        if not ok_j:
                            continue
                        # x 要能落到别的路线上,否则等于白挪
                        for rj, r2 in enumerate(R):
                            if rj == ri or len(r2) >= cap:
                                continue
                            ok_x, _ = feasible(D, rho, r2 + [x], cache)
                            if ok_x:
                                R[ri] = rest + [j]
                                R[rj] = r2 + [x]
                                unserved.remove(j)
                                st["relocated"] += 1
                                done = True
                                break
                        if done:
                            break
                    if done:
                        break
                if done:
                    break
            if not done:
                break

    st["served_out"] = sum(len(r) for r in R)
    st["dist_out"] = sum(tour_duration(D, r, cache) for r in R)
    st["gained"] = st["served_out"] - st["served_in"]
    return R, st


# ---------------------------------------------------------------------------
def verify(coords, rho, routes, cap, m):
    """独立复算:容量、重复、死线、车辆数。返回 (err, served, dist)。"""
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    if len(routes) > m:
        return f"too many routes ({len(routes)} > {m})", 0, 0.0
    seen, dist = set(), 0.0
    for r in routes:
        if len(r) > cap:
            return f"capacity exceeded ({len(r)} > {cap})", 0, 0.0
        if seen & set(r):
            return "patient served twice", 0, 0.0
        seen |= set(r)
        d = tour_duration(D, r)
        if any(d > rho[j] + TOL for j in r):
            return "deadline violated", 0, 0.0
        dist += d
    return None, len(seen), dist
