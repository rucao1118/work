"""
ARP-hard  |  local three-seed comparison + paired significance
==============================================================
Reads the per-instance JSON dumps written by arp_eval.py (--save) and produces
what actually goes in the paper:

  1. a three-seed summary table  (mean +/- std across seeds, per method)
  2. paired Wilcoxon signed-rank  (hard vs soft, hard vs OR-Tools) on the
     SAME instances, so the "is hard better" claim is a test, not eyeballing.

Usage
-----
  python arp_compare.py n10_hard_s1.json n10_hard_s2.json n10_hard_s3.json \
                        n10_soft_s1.json n10_soft_s2.json n10_soft_s3.json

Regime (hard/soft) and a seed label are read from each file's config
("soft" flag + "ckpt" name), so order does not matter -- drop the six files in
any order.

Pairing notes (both matter for correctness)
--------------------------------------------
* hard runs are typically 128 instances (they carry exact/OR-Tools), soft runs
  1000. Because instance k is generation-order-deterministic, the first 128 of
  the 1000 ARE the hard 128. Every paired test slices both sides to the common
  prefix (the shorter length) before comparing -- never compares row i of one
  file against a different instance of the other.
* With 3 seeds, each per-instance metric is first AVERAGED over the 3 seeds
  (killing seed noise), then the paired test runs across instances. The summary
  table instead reports mean +/- std OVER seeds, so the two views answer
  different questions (per-instance significance vs seed-to-seed stability).
"""
import argparse
import json
import re

import numpy as np

try:
    from scipy.stats import wilcoxon
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

EPS = 1e-9
# inference variants that exist in BOTH regimes -- the ones we can pair
POMO_VARIANTS = ["POMO greedy", "POMO sample x8", "POMO aug8", "POMO+ (aug8+2opt)"]


def load(paths):
    """-> {'hard': [rec, ...], 'soft': [rec, ...]} sorted by seed label."""
    groups = {"hard": [], "soft": []}
    for p in paths:
        with open(p) as fh:
            blob = json.load(fh)
        cfg = blob["config"]
        regime = "soft" if cfg.get("soft") else "hard"
        m = re.search(r"_s(\d+)", str(cfg.get("ckpt", p)))
        blob["_seed"] = int(m.group(1)) if m else -1
        blob["_path"] = p
        groups[regime].append(blob)
    for g in groups.values():
        g.sort(key=lambda b: b["_seed"])
    return groups


def stack(records, method, field):
    """(#seeds, N) array of `field` for `method` across the given records.
    Rows are truncated to the shortest N so seeds always align."""
    cols = []
    for r in records:
        meth = r["methods"]
        if method not in meth:
            return None
        cols.append(np.asarray(meth[method][field], float))
    N = min(len(c) for c in cols)
    return np.stack([c[:N] for c in cols], 0)          # (S, N)


def served_pct(records, method, n):
    a = stack(records, method, "served")
    return None if a is None else 100.0 * a / n        # (S, N)


# ------------------------------------------------------------------ summary
def summary(groups):
    for regime in ("hard", "soft"):
        recs = groups[regime]
        if not recs:
            continue
        n = recs[0]["config"]["n"]
        seeds = [r["_seed"] for r in recs]
        print(f"\n=== {regime.upper()}  (n={n}, seeds={seeds}, "
              f"{recs[0]['config']['n_inst']} inst) ===")
        hdr = f"{'method':22}{'served%':>16}{'dead':>16}{'objective':>16}"
        # =opt / gap only where an exact ref is present (hard, with --exact)
        has_ref = all("exact" in r for r in recs)
        if has_ref:
            hdr += f"{'=opt%':>12}{'gap|=opt%':>14}"
        print(hdr); print("-" * len(hdr))
        methods = list(recs[0]["methods"].keys())
        for meth in methods:
            sp = served_pct(recs, meth, n)               # (S,N)
            dd = stack(recs, meth, "dead")
            co = stack(recs, meth, "cost")
            if sp is None:
                continue
            # per-seed instance-mean, then mean/std OVER seeds
            def ms(x):
                per_seed = x.mean(1)
                return per_seed.mean(), per_seed.std(ddof=1) if len(per_seed) > 1 else 0.0
            row = (f"{meth:22}"
                   f"{ms(sp)[0]:8.2f} ±{ms(sp)[1]:5.2f}"
                   f"{ms(dd)[0]:8.3f} ±{ms(dd)[1]:5.3f}"
                   f"{ms(co)[0]:8.2f} ±{ms(co)[1]:5.2f}")
            if has_ref:
                eqs, gaps = [], []
                for r in recs:
                    srv = np.asarray(r["methods"][meth]["served"], float)
                    dst = np.asarray(r["methods"][meth]["dist"], float)
                    osr = np.asarray(r["exact"]["served"], float)
                    ods = np.asarray(r["exact"]["dist"], float)
                    N = min(len(srv), len(osr)); eq = srv[:N] == osr[:N]
                    eqs.append(100.0 * eq.mean())
                    gaps.append(100.0 * ((dst[:N][eq] - ods[:N][eq]) / ods[:N][eq]).mean()
                                if eq.any() else np.nan)
                row += f"{np.mean(eqs):7.1f} ±{np.std(eqs, ddof=1) if len(eqs)>1 else 0:4.1f}"
                row += f"{np.nanmean(gaps):+9.2f} ±{np.nanstd(gaps, ddof=1) if len(gaps)>1 else 0:4.2f}"
            print(row)


# ------------------------------------------------------------------ paired
def paired(a, b, label_a, label_b, field="cost", lower_is_better=True):
    """a, b: (S,N) arrays (same instances). Average over seeds, then Wilcoxon."""
    N = min(a.shape[1], b.shape[1])
    xa, xb = a[:, :N].mean(0), b[:, :N].mean(0)          # seed-averaged, (N,)
    diff = xa - xb                                       # a - b
    better = (diff < -EPS) if lower_is_better else (diff > EPS)
    worse = (diff > EPS) if lower_is_better else (diff < -EPS)
    win, loss, tie = int(better.sum()), int(worse.sum()), int((np.abs(diff) <= EPS).sum())
    line = (f"  {label_a} vs {label_b:16} [{field}]  N={N:4d}  "
            f"mean {xa.mean():8.3f} vs {xb.mean():8.3f}  "
            f"medianΔ {np.median(diff):+7.3f}  W/T/L {win}/{tie}/{loss}")
    if HAVE_SCIPY and np.abs(diff).max() > EPS:
        try:
            stat, p = wilcoxon(xa, xb)
            verdict = (f"{label_a} better" if better.sum() > worse.sum() else f"{label_b} better")
            line += f"  p={p:.2e}  ({'significant, ' if p < 0.05 else 'n.s., '}{verdict})"
        except Exception as e:
            line += f"  (wilcoxon failed: {e})"
    elif np.abs(diff).max() <= EPS:
        line += "  (identical)"
    else:
        line += "  (scipy not installed -> p skipped)"
    print(line)


def paired_tests(groups):
    hard, soft = groups["hard"], groups["soft"]
    print("\n=== paired Wilcoxon signed-rank (seed-averaged, common instances) ===")
    if not (hard and soft):
        print("  need both hard and soft files for the ablation test."); 
    else:
        print("\n hard vs soft  (the ablation: same architecture, mask vs penalty)")
        for v in POMO_VARIANTS:
            a, b = stack(hard, v, "cost"), stack(soft, v, "cost")
            if a is not None and b is not None:
                paired(a, b, "hard", "soft", "cost")
        # served: does the mask cost any coverage? (expect n.s.)
        for v in ["POMO aug8"]:
            a, b = stack(hard, v, "served"), stack(soft, v, "served")
            if a is not None and b is not None:
                paired(a, b, "hard", "soft", "served", lower_is_better=False)

    # POMO+ vs OR-Tools, within the hard files. NOT on raw cost: the objective
    # is lexicographic (max served, then min distance), and cost = dist+lam*U
    # mixes the two so a method that serves more (cost lower by ~lam) and a
    # method that drives less on the ties (cost lower by <1) get compared on the
    # same axis -- Wilcoxon's rank test then cancels a few huge served-wins
    # against many tiny distance-losses and reports a meaningless n.s. Test the
    # two lexicographic levels separately instead.
    if hard and any(k.startswith("OR-Tools") for k in hard[0]["methods"]):
        ort = next(k for k in hard[0]["methods"] if k.startswith("OR-Tools"))
        dep = "POMO+ (aug8+2opt)"
        vs_baseline(hard, dep, ort)


def vs_baseline(recs, method, base):
    """Lexicographic comparison, seed-averaged per instance:
       (1) served  -- the primary objective (higher better)
       (2) distance -- only on instances where the two serve the SAME count
                       (the sole fair distance comparison)."""
    sv_m, sv_b = stack(recs, method, "served"), stack(recs, base, "served")
    ds_m, ds_b = stack(recs, method, "dist"),   stack(recs, base, "dist")
    if any(x is None for x in (sv_m, sv_b, ds_m, ds_b)):
        return
    print(f"\n {method} vs {base}  (lexicographic: served, then distance-on-ties)")
    N = min(sv_m.shape[1], sv_b.shape[1])
    sm, sb = sv_m[:, :N].mean(0), sv_b[:, :N].mean(0)
    dm, db = ds_m[:, :N].mean(0), ds_b[:, :N].mean(0)

    # level 1: served (higher better)
    diff = sm - sb
    win, loss, tie = int((diff > EPS).sum()), int((diff < -EPS).sum()), int((np.abs(diff) <= EPS).sum())
    line = (f"   [1 served ]  N={N:4d}  mean {sm.mean():7.3f} vs {sb.mean():7.3f}  "
            f"medianΔ {np.median(diff):+7.3f}  W/T/L {win}/{tie}/{loss}")
    if HAVE_SCIPY and np.abs(diff).max() > EPS:
        try:
            _, p = wilcoxon(sm, sb)
            line += f"  p={p:.2e}  ({'sig, ' if p < 0.05 else 'n.s., '}"
            line += (f"{method} serves more)" if win > loss else f"{base} serves more)")
        except Exception as e:
            line += f"  (wilcoxon failed: {e})"
    print(line)

    # level 2: distance, ONLY where the two serve an equal count
    eq = np.isclose(sm, sb, atol=1e-6)
    ne = int(eq.sum())
    if ne == 0:
        print(f"   [2 dist|= ]  no served-equal instances -- distance not comparable")
        return
    dm_e, db_e = dm[eq], db[eq]
    gap = 100.0 * (dm_e - db_e) / db_e
    d = dm_e - db_e
    win, loss, tie = int((d < -EPS).sum()), int((d > EPS).sum()), int((np.abs(d) <= EPS).sum())
    line = (f"   [2 dist|= ]  N={ne:4d}  mean {dm_e.mean():7.3f} vs {db_e.mean():7.3f}  "
            f"meanGap {gap.mean():+6.2f}%  W/T/L {win}/{tie}/{loss}")
    if HAVE_SCIPY and np.abs(d).max() > EPS:
        try:
            _, p = wilcoxon(dm_e, db_e)
            line += f"  p={p:.2e}  ({'sig, ' if p < 0.05 else 'n.s., '}"
            line += (f"{method} shorter)" if win > loss else f"{base} shorter)")
        except Exception as e:
            line += f"  (wilcoxon failed: {e})"
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="+", help="the per-instance JSON dumps from arp_eval --save")
    args = ap.parse_args()
    groups = load(args.json)
    print(f"loaded  hard: {[r['_path'] for r in groups['hard']]}")
    print(f"        soft: {[r['_path'] for r in groups['soft']]}")
    if not HAVE_SCIPY:
        print("\n(!) scipy not found -> summary only, no p-values. "
              "pip install scipy to enable the paired tests.")
    summary(groups)
    paired_tests(groups)
    print("\nnotes")
    print("  served%   mean over instances then over seeds; ± is seed-to-seed std.")
    print("  dead      hard is 0 by construction; soft > 0 is the whole point.")
    print("  =opt/gap  only shown when an exact ref is in every file of the group.")
    print("  paired    metrics seed-averaged per instance, then Wilcoxon across")
    print("            instances; W/T/L counts instances where hard wins/ties/loses.")


if __name__ == "__main__":
    main()