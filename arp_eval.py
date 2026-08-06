"""
ARP-hard  |  unified evaluation
================================
Runs every method on ONE frozen instance file so the comparison is meaningful.

Inference variants
------------------
  greedy       argmax, n POMO starts, best of n            -- raw policy quality
  sample K     stochastic, K x n rollouts, best            -- search budget
  aug8         8 dihedral maps x n starts, best of 8n      -- free symmetry
  POMO+        aug8 then within-route 2-opt on the winner  -- deployment setting

Stratified test protocol (freeze once, slice per experiment)
------------------------------------------------------------
Instance k is independent of how many are generated (the generator was made
deterministic per index). So ONE frozen file of 1000 instances contains, as its
first 128 rows, exactly the standalone-128 set. Usage:
    freeze:    --n_inst 1000 --test test_n10_1000.pt --ortools ""      (POMO only)
    big table: --test test_n10_1000.pt --n_inst 1000 --ortools ""      (POMO robustness)
    vs-solver: --test test_n10_1000.pt --n_inst 128 --ortools 5 --exact
`--n_inst` now SLICES a loaded file to its first N rows, so the vs-solver table
never accidentally runs OR-Tools on all 1000.

Soft-ablation accounting (the only subtle part)
-----------------------------------------------
Under `--soft` the env stops masking time-infeasible actions, so the policy can
pick up a patient it cannot deliver in time; that patient dies in transit. The
env still marks such a patient `served=True` (a vehicle DID collect them), so
the naive `served = n - U` would count a corpse as a rescue and inflate the
soft policy's score.  The repair (fixed once, in eval_pomo):

    served   = n - U - dead          # a patient delivered dead is not saved
    objective= dist + lambda*(U+dead) # == dist + lambda*(n - served), unchanged form

This makes the soft rows share the SAME scalar as hard / OR-Tools / exact, so a
single table is comparable. In hard mode `dead` is identically 0, so this code
path is a no-op there -- one branch, no regression.

Two validity notes, both specific to this problem
-------------------------------------------------
* 8-fold augmentation is legitimate because the dihedral maps of the unit
  square are isometries: travel times are preserved, so every survival
  deadline means exactly what it did before.
* Within-route 2-opt cannot break feasibility. The constraint is
  route_duration <= min_j rho_j; the right-hand side depends only on the SET of
  patients, and 2-opt only shortens. No feasibility filter is needed.
"""
import argparse
import hashlib
import json
import time
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from arp_data import ARPConfig, make_test_set, load_test_set
from arp_env import ARPEnv
from arp_model import ARPModel, rollout, seq_to_routes, two_opt_route, augment8




# ---------------------------------------------------------------- POMO side
def _run(model, cfg, coords, rho, device, greedy, reps, aug, soft=False, mu=None):
    """reps x (aug) rollouts; returns stacked (B, K) tensors + trajectories."""
    B = coords.size(0)
    c_in = augment8(coords) if aug else coords
    r_in = rho.repeat(8, 1) if aug else rho
    A = 8 if aug else 1
    env = ARPEnv(cfg.n, cfg.m, cfg.cap, lam=cfg.lam,
                 T_horizon=cfg.T_horizon, soft=soft, mu=mu, device=device)
    cost, dist, U, Us, dead, start, acts, viol = [], [], [], [], [], [], [], 0
    for _ in range(reps):
        with torch.no_grad():
            o = rollout(model, env, c_in.to(device), r_in.to(device), cfg, greedy=greedy)
        viol += int(o["viol"].sum())
        f = lambda t: t.view(A, B, -1).permute(1, 0, 2).reshape(B, -1)
        cost.append(f(o["cost"])); dist.append(f(o["dist"]))
        U.append(f(o["U"])); Us.append(f(o["U_struct"])); dead.append(f(o["dead"]))
        start.append(f(o["start"]))
        T = o["actions"].size(-1)
        acts.append(o["actions"].view(A, B, -1, T).permute(1, 0, 2, 3).reshape(B, -1, T))
    # episodes end when all copies are done, so T varies between repetitions;
    # pad with depot(0) -- a no-op action -- to the longest before concatenating
    Tm = max(a.size(-1) for a in acts)
    acts = [torch.nn.functional.pad(a, (0, Tm - a.size(-1))) for a in acts]
    return (torch.cat(cost, 1), torch.cat(dist, 1), torch.cat(U, 1),
            torch.cat(Us, 1), torch.cat(dead, 1), torch.cat(start, 1),
            torch.cat(acts, 1), viol)


def eval_pomo(model, cfg, coords, rho, device, greedy=True, reps=1, aug=False,
              two_opt=False, soft=False, mu=None, repair=False, relocate=True,
              lam_report=None):
    t0 = time.time()
    cost, dist, U, Us, dead, start, acts, viol = _run(model, cfg, coords, rho, device,
                                                      greedy, reps, aug, soft, mu)
    best = cost.argmin(dim=1)                       # soft cost already includes mu*dead
    pick = lambda t: t.gather(1, best[:, None]).squeeze(1)
    U_sel = pick(U).cpu().numpy()
    dead_sel = pick(dead).cpu().numpy()
    # repair: a patient collected but delivered dead counts as unserved. In hard
    # mode dead_sel == 0, so served == n - U exactly as before.
    served = (cfg.n - U_sel - dead_sel)
    d = pick(dist).cpu().numpy()
    hope = pick(Us).cpu().numpy()

    if two_opt:
        D = torch.cdist(coords, coords).cpu().numpy()
        d = d.copy()
        for i in range(coords.size(0)):
            rs = seq_to_routes(start[i, best[i]], acts[i, best[i]])
            tot = 0.0
            for r in rs:
                r2 = two_opt_route(r, D[i])
                p = [0] + r2 + [0]
                tot += sum(D[i][p[k], p[k + 1]] for k in range(len(p) - 1))
            d[i] = tot
    rep = {}
    if repair:
        # Set-dimension repair. two_opt only reorders WITHIN a route and cannot
        # touch the served set, where 99.7% of the gap to the exact optimum lives.
        # arp_repair reseats every route to its optimal tour (which subsumes
        # 2-opt, since tour_duration is exact for k <= cap), then inserts
        # unserved patients wherever the deadline allows.
        import arp_repair as RP
        Cn = coords.cpu().numpy().astype(np.float64)
        Rn = rho.cpu().numpy().astype(np.float64)
        d = d.copy(); served = served.copy()
        gained = ceil = bad = infeas = 0
        for i in range(coords.size(0)):
            rs = seq_to_routes(start[i, best[i]], acts[i, best[i]])
            fx, st = RP.repair(Cn[i], Rn[i], rs, cfg.cap, cfg.m, relocate=relocate)
            err, s_i, d_i = RP.verify(Cn[i], Rn[i], fx, cfg.cap, cfg.m)
            ceil += st["insertable_at_start"]
            infeas += st["infeasible_input"]
            if err:                      # never trust an unverified solution
                bad += 1
                continue
            gained += st["gained"]
            served[i] = s_i
            d[i] = d_i
        B = coords.size(0)
        rep = {"gained_per_inst": gained / B, "ceiling_per_inst": ceil / B,
               "verify_failures": bad, "infeasible_input_routes": infeas}

    # objective keeps the SAME form; because served now subtracts dead, this is
    # exactly dist + lambda*(U + dead) -- the repaired, cross-method-comparable scalar.
    lam_r = cfg.lam if lam_report is None else lam_report
    return {"served": served, "dist": d, "cost": d + lam_r * (cfg.n - served),
            "dead": dead_sel, "hope": hope, "lam_report": lam_r, "repair": rep,
            "sec": (time.time() - t0) / coords.size(0), "viol": viol}


def eval_pomo_chunked(model, cfg, coords, rho, device, chunk=128, **kw):
    """eval_pomo over slices of the instance axis. EXACT, not an approximation:
    the only cross-instance step in eval_pomo is `cost.argmin(dim=1)`, which
    picks each row's best rollout from that row's own K candidates, so instances
    never interact and splitting them changes nothing.

    Memory is the whole reason. With aug=True the batch is expanded to
    (B x 8 x POMO-starts) rows inside ONE attention call, and the packed k/v
    projection alone costs

        B x 8 x n_starts x (n+1) x d_model x 4 bytes x 2

    which at n=50, d_model=128 is ~21 MB per instance -- 21 GB for B=1000, and
    that is exactly the allocation that failed. Halve `chunk` if it still does.
    """
    B = coords.size(0)
    if chunk <= 0 or chunk >= B:
        return eval_pomo(model, cfg, coords, rho, device, **kw)
    parts, viol, t0 = [], 0, time.time()
    for i in range(0, B, chunk):
        r = eval_pomo(model, cfg, coords[i:i + chunk], rho[i:i + chunk], device, **kw)
        viol += r["viol"]
        parts.append(r)
        print(f"      {min(i + chunk, B)}/{B}", end="\r", flush=True)
    print(" " * 24, end="\r")
    out = {k: np.concatenate([p[k] for p in parts])
           for k in ("served", "dist", "cost", "dead", "hope")}
    out["viol"] = viol
    if parts and parts[0].get("repair"):
        w = np.array([p["served"].size for p in parts], float); w /= w.sum()
        out["repair"] = {k: float(sum(wi * p["repair"][k] for wi, p in zip(w, parts)))
                         for k in parts[0]["repair"]}
    out["lam_report"] = parts[0].get("lam_report")
    out["sec"] = (time.time() - t0) / B
    return out


# --------------------------------------------------------------------- main
def _sha1(path):
    """Fingerprint of the frozen test file -- proves every seed saw the same
    instances. Cheap insurance: a paired Wilcoxon across seeds is only valid if
    the instance sets are byte-identical, and that is easy to break silently by
    regenerating the .pt with a different code version."""
    try:
        h = hashlib.sha1()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except (OSError, TypeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="JSON run spec. Every key becomes the DEFAULT for the "
                         "flag of the same name, so `--config n50_hard_s1.json` "
                         "reproduces a frozen evaluation exactly. Anything also "
                         "passed on the command line still overrides it. Keys "
                         "starting with '_' are treated as comments.")
    ap.add_argument("--ckpt", default="arp_model.pt")
    ap.add_argument("--eval_n", type=int, default=None,
                    help="evaluate at a different size than the checkpoint was "
                         "trained on (zero-shot transfer, e.g. train 10 -> eval 20). "
                         "m follows kappa automatically; beta SHOULD be the value "
                         "calibrated for eval_n (pass --beta), while the context "
                         "normaliser T_horizon stays at the TRAINING value -- the "
                         "network learned its input scale there, and rescaling it "
                         "at test time silently shifts every context feature.")
    ap.add_argument("--beta", type=float, default=None,
                    help="override beta (use the value calibrated for eval_n)")
    ap.add_argument("--soft", action="store_true",
                    help="evaluate under the SOFT regime (no time mask; patients "
                         "delivered late die in transit). Use for soft-trained "
                         "checkpoints -- the ablation is meaningless without it.")
    ap.add_argument("--mu", type=float, default=None,
                    help="soft dead-in-transit penalty used for best-of-K selection "
                         "(default = lambda). Reported served%%/objective repair "
                         "counts dead as unserved regardless of mu.")
    ap.add_argument("--test", default=None, help="frozen .pt test set; created if absent")
    ap.add_argument("--freeze_n", type=int, default=1000,
                    help="how many instances to GENERATE when --test does not yet "
                         "exist. Deliberately separate from --n_inst: the frozen file "
                         "should be the big one even when this particular run only "
                         "evaluates a 128-row slice of it, otherwise the first run to "
                         "touch the file permanently caps it at that run's size.")
    ap.add_argument("--n_inst", type=int, default=128,
                    help="number of instances. If --test exists with MORE rows, the "
                         "first n_inst are used (deterministic slice).")
    ap.add_argument("--samples", type=int, default=8, help="rollouts for the sampling variant")
    ap.add_argument("--chunk", type=int, default=128,
                    help="instances per forward pass. aug8 expands the batch 8x, so "
                         "the whole test set at once needs ~21 MB/instance at n=50 "
                         "(21 GB for 1000). Results are identical for any chunk; "
                         "only peak memory changes. Halve it if you still OOM.")
    ap.add_argument("--lam_report", type=float, default=100.0,
                    help="lambda used to REPORT cost, independent of the lambda the "
                         "policy was trained with. Training may use a small lambda so "
                         "the distance signal is not two orders of magnitude below the "
                         "served signal in the POMO advantage; the table must still be "
                         "in one currency across exact / OR-Tools / every seed. "
                         "Verify the training lambda exceeds lambda_min (arp_lambda_min.py) "
                         "or the two objectives no longer share an optimum.")
    ap.add_argument("--no_relocate", action="store_true",
                    help="repair variant: insertion only, skip the relocate-then-insert move")
    ap.add_argument("--variants", default="greedy,sample,aug8,pomo+",
                    help="comma-separated subset of greedy|sample|aug8|pomo+. At equal "
                         "rollout budget aug8 dominates sample, so dropping 'sample' at "
                         "large n costs no information and saves ~1/3 of the wall clock. "
                         "'pomo+' is force-dropped under --soft (see below).")
    ap.add_argument("--ortools", default="5,15", help="comma-separated second budgets, '' to skip")
    ap.add_argument("--exact", action="store_true", help="exact optimum (needs n<=10, m<=2)")
    ap.add_argument("--save", default=None,
                    help="write per-instance results to this JSON (served/dist/cost/dead "
                         "per method + exact ref). Needed for paired Wilcoxon later; the "
                         "printed table only shows means.")
    args = ap.parse_args()

    # ------------------------------------------------------------ run spec
    # Load the JSON, push it in as defaults, re-parse. Doing it in this order
    # (rather than overwriting `args` afterwards) is what keeps an explicit
    # command-line flag winning over the file.
    if args.config:
        with open(args.config) as fh:
            spec = json.load(fh)
        spec = {k: v for k, v in spec.items() if not k.startswith("_")}
        known = set(vars(args))
        bad = sorted(set(spec) - known)
        if bad:
            raise SystemExit(f"{args.config}: unknown key(s) {bad}; "
                             f"valid keys are {sorted(known - {'config'})}")
        ap.set_defaults(**spec)
        args = ap.parse_args()
        print(f"run spec: {args.config}")

    # map_location="cpu" unconditionally: checkpoints trained on Kaggle carry
    # CUDA storage tags and will not deserialise on a CPU-only box. The model
    # is built with .to(device) below, so loading the state dict from CPU
    # tensors is correct on a GPU machine too -- one branch, no regression.
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    saved = ck["cfg"]

    def mk(n, beta):
        kw = dict(n=n, cap=saved["cap"], kappa=saved["kappa"],
                  mode=saved["mode"], lam=saved["lam"])
        if saved["mode"] == "slack":
            kw["beta"] = beta if beta is not None else saved["beta"]
            kw["width_rel"] = saved.get("width_rel", 0.375)
        else:
            kw["alpha"] = saved["alpha"]; kw["width"] = saved["width"]
        return ARPConfig(**kw)

    cfg = mk(args.eval_n or saved["n"], args.beta)
    n_shift = bool(args.eval_n) and args.eval_n != saved["n"]
    b_shift = (saved["mode"] == "slack" and args.beta is not None
               and abs(args.beta - saved["beta"]) > 1e-12)
    if n_shift or b_shift:
        # ZERO-SHOT (in n, in beta, or both). The context normaliser must stay
        # at the TRAINING T_horizon: the network learned its input scale there,
        # and clock/T_h + slack/T_h are decoder context channels, so rebuilding
        # T_horizon from the EVAL beta silently rescales every context feature
        # and overstates the transfer gap. The test INSTANCES themselves are
        # untouched -- generate_batch uses sigma_lo/hi (from eval beta), never
        # T_horizon.
        train_Th = saved["T_horizon"]
        what = " ".join(([f"n={saved['n']}->{cfg.n}"] if n_shift else [])
                        + ([f"beta={saved['beta']:g}->{args.beta:g}"] if b_shift else []))
        print(f"ZERO-SHOT ({what}): context normaliser kept at the TRAINING "
              f"T_horizon {train_Th:.4f} (eval-cfg value would be {cfg.T_horizon:.4f}).")
        cfg.T_horizon = train_Th
    print(cfg.describe())
    if args.soft:
        print("SOFT regime: time-infeasibility is NOT masked; late deliveries "
              "die in transit and are repaired to unserved for reporting.")

    if args.test:
        try:
            coords, rho, fcfg = load_test_set(args.test)
            # The file is the ground truth for WHAT instances are evaluated; the
            # table header prints the command-line cfg. If they disagree (e.g. a
            # beta=0.35 file evaluated with --beta 0.25) every downstream number
            # is silently mislabelled -- refuse instead.
            for k in ("n", "cap", "kappa", "mode"):
                if fcfg.get(k) is not None and fcfg.get(k) != getattr(cfg, k):
                    raise SystemExit(f"{args.test}: file cfg {k}={fcfg.get(k)!r} != "
                                     f"eval cfg {getattr(cfg, k)!r} -- wrong test file?")
            if (cfg.mode == "slack" and fcfg.get("beta") is not None
                    and abs(fcfg["beta"] - cfg.beta) > 1e-12):
                raise SystemExit(f"{args.test}: file was generated at beta="
                                 f"{fcfg['beta']:g} but this run evaluates beta="
                                 f"{cfg.beta:g}. Use a beta-tagged filename "
                                 f"(e.g. test_n50_b{int(round(1000*cfg.beta)):03d}_1000.pt) "
                                 f"or delete/regenerate.")
            if coords.size(0) > args.n_inst:                    # deterministic slice
                coords, rho = coords[:args.n_inst], rho[:args.n_inst]
            elif coords.size(0) < args.n_inst:
                print(f"\n  !! {args.test} holds only {coords.size(0)} instances but "
                      f"{args.n_inst} were requested.\n"
                      f"  !! Using {coords.size(0)}. If this file was created by an "
                      f"earlier small run, delete it and\n"
                      f"  !! rerun so it is regenerated at --freeze_n "
                      f"({args.freeze_n}); the instances are index-deterministic, "
                      f"so nothing already reported changes.\n")
            print(f"\nloaded frozen test set {args.test}  (using {coords.size(0)} instances)")
        except FileNotFoundError:
            n_gen = max(args.freeze_n, args.n_inst)
            blob = make_test_set(cfg, n_gen, seed=99999, path=args.test)
            coords, rho = blob["coords"], blob["rho"]
            print(f"\ncreated frozen test set {args.test}  ({coords.size(0)} instances)")
            if coords.size(0) > args.n_inst:
                coords, rho = coords[:args.n_inst], rho[:args.n_inst]
                print(f"  evaluating its first {args.n_inst}")
    else:
        blob = make_test_set(cfg, args.n_inst, seed=99999)
        coords, rho = blob["coords"], blob["rho"]
        print(f"\ntest set generated in memory (seed 99999, {args.n_inst} instances)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ARPModel().to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    sk = dict(soft=args.soft, mu=args.mu, lam_report=args.lam_report)
    if abs(args.lam_report - cfg.lam) > 1e-12:
        print(f"\nNOTE: policy trained with lambda={cfg.lam:g}, cost REPORTED with "
              f"lambda={args.lam_report:g}.\n      served and distance are unaffected; "
              f"only the scalarised cost is rescaled so this\n      table shares one "
              f"currency with the exact / OR-Tools rows.")
    want = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in want if v not in {"greedy", "sample", "aug8", "pomo+", "pomo++"}]
    if bad:
        raise SystemExit(f"--variants: unknown {bad}; pick from "
                         f"greedy,sample,aug8,pomo+,pomo++")
    if args.soft and "pomo++" in want:
        want.remove("pomo++")
        print("NOTE: 'pomo++' dropped under --soft -- repair reasons about a hard "
              "feasible\n      set, but under soft the reported set contains "
              "dead-in-transit patients.")

    # 2-opt only recomputes DISTANCE; served/dead are taken from the pre-2opt
    # rollout. Under --soft that is inconsistent: shortening a route makes
    # deliveries earlier, so some patients counted dead-in-transit would in fact
    # survive the improved route. Reporting post-2opt distance next to pre-2opt
    # dead therefore OVERSTATES the soft policy's dead count -- an error in the
    # direction that flatters the hard-mask hypothesis, which is exactly the
    # kind a referee should not have to find. Drop the row instead of shipping it.
    if args.soft and "pomo+" in want:
        want.remove("pomo+")
        print("NOTE: 'pomo+' dropped under --soft -- 2-opt shortens routes and would\n"
              "      change who dies in transit, but dead is measured pre-2opt. Compare\n"
              "      hard vs soft at aug8, where both sides are measured identically.")

    res = {}
    if "greedy" in want:
        res["POMO greedy"] = eval_pomo_chunked(model, cfg, coords, rho, device, chunk=args.chunk, greedy=True, **sk)
    if "sample" in want:
        res[f"POMO sample x{args.samples}"] = eval_pomo_chunked(model, cfg, coords, rho, device, chunk=args.chunk,
                                                        greedy=False, reps=args.samples, **sk)
    if "aug8" in want:
        res["POMO aug8"] = eval_pomo_chunked(model, cfg, coords, rho, device, chunk=args.chunk, greedy=True, aug=True, **sk)
    if "pomo+" in want:
        res["POMO+ (aug8+2opt)"] = eval_pomo_chunked(model, cfg, coords, rho, device, chunk=args.chunk, greedy=True,
                                             aug=True, two_opt=True, **sk)
    if "pomo++" in want:
        res["POMO++ (aug8+repair)"] = eval_pomo_chunked(model, cfg, coords, rho, device, chunk=args.chunk,
                                             greedy=True, aug=True, repair=True,
                                             relocate=not args.no_relocate, **sk)
    if not res:
        raise SystemExit("--variants selected nothing to run")

    if args.ortools:
        from arp_ortools import solve_arp, audit
        Cn, Rn = coords.numpy().astype(np.float64), rho.numpy().astype(np.float64)
        for tl in [int(x) for x in args.ortools.split(",")]:
            t0 = time.time(); s, d, bad = [], [], 0
            for i in range(len(Cn)):
                r = solve_arp(Cn[i], Rn[i], cfg.m, cfg.cap, cfg.lam, time_limit_s=tl)
                bad += audit(Cn[i], Rn[i], r["routes"], cfg.m, cfg.cap) is not None
                s.append(r["served"]); d.append(r["distance"])
            s, d = np.array(s), np.array(d)
            res[f"OR-Tools {tl}s"] = {"served": s, "dist": d,
                                      "cost": d + cfg.lam * (cfg.n - s),
                                      "dead": np.zeros(len(Cn)),
                                      "hope": next(iter(res.values()))["hope"],
                                      "sec": (time.time() - t0) / len(Cn), "viol": bad}

    for k, v in res.items():
        r = v.get("repair")
        if r:
            print(f"\n{k}: repair recovered {r['gained_per_inst']:.3f} patients/inst; "
                  f"ceiling was {r['ceiling_per_inst']:.3f} "
                  f"({100*r['gained_per_inst']/max(r['ceiling_per_inst'],1e-9):.0f}% of it). "
                  f"verify failures {r['verify_failures']}, "
                  f"infeasible input routes {r['infeasible_input_routes']}"
                  + ("  <-- BUG" if r["verify_failures"]
                     or r["infeasible_input_routes"] else ""))
            print("  ceiling = unserved patients with at least one feasible insertion "
                  "BEFORE repair;\n  if it is ~0 the misses are deadline-infeasible and "
                  "must be fixed in training, not here.")

    ref = None
    if args.exact:
        from arp_gen import exact_lex_opt
        Cn, Rn = coords.numpy().astype(np.float64), rho.numpy().astype(np.float64)
        o = [exact_lex_opt(Cn[i], Rn[i], cfg.m, cfg.cap) for i in range(len(Cn))]
        osrv = np.array([x[0] for x in o]); odist = np.array([x[1] for x in o])
        ref = {"served": osrv, "dist": odist, "cost": odist + cfg.lam * (cfg.n - osrv)}

    hope = next(iter(res.values()))["hope"].mean()
    print(f"\nhopeless patients (excluded from served%): {hope:.2f} / {cfg.n}\n")
    hdr = f"{'method':22}{'served':>8}{'served%':>9}{'dist':>8}{'objective':>11}{'s/inst':>9}"
    if args.soft:
        hdr += f"{'dead':>7}"
    hdr += f"{'infeas':>8}"
    if ref is not None:
        hdr += f"{'=opt':>7}{'gap|=opt':>10}"
    print(hdr); print("-" * len(hdr))
    if ref is not None:
        line = (f"{'exact optimum':22}{ref['served'].mean():8.3f}"
                f"{100*ref['served'].mean()/(cfg.n-hope):8.1f}%{ref['dist'].mean():8.3f}"
                f"{ref['cost'].mean():11.2f}{'--':>9}")
        if args.soft:
            line += f"{0.0:7.3f}"
        line += f"{0:8d}{'--':>7}{'--':>10}"
        print(line)
    for k, v in res.items():
        line = (f"{k:22}{v['served'].mean():8.3f}"
                f"{100*v['served'].mean()/(cfg.n-hope):8.1f}%{v['dist'].mean():8.3f}"
                f"{v['cost'].mean():11.2f}{v['sec']:9.3f}")
        if args.soft:
            line += f"{v.get('dead', np.zeros(1)).mean():7.3f}"
        line += f"{v['viol']:8d}"
        if ref is not None:
            eq = v["served"] == ref["served"]
            g = ((v["dist"][eq] - ref["dist"][eq]) / ref["dist"][eq]).mean() if eq.sum() else float("nan")
            line += f"{100*eq.mean():6.0f}%{100*g:+9.2f}%"
        print(line)

    print("\nserved%  denominator excludes structurally hopeless patients.")
    print("infeas   independent audit; must be 0 for every learned method.")
    if args.soft:
        print("dead     mean patients collected but delivered after their deadline\n"
              "         (repaired to unserved above). Hard mode: identically 0.")
    if ref is not None:
        print("=opt     share of instances whose served count equals the optimum.")
        print("gap|=opt distance gap on exactly those instances (the only fair distance\n"
              "         comparison: a method that serves fewer patients also drives less).")

    # ---------------------------------------------------------------- save
    if args.save:
        def arr(x):
            return np.asarray(x).astype(float).tolist()
        out = {
            "config": {"n": cfg.n, "m": cfg.m, "cap": cfg.cap, "kappa": cfg.kappa,
                       "config_file": args.config,
                       "test_file": args.test, "test_sha1": _sha1(args.test),
                       "mode": cfg.mode, "lam": cfg.lam, "T_horizon": cfg.T_horizon,
                       "beta": getattr(cfg, "beta", None),
                       "soft": bool(args.soft), "mu": args.mu, "variants": want,
                       "ckpt": args.ckpt, "eval_n": args.eval_n,
                       "trained_n": saved["n"], "n_inst": int(coords.size(0)),
                       "seed": 99999},
            "methods": {k: {"served": arr(v["served"]), "dist": arr(v["dist"]),
                            "cost": arr(v["cost"]), "dead": arr(v["dead"]),
                            "viol": int(v["viol"])}
                        for k, v in res.items()},
        }
        if ref is not None:
            out["exact"] = {"served": arr(ref["served"]), "dist": arr(ref["dist"]),
                            "cost": arr(ref["cost"])}
        d = os.path.dirname(args.save)
        if d:
            os.makedirs(d, exist_ok=True)     # the write happens AFTER the full run;
                                              # a missing folder must not cost an hour
        with open(args.save, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nper-instance results saved -> {args.save}")


if __name__ == "__main__":
    main()