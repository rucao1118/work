"""
ARP-hard  |  POMO REINFORCE training
=====================================
Central hypothesis under test
-----------------------------
Ahmadi (IET ITS 2026) reports that hard temporal masking "overly restricted
exploration and induced overly conservative behaviour", and therefore drops to
soft penalties. Her trainer is a single-trajectory actor-critic. The claim here
is that the failure is a property of that training regime, not of the mask:
POMO's n-start rollouts plus a shared baseline supply enough structured
exploration to keep a hard-feasible policy from collapsing to mass rejection.

The run is therefore instrumented to falsify itself early. Every epoch prints:
  viol      -- realised deadline violations, audited independently of the mask.
               MUST stay exactly 0. Anything else means the mask was bypassed.
  U_scar    -- patients lost to scarcity (the quantity policy quality moves).
               If this climbs towards n the policy IS collapsing to rejection
               and the hypothesis is being falsified -- stop and change the
               exploration scheme rather than training longer.
  served%   -- denominator excludes structurally hopeless patients.
  wasted%   -- POMO starts skipped because the start patient was hopeless.
               Only non-zero when --no_start_filter is passed; it is what the
               start-filtering ablation measures.

The lambda term dominates the advantage whenever two rollouts serve a different
number of patients, which is CORRECT (the objective is lexicographic) but leaves
the distance signal invisible in absolute scale. Per-instance standardisation of
the advantage fixes the scale without disturbing the ordering; --no_adv_norm
turns it off for the ablation.
"""
import argparse
import time

import numpy as np
import torch

from arp_data import ARPConfig, generate_batch, make_test_set
from arp_env import ARPEnv
from arp_model import ARPModel, rollout


def evaluate(model, cfg, coords, rho, device, greedy=True, pomo_size=None):
    model.eval()
    env = ARPEnv(cfg.n, cfg.m, cfg.cap, lam=cfg.lam,
                 T_horizon=cfg.T_horizon, device=device)
    with torch.no_grad():
        out = rollout(model, env, coords.to(device), rho.to(device), cfg,
                      pomo_size=pomo_size, greedy=greedy)
    best = out["cost"].min(dim=1)                       # POMO: best of P starts
    idx = best.indices
    pick = lambda t: t.gather(1, idx[:, None]).squeeze(1)
    n_hope = out["U_struct"].gather(1, idx[:, None]).squeeze(1)
    served = cfg.n - pick(out["U"])
    denom = (cfg.n - n_hope).clamp(min=1)
    model.train()
    return {"cost": best.values.mean().item(),
            "dist": pick(out["dist"]).mean().item(),
            "served_pct": (served / denom).mean().item() * 100,
            "U_scar": pick(out["U_scar"]).mean().item(),
            "U_struct": n_hope.mean().item(),
            "viol": out["viol"].sum().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--cap", type=int, default=5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--width", type=float, default=0.30)
    ap.add_argument("--mode", type=str, default="slack")
    ap.add_argument("--beta", type=float, default=0.30,
                    help="slack-mode tightness; use the per-size calibrated value")
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--steps_per_epoch", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no_adv_norm", action="store_true",
                    help="ablation: raw shared-baseline advantage")
    ap.add_argument("--no_start_filter", action="store_true",
                    help="ablation: POMO starts include hopeless patients")
    ap.add_argument("--no_pickup_deadline", action="store_true",
                    help="ablation: drop P_j from the node features")
    ap.add_argument("--soft", action="store_true",
                    help="ablation: replace the hard lookahead mask with a soft "
                         "penalty, the constraint treatment Ahmadi settled on "
                         "after reporting that hard masking 'overly restricted "
                         "exploration'. Same architecture, same POMO training, "
                         "same objective; the ONLY change is that time-infeasible "
                         "actions stay selectable and each dead-in-transit "
                         "patient costs mu instead of being prevented. Reported "
                         "cost counts a dead patient as unserved (mu=lambda by "
                         "default: delivering a corpse helps nobody), so the "
                         "scalar remains comparable with every other method.")
    ap.add_argument("--mu", type=float, default=None,
                    help="soft-violation penalty (default: lambda)")
    ap.add_argument("--test_size", type=int, default=256)
    ap.add_argument("--save", type=str, default="arp_model.pt")
    ap.add_argument("--resume", type=str, default=None,
                    help="resume from the <save>.latest checkpoint of an interrupted run")
    ap.add_argument("--ckpt_every", type=int, default=1,
                    help="write <save>.latest every k epochs (0 = off)")
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation: effective batch = batch * accum")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = ARPConfig(n=args.n, cap=args.cap, kappa=args.kappa, alpha=args.alpha,
                    width=args.width, beta=args.beta, mode=args.mode, lam=args.lam)
    print(cfg.describe())
    print(f"device={device}  adv_norm={not args.no_adv_norm}  "
          f"start_filter={not args.no_start_filter}  "
          f"pickup_deadline={not args.no_pickup_deadline}\n")

    # frozen evaluation set -- generated once, never regenerated
    test = make_test_set(cfg, args.test_size, seed=99999)
    test_coords, test_rho = test["coords"], test["rho"]

    model = ARPModel(embed_dim=args.embed, num_layers=args.layers,
                     use_pickup_deadline=not args.no_pickup_deadline).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    env = ARPEnv(cfg.n, cfg.m, cfg.cap, lam=cfg.lam, T_horizon=cfg.T_horizon,
                 start_from_feasible_only=not args.no_start_filter,
                 soft=args.soft, mu=args.mu, device=device)
    rng = np.random.default_rng(args.seed)

    print(f"{'ep':>4} {'cost':>9} {'dist':>7} {'served%':>8} {'U_scar':>7} "
          f"{'viol':>5} {'wasted%':>8} {'te_cost':>9} {'te_srv%':>8} {'s':>5}")
    print("-" * 82)

    start_ep = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])          # Adam动量必须一起恢复
        start_ep = ck["ep"]
        rng.bit_generator.state = ck["np_rng"]    # 数据流从断点继续
        torch.set_rng_state(ck["torch_rng"].cpu())
        if device == "cuda" and "cuda_rng" in ck:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        print(f"resumed from {args.resume} at epoch {start_ep}")

    for ep in range(start_ep + 1, args.epochs + 1):
        t0 = time.time()
        agg = {k: 0.0 for k in ["cost", "dist", "srv", "scar", "viol", "wasted"]}
        for _ in range(args.steps_per_epoch):
            opt.zero_grad()
            for _a in range(args.accum):
                coords, rho = generate_batch(cfg, args.batch, rng)
                out = rollout(model, env, coords.to(device), rho.to(device), cfg)

                R = -out["cost"]                                   # (B,P) higher better
                adv = R - R.mean(dim=1, keepdim=True)              # POMO shared baseline
                if not args.no_adv_norm:
                    adv = adv / (R.std(dim=1, keepdim=True) + 1e-6)
                loss = -(adv.detach() * out["logp"]).mean() / args.accum
                loss.backward()

                hope = out["U_struct"]
                agg["cost"] += out["cost"].min(1).values.mean().item()
                agg["dist"] += out["dist"].mean().item()
                agg["srv"] += ((cfg.n - out["U"]) / (cfg.n - hope).clamp(min=1)).mean().item()
                agg["scar"] += out["U_scar"].mean().item()
                agg["viol"] += out["viol"].sum().item()
                agg["wasted"] += out["wasted"].mean().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        for k in agg:
            if k != "viol":
                agg[k] /= (args.steps_per_epoch * args.accum)

        te = evaluate(model, cfg, test_coords, test_rho, device)
        print(f"{ep:4d} {agg['cost']:9.3f} {agg['dist']:7.3f} {100*agg['srv']:7.2f}% "
              f"{agg['scar']:7.2f} {int(agg['viol']):5d} {100*agg['wasted']:7.2f}% "
              f"{te['cost']:9.3f} {te['served_pct']:7.2f}% {time.time()-t0:5.1f}")

        if args.ckpt_every and ep % args.ckpt_every == 0:
            state = {"model": model.state_dict(), "optim": opt.state_dict(),
                     "ep": ep, "cfg": cfg.__dict__, "args": vars(args),
                     "np_rng": rng.bit_generator.state,
                     "torch_rng": torch.get_rng_state()}
            if device == "cuda":
                state["cuda_rng"] = torch.cuda.get_rng_state()
            torch.save(state, args.save + ".latest")

        if agg["viol"] > 0 and not args.soft:
            print("\n  !! VIOLATIONS DETECTED -- the hard-feasibility guarantee is broken.")
            print("     The mask was bypassed somewhere; stop and fix before training on.")
            break
        if ep >= 5 and agg["scar"] > 0.9 * cfg.n:
            print("\n  !! POLICY COLLAPSE -- nearly every patient is being rejected.")
            print("     This is the failure mode Ahmadi reports. Change the exploration")
            print("     scheme (pomo starts / advantage scaling); more epochs will not help.")
            break

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "args": vars(args)},
               args.save)
    print(f"\nsaved -> {args.save}")


if __name__ == "__main__":
    main()