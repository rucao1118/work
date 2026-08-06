"""Gap to the exact lexicographic optimum on the frozen test set (n<=10, m<=2)."""
import numpy as np, torch, time
from arp_data import ARPConfig, make_test_set
from arp_env import ARPEnv
from arp_model import ARPModel, rollout
from arp_gen import exact_lex_opt

cfg = ARPConfig(n=10, mode="calibrated")
test = make_test_set(cfg, 128, seed=99999)
C, R = test["coords"], test["rho"]

ck = torch.load("arp_model.pt", weights_only=False)
model = ARPModel(); model.load_state_dict(ck["model"]); model.eval()

t0 = time.time()
opt_srv, opt_dist = [], []
for i in range(len(C)):
    s, d = exact_lex_opt(C[i].numpy().astype(np.float64), R[i].numpy().astype(np.float64),
                         cfg.m, cfg.cap)
    opt_srv.append(s); opt_dist.append(d)
opt_srv = np.array(opt_srv); opt_dist = np.array(opt_dist)
print(f"exact solver: {time.time()-t0:.0f}s for {len(C)} instances")

env = ARPEnv(cfg.n, cfg.m, cfg.cap, lam=cfg.lam, T_horizon=cfg.T_horizon)
with torch.no_grad():
    out = rollout(model, env, C, R, cfg, greedy=True)
best = out["cost"].min(1); idx = best.indices
pick = lambda t: t.gather(1, idx[:,None]).squeeze(1).numpy()
mdl_srv = cfg.n - pick(out["U"]); mdl_dist = pick(out["dist"])
hope = pick(out["U_struct"])

opt_cost = opt_dist + cfg.lam*(cfg.n - opt_srv)
mdl_cost = mdl_dist + cfg.lam*(cfg.n - mdl_srv)
gap = (mdl_cost - opt_cost) / np.maximum(opt_cost, 1e-9)

print(f"\n{'':14}{'optimal':>10}{'POMO(6ep)':>12}")
print(f"{'served':14}{opt_srv.mean():10.2f}{mdl_srv.mean():12.2f}   / {cfg.n}")
print(f"{'served% (servable)':14}{100*opt_srv.mean()/(cfg.n-hope.mean()):10.1f}%"
      f"{100*mdl_srv.mean()/(cfg.n-hope.mean()):11.1f}%")
print(f"{'distance':14}{opt_dist.mean():10.3f}{mdl_dist.mean():12.3f}")
print(f"{'objective':14}{opt_cost.mean():10.2f}{mdl_cost.mean():12.2f}")
print(f"\nmean per-instance gap : {100*gap.mean():.2f}%")
print(f"instances at optimum  : {100*(mdl_cost <= opt_cost+1e-6).mean():.1f}%")
print(f"instances served == opt: {100*(mdl_srv == opt_srv).mean():.1f}%")
print(f"hopeless per instance : {hope.mean():.2f}")
