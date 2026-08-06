import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np, torch, json, time
from arp_eval import _run
from arp_data import ARPConfig
from arp_model import ARPModel, seq_to_routes
from arp_repair import repair
from arp_lns import lns

CKPT   = "./model/hard_n50_s1.pt"


def mk_cfg_from_ckpt(ck, eval_n=None, beta=None):
    saved = ck["cfg"]
    kw = dict(n=eval_n or saved["n"], cap=saved["cap"], kappa=saved["kappa"],
              mode=saved["mode"], lam=saved["lam"])
    if saved["mode"] == "slack":
        kw["beta"] = beta if beta is not None else saved["beta"]
        kw["width_rel"] = saved.get("width_rel", 0.375)
    else:
        kw["alpha"] = saved["alpha"]
        kw["width"] = saved["width"]
    return ARPConfig(**kw)
TEST   = "./data/test_n50_1000.pt"
EXACT  = "./result/n50/exact_b035_1000.json"
N_INST = 128
K, ITERS, POOL = 2, 40, 16

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck  = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = mk_cfg_from_ckpt(ck)                        # n/m/cap/lam/beta 全从 ckpt 来
model = ARPModel().to(dev); model.load_state_dict(ck["model"]); model.eval()

blob = torch.load(TEST, map_location="cpu", weights_only=False)
coords, rho = blob["coords"][:N_INST], blob["rho"][:N_INST]

cost, dist, U, Us, dead, start, acts, viol = _run(
    model, cfg, coords.to(dev), rho.to(dev), dev, greedy=True, reps=1, aug=True)
best = cost.argmin(dim=1)
C, R = coords.numpy().astype(float), rho.numpy().astype(float)

rows = []
for i in range(N_INST):
    r0 = seq_to_routes(start[i, best[i]], acts[i, best[i]])
    r0 = [list(r) for r in r0 if len(r)]
    r1, st1  = repair(C[i], R[i], r0, cfg.cap, cfg.m)
    t = time.time()
    r2, st = lns(r1, C[i], R[i], cfg.m, cfg.cap, cfg.lam,
                 iters=ITERS, k=K, pool_cap=POOL, seed=i)
    rows.append(dict(
        s_pomo=sum(len(r) for r in r0), s_rep=sum(len(r) for r in r1),
        d_rep=st1["dist_out"], s_lns=st["served_out"], d_lns=st["dist_out"],
        acc=st["accepted"], cols=st["cols_max"], sec=time.time()-t))

f = lambda k: np.mean([r[k] for r in rows])
ex = json.load(open(EXACT)); s_ex = np.mean(ex["exact"]["served"][:N_INST])
print(f"POMO aug8   {f('s_pomo'):7.3f}")
print(f"+repair     {f('s_rep'):7.3f}   dist {f('d_rep'):7.4f}")
print(f"+LNS k={K}    {f('s_lns'):7.3f}   dist {f('d_lns'):7.4f}")
print(f"exact       {s_ex:7.3f}   剩余 gap {s_ex-f('s_lns'):.3f}")
print(f"accepted {f('acc'):.2f}/inst   cols<= {max(r['cols'] for r in rows)}   "
      f"{f('sec'):.2f} s/inst")