"""
ARP-hard  |  POMO-style attention policy
=========================================
Follows the conventions of MCVRPModel.py (embed_dim=128, 8 heads, 6 encoder
layers, nn.TransformerEncoderLayer, decoder = context-projection + MHA + dot
product logits) so the two codebases stay readable side by side.

Deltas vs MCVRPModel
--------------------
1. Node features. Depot gets its own linear (2-dim). A patient gets 4 dims:
       [ x, y, rho_j / T_h, P_j / T_h ]      with  P_j = rho_j - d(j, hospital)
   P_j is the derived pickup deadline. Ahmadi uses it only inside her mask;
   feeding it to the encoder is free information and is ablated separately.

2. Decoder context is 4-dimensional (MCVRP used per-compartment capacities):
       [ cap_left/cap , clock/T_h , slack/T_h , routes_left/m ]
   `slack` = (min onboard deadline - clock) is the quantity the hard constraint
   actually turns on, and is the channel POMO-DC lacks.

3. Normalisation of the time channels uses the FIXED constant T_h from the
   config, never a batch statistic. POMO-DC divides by the running batch max,
   which makes the input scale drift with decoding progress.

Mask convention
---------------
   env.action_mask()  : True = FEASIBLE   (ARPEnv)
   masked_fill / MHA  : True = BLOCKED    (torch)
The single conversion point is `logits.masked_fill(~feasible, -inf)` below.
Nothing else in this file may flip it.
"""
import math
import torch
import torch.nn as nn


class ARPEncoder(nn.Module):
    def __init__(self, embed_dim=128, num_heads=8, num_layers=6):
        super().__init__()
        self.embed_depot = nn.Linear(2, embed_dim)
        self.embed_patient = nn.Linear(4, embed_dim)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads,
                dim_feedforward=embed_dim * 4, dropout=0.0,
                activation="relu", batch_first=True)
            for _ in range(num_layers)])

    def forward(self, coords, rho, T_h, use_pickup_deadline=True):
        """coords (B,n+1,2), rho (B,n+1) with rho[:,0]=inf -> (B,n+1,embed)."""
        d0 = torch.cdist(coords, coords)[:, :, 0]                 # (B,n+1)
        rho_p = rho[:, 1:] / T_h
        P_p = (rho[:, 1:] - d0[:, 1:]) / T_h                      # pickup deadline
        if not use_pickup_deadline:
            P_p = torch.zeros_like(P_p)                           # ablation switch
        feat_p = torch.cat([coords[:, 1:, :], rho_p[..., None], P_p[..., None]], dim=-1)
        h = torch.cat([self.embed_depot(coords[:, :1, :]),
                       self.embed_patient(feat_p)], dim=1)
        for layer in self.layers:
            h = layer(h)
        return h


class ARPDecoder(nn.Module):
    def __init__(self, embed_dim=128, num_heads=8, context_dim=4, logit_clip=10.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.logit_clip = logit_clip
        # [graph_embed ; current_node_embed ; state context]
        self.context_proj = nn.Linear(embed_dim * 2 + context_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, emb, graph_emb, cur, ctx, feasible):
        """emb (BP,N,d) | graph_emb (BP,d) | cur (BP,) | ctx (BP,C)
        feasible (BP,N) bool, True = allowed.  -> logits (BP,N)"""
        BP, N, d = emb.shape
        ar = torch.arange(BP, device=emb.device)
        cur_emb = emb[ar, cur]                                    # (BP,d)
        q = self.context_proj(torch.cat([graph_emb, cur_emb, ctx], dim=-1))
        q = q.unsqueeze(1)                                        # (BP,1,d)
        # attend only over feasible nodes (at least the depot is always feasible)
        out, _ = self.attn(q, emb, emb, key_padding_mask=~feasible)
        logits = torch.bmm(out, emb.transpose(1, 2)).squeeze(1) / math.sqrt(d)
        logits = self.logit_clip * torch.tanh(logits)             # POMO clipping
        return logits.masked_fill(~feasible, float("-inf"))


class ARPModel(nn.Module):
    def __init__(self, embed_dim=128, num_heads=8, num_layers=6,
                 context_dim=4, logit_clip=10.0, use_pickup_deadline=True):
        super().__init__()
        self.encoder = ARPEncoder(embed_dim, num_heads, num_layers)
        self.decoder = ARPDecoder(embed_dim, num_heads, context_dim, logit_clip)
        self.use_pickup_deadline = use_pickup_deadline

    def pre_forward(self, coords, rho, T_h, pomo_size):
        """Encode once per instance, then broadcast to the POMO copies."""
        emb = self.encoder(coords, rho, T_h, self.use_pickup_deadline)  # (B,N,d)
        graph = emb.mean(dim=1)                                          # (B,d)
        self.emb = emb.repeat_interleave(pomo_size, 0)                   # (BP,N,d)
        self.graph = graph.repeat_interleave(pomo_size, 0)               # (BP,d)

    def forward(self, state, greedy=False):
        logits = self.decoder(self.emb, self.graph,
                              state["cur"], state["context"], state["mask"])
        probs = torch.softmax(logits, dim=-1)
        if greedy:
            action = probs.argmax(dim=-1)
        else:
            action = torch.multinomial(probs, 1).squeeze(-1)
        logp = torch.log(probs.gather(1, action[:, None]).squeeze(-1) + 1e-12)
        return action, logp


@torch.no_grad()
def _noop():
    pass


def rollout(model, env, coords, rho, cfg, pomo_size=None, greedy=False):
    """One full POMO rollout. Returns dict of tensors shaped (B, P)."""
    B = coords.size(0)
    P = pomo_size or cfg.n
    env.load(coords, rho)
    state = env.reset(pomo_size=P)
    model.pre_forward(coords, rho, cfg.T_horizon, P)

    logps, acts = [], []
    max_steps = 2 * (cfg.n + cfg.m) + 4
    for _ in range(max_steps):
        if state["done"].all():
            break
        action, logp = model(state, greedy=greedy)
        # frozen trajectories must not accumulate gradient
        logp = logp * (~state["done"]).float()
        logps.append(logp)
        acts.append(torch.where(state["done"], torch.zeros_like(action), action))
        state = env.step(action)

    cost, dist, U, U_struct, U_scar = env.cost()
    logp_sum = torch.stack(logps, 0).sum(0) if logps else torch.zeros(B * P)
    r = lambda t: t.view(B, P)
    return {"cost": r(cost), "dist": r(dist), "U": r(U),
            "U_struct": r(U_struct), "U_scar": r(U_scar),
            "logp": r(logp_sum), "viol": r(env.violations),
            "dead": r(env.dead_in_transit),
            "wasted": r(env.wasted_start.float()),
            # full trajectory, for post-hoc route improvement:
            "start": env.start_node.view(B, P),
            "actions": (torch.stack(acts, -1) if acts
                        else torch.zeros(B * P, 0, dtype=torch.long)).view(B, P, -1)}


def seq_to_routes(start, actions):
    """(start_node, action_sequence) -> list of routes, splitting on the depot.
    A start of 0 means the POMO start patient was hopeless and was skipped;
    empty segments (a vehicle that never departed) are dropped."""
    routes, cur = [], []
    for nd in [int(start)] + [int(a) for a in actions]:
        if nd == 0:
            if cur:
                routes.append(cur)
                cur = []
        else:
            cur.append(nd)
    if cur:
        routes.append(cur)
    return routes


def two_opt_route(route, D, max_pass=30):
    """Within-route 2-opt. SAFE BY CONSTRUCTION here: feasibility is
    `route_duration <= min_j rho_j`, whose right-hand side depends only on the
    SET of patients, and 2-opt only ever shortens the duration. So an improving
    move can never turn a feasible route infeasible -- no feasibility check is
    needed inside the loop."""
    r = list(route)
    for _ in range(max_pass):
        improved = False
        for i in range(len(r) - 1):
            for j in range(i + 2, len(r)):
                a = [0] + r + [0]
                if D[a[i], a[j + 1]] + D[a[i + 1], a[j + 2]] < \
                   D[a[i], a[i + 1]] + D[a[j + 1], a[j + 2]] - 1e-12:
                    r[i:j + 1] = r[i:j + 1][::-1]
                    improved = True
        if not improved:
            break
    return r


AUG8 = [lambda x, y: (x, y),         lambda x, y: (y, x),
        lambda x, y: (x, 1 - y),     lambda x, y: (1 - y, x),
        lambda x, y: (1 - x, y),     lambda x, y: (y, 1 - x),
        lambda x, y: (1 - x, 1 - y), lambda x, y: (1 - y, 1 - x)]


def augment8(coords):
    """The 8 dihedral maps of the unit square. All are isometries, so travel
    times -- and therefore every survival deadline -- are unchanged. This is why
    8-fold augmentation is valid for ARP and not merely borrowed from CVRP."""
    outs = []
    for f in AUG8:
        x, y = f(coords[..., 0], coords[..., 1])
        outs.append(torch.stack([x, y], dim=-1))
    return torch.cat(outs, dim=0)
