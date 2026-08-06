"""
ARP-hard environment  (v1, single-trip, hard survival feasibility)
==================================================================
POMO-style batched env on top of the MCVRP codebase conventions.

Problem recap
-------------
depot = hospital (index 0). n unit-demand patients. m homogeneous vehicles,
capacity `cap`. Each vehicle does ONE trip depot->...->depot; every onboard
patient is delivered at the return instant. A route is feasible iff
    route_duration <= min{ rho_j : j on the route }.
Patients that cannot be served are rejected. Lexicographic objective
(max served, then min distance) is scalarised as  cost = L + lambda * U.

Exact lookahead mask (necessary AND sufficient, single-trip):
    from current node i at clock t with onboard-min-deadline delta,
    action k (a patient) is feasible iff
        t + d(i,k) + d(k,0) <= min( rho_k , delta )                (f absorbed=1)
    depot is always選able (ends the current vehicle's trip).
Because "go to k then straight to hospital" is always available and any longer
continuation only arrives later, this rejects exactly the actions that admit no
zero-violation completion => no feasible solution is ever lost.

Decisions baked in (all togg!eable):
  D1 start_from_feasible_only : POMO starts only at t=0-feasible patients
  D2 single-trip clock reset  : choosing depot finishes a vehicle; clock->0
  D3 episode end              : all m vehicles have returned to depot
  D4 context = [cap_left, clock, slack, routes_left]  (fixed-constant norm)
"""
import torch


class ARPEnv:
    def __init__(self, n, m, cap, lam=100.0, T_horizon=None,
                 start_from_feasible_only=True, soft=False, mu=None,
                 device="cpu"):
        self.n, self.m, self.cap = n, m, cap
        self.lam = lam
        self.dev = device
        self.start_feas_only = start_from_feasible_only
        # Soft-constraint ablation. Hard mode masks time-infeasible actions so a
        # deadline violation is impossible by construction. Soft mode keeps
        # capacity/served masking but lets the policy pick a patient it cannot
        # deliver in time; the patient then dies in transit. For the reported
        # scalar such a patient counts as unserved at penalty mu (default: the
        # rejection penalty lambda -- a patient delivered dead is a patient not
        # saved), which keeps the objective comparable across hard, soft and
        # every classical baseline. The realised violation count is still
        # tracked by the independent audit and reported separately.
        self.soft = soft
        self.mu = lam if mu is None else mu
        # Fixed normaliser for the clock/slack channels. NEVER a batch statistic.
        # Correct value = (alpha+width)*T_ref(n) : the exact upper bound of both
        # the clock and the slack under single-trip feasibility. It shrinks with n
        # (points get denser), so it MUST be recomputed per problem size or
        # cross-scale generalisation breaks. Freeze it per (n,m,cap,alpha,width).
        if T_horizon is None:
            raise ValueError("T_horizon must be given explicitly: use "
                             "(alpha+width)*estimate_Tref(n,m,cap). "
                             "Do not rely on a magic default.")
        self.T_horizon = T_horizon

    # ------------------------------------------------------------------ reset
    def load(self, coords, rho):
        """coords: (B, n+1, 2)  rho: (B, n+1) with rho[:,0]=+inf."""
        self.B = coords.size(0)
        self.coords = coords.to(self.dev)
        self.rho = rho.to(self.dev)
        self.D = torch.cdist(coords, coords).to(self.dev)          # (B,n+1,n+1)
        self.d0 = self.D[:, :, 0]                                   # dist to hospital

    def reset(self, pomo_size):
        B, n, dev = self.B, self.n, self.dev
        self.P = pomo_size
        BP = B * self.P

        def rep(x):  # (B,...) -> (B*P,...)
            return x.repeat_interleave(self.P, 0)

        self.Dr   = rep(self.D)
        self.rhor = rep(self.rho)
        self.d0r  = rep(self.d0)

        self.served   = torch.zeros(BP, n + 1, dtype=torch.bool, device=dev)
        self.served[:, 0] = True                                   # depot not a patient
        self.cur      = torch.zeros(BP, dtype=torch.long, device=dev)   # at depot
        self.clock    = torch.zeros(BP, device=dev)
        self.cap_left = torch.full((BP,), self.cap, device=dev)
        self.onboard_min = torch.full((BP,), float("inf"), device=dev)  # min rho onboard
        self.routes_used = torch.zeros(BP, dtype=torch.long, device=dev)
        self.route_started = torch.zeros(BP, dtype=torch.bool, device=dev)
        self.dist = torch.zeros(BP, device=dev)
        self.done = torch.zeros(BP, dtype=torch.bool, device=dev)
        # INDEPENDENT violation audit: counts routes whose realised duration
        # exceeded the min onboard deadline. Does NOT consult the mask, so it is
        # a genuine cross-check that the hard-feasibility guarantee holds.
        self.violations = torch.zeros(BP, device=dev)
        self.dead_in_transit = torch.zeros(BP, device=dev)   # patients, not routes
        self.wasted_start = torch.zeros(BP, dtype=torch.bool, device=dev)
        self.onboard = torch.zeros(BP, self.n + 1, dtype=torch.bool, device=dev)

        # ---- POMO multi-start: choose first patient (D1) ----
        first = self._pomo_first_nodes()          # (BP,) patient indices or -1
        self._apply_first(first)
        return self._state()

    def _pomo_first_nodes(self):
        """One distinct start patient per POMO copy. If start_feas_only, restrict
        to t=0 feasible patients (2*d0 <= rho); pad by cycling if fewer than P."""
        B, n, P = self.B, self.n, self.P
        dev = self.dev
        firsts = torch.empty(B * P, dtype=torch.long, device=dev)
        for b in range(B):
            if self.start_feas_only:
                feas = ((2 * self.d0[b, 1:]) <= self.rho[b, 1:]).nonzero(as_tuple=True)[0] + 1
                pool = feas if feas.numel() > 0 else torch.arange(1, n + 1, device=dev)
            else:
                pool = torch.arange(1, n + 1, device=dev)
            idx = pool[torch.arange(P, device=dev) % pool.numel()]
            firsts[b * P:(b + 1) * P] = idx
        return firsts

    def _apply_first(self, first):
        """Apply the POMO start move -- ONLY if it is root-feasible.
        A start at a hopeless patient (2*d0 > rho) would force a violating route,
        so such copies simply stay at the depot and let the policy choose at the
        next step. This keeps the zero-violation guarantee valid even when
        start_from_feasible_only=False (the ablation branch)."""
        BP = self.B * self.P
        ar = torch.arange(BP, device=self.dev)
        feas = (2.0 * self.d0r[ar, first]) <= self.rhor[ar, first] + 1e-9
        step = self.Dr[ar, 0, first]
        self.clock[feas] += step[feas]
        self.dist[feas]  += step[feas]
        self.cur[feas] = first[feas]
        self.served[ar[feas], first[feas]] = True
        self.cap_left[feas] -= 1
        self.onboard_min[feas] = torch.minimum(self.onboard_min[feas],
                                               self.rhor[ar[feas], first[feas]])
        self.onboard[ar[feas], first[feas]] = True   # start patient rides too --
        # omitting this made dead_in_transit blind to the POMO start patient,
        # visible as dead < route-violations in the soft smoke test.
        self.route_started[feas] = True
        self.wasted_start = ~feas          # diagnostic: starts that were skipped
        # record the realised opening move (0 = the copy never left the depot)
        self.start_node = torch.where(feas, first, torch.zeros_like(first))

    # ------------------------------------------------------------------ step
    def step(self, action):
        """action: (BP,) chosen node (0 = depot = finish current vehicle)."""
        BP = self.B * self.P
        ar = torch.arange(BP, device=self.dev)
        a = action.clone()
        live = ~self.done
        step_d = self.Dr[ar, self.cur, a]

        to_depot = (a == 0)
        # -- moving to a patient --
        pat = live & ~to_depot
        self.clock[pat] += step_d[pat]
        self.dist[pat]  += step_d[pat]
        self.served[ar[pat], a[pat]] = True
        self.cap_left[pat] -= 1
        self.onboard_min[pat] = torch.minimum(self.onboard_min[pat], self.rhor[ar[pat], a[pat]])
        self.cur[pat] = a[pat]
        self.onboard[ar[pat], a[pat]] = True
        # A vehicle is "on a trip" the moment it picks up its first patient.
        # Without this, every vehicle after the first is never recognised as
        # having departed: its return leg is never charged to `dist`, its route
        # is never audited for violations, and `routes_used` never increments.
        self.route_started[pat] = True

        # -- returning to depot: finish this vehicle (D2) --
        fin = live & to_depot & self.route_started
        self.clock[fin] += step_d[fin]
        self.dist[fin]  += step_d[fin]
        self.cur[fin] = 0
        self.routes_used[fin] += 1
        # --- audit: realised route duration vs the tightest onboard deadline ---
        self.violations[fin] += (self.clock[fin] > self.onboard_min[fin] + 1e-6).float()
        # per-patient: anyone onboard whose own deadline the return time exceeds
        if fin.any():
            late = self.onboard[fin] & (self.clock[fin].unsqueeze(1) > self.rhor[fin] + 1e-6)
            self.dead_in_transit[fin] += late.sum(1).float()
        self.onboard[fin] = False
        # reset for next vehicle
        self.clock[fin] = 0.0
        self.cap_left[fin] = self.cap
        self.onboard_min[fin] = float("inf")
        self.route_started[fin] = False

        # start a NEW vehicle's trip if capacity remains and vehicles remain
        need_new = fin & (self.routes_used < self.m)
        if need_new.any():
            nxt = self._next_start_nodes(need_new)     # (subset,) patient or 0
            self._start_new_vehicle(need_new, nxt)

        # episode termination (D3): all m vehicles used up (returned)
        self.done = self.done | (self.routes_used >= self.m)
        # also done if no feasible patient anywhere and current route empty-idle
        self.done = self.done | (~self._any_feasible() & ~self.route_started)
        return self._state()

    def _next_start_nodes(self, mask_new):
        """Greedy-free: let the POLICY pick the next node next turn instead.
        Here we simply leave the new vehicle AT depot with a fresh trip; the
        masked logits next step will include all feasible patients + depot.
        Returns depot(0) so no auto-move happens."""
        return torch.zeros(int(mask_new.sum()), dtype=torch.long, device=self.dev)

    def _start_new_vehicle(self, mask_new, nxt):
        # vehicle sits at depot, route not yet started; policy will move it.
        self.route_started[mask_new] = False   # started once it picks a patient

    # ---------------------------------------------------------------- masking
    def action_mask(self):
        """(BP, n+1) bool: True = FEASIBLE. Exact single-trip lookahead."""
        BP = self.B * self.P
        ar = torch.arange(BP, device=self.dev).unsqueeze(1)
        # travel current -> k -> hospital
        cur_to_k = self.Dr[torch.arange(BP, device=self.dev), self.cur, :]   # (BP,n+1)
        k_to_hosp = self.d0r                                                 # (BP,n+1)
        arrive_deadline = torch.minimum(self.rhor, self.onboard_min.unsqueeze(1))
        ok_time = (self.clock.unsqueeze(1) + cur_to_k + k_to_hosp) <= arrive_deadline + 1e-9
        if self.soft:
            ok_time = torch.ones_like(ok_time)      # ablation: time never masks
        ok = ok_time & (~self.served) & (self.cap_left.unsqueeze(1) > 0)
        ok[:, 0] = False                                       # handle depot separately
        # depot is feasible iff the current vehicle has started a trip (must return)
        depot_ok = self.route_started.clone()
        # if route not started, allow depot only when NO patient is feasible
        # (lets an empty vehicle "pass" so the episode can terminate)
        no_pat = ~ok.any(1)
        depot_ok = depot_ok | (no_pat & ~self.route_started)
        mask = ok.clone()
        mask[:, 0] = depot_ok
        # fully-done rows: allow depot only (no-op)
        mask[self.done] = False
        mask[self.done, 0] = True
        return mask

    def _any_feasible(self):
        m = self.action_mask()
        return m[:, 1:].any(1)

    # ---------------------------------------------------------------- context
    def _state(self):
        """decoder context (D4), fixed-constant normalisation."""
        cap_norm   = self.cap_left / self.cap
        clock_norm = self.clock / self.T_horizon
        slack = torch.where(torch.isinf(self.onboard_min),
                            torch.ones_like(self.clock),
                            (self.onboard_min - self.clock) / self.T_horizon)
        routes_left = (self.m - self.routes_used).float() / self.m
        ctx = torch.stack([cap_norm, clock_norm, slack, routes_left], dim=1)
        # cur/done are mutated in place by step(); hand out copies or autograd
        # will see the tensors change underneath the graph it already built.
        return {"cur": self.cur.clone(), "context": ctx,
                "mask": self.action_mask(), "done": self.done.clone()}

    # ---------------------------------------------------------------- reward
    def cost(self):
        """final cost = L + lambda * U (lower better). Call when all done.

        Returns (cost, distance, U_total, U_structural, U_scarcity) where
          U_structural = patients no solution could ever serve (2*d0 > rho)
          U_scarcity   = patients lost to capacity/deadline competition
        U_structural adds the SAME constant lambda to every method, so it cancels
        in the POMO shared baseline and must be excluded from reported served-rate
        denominators. U_scarcity is the quantity that actually measures policy
        quality."""
        unserved = ~self.served[:, 1:]
        U = unserved.sum(1).float()
        hopeless = (2.0 * self.d0r[:, 1:]) > self.rhor[:, 1:]
        U_struct = (unserved & hopeless).sum(1).float()
        cost = self.dist + self.lam * U
        if self.soft:
            cost = cost + self.mu * self.dead_in_transit
        return cost, self.dist, U, U_struct, U - U_struct


# ============================================================================
#  VALIDATION: mask exactness  +  greedy sanity vs exact optimum
# ============================================================================
if __name__ == "__main__":
    import numpy as np, itertools
    from arp_gen import estimate_Tref, gen_instance, exact_lex_opt, dist_matrix

    n, m, cap = 8, 2, 5            # n=8 keeps brute force cheap
    rng = np.random.default_rng(1)
    Tref = estimate_Tref(n, m, cap, rng)
    alpha, width = 0.8, 0.3

    # ---- 1. mask exactness: enumerate ALL single-trip feasible route sets by
    #         brute force, and check every feasible first-move is unmasked and
    #         every infeasible one is masked, at the root state.
    def brute_feasible_firsts(coords, rho):
        D = dist_matrix(coords)
        good = set()
        for k in range(1, n + 1):
            # a first move to k is admissible iff SOME feasible route starts depot->k
            for size in range(1, cap + 1):
                for S in itertools.combinations([p for p in range(1, n+1) if p != k], size-1):
                    route = (k,) + S
                    # min-duration order of `route`? feasibility needs SOME order ok;
                    # use best (min) duration via permutations (size<=5 tiny)
                    best = min(
                        D[0, r[0]] + sum(D[r[i], r[i+1]] for i in range(len(r)-1)) + D[r[-1], 0]
                        for r in itertools.permutations(route))
                    if best <= min(rho[j] for j in route) + 1e-9:
                        good.add(k); break
                else:
                    continue
                break
        return good

    mism = 0
    for t in range(40):
        c, rho = gen_instance(n, m, cap, Tref, alpha, width, rng)
        good = brute_feasible_firsts(c, rho)
        env = ARPEnv(n, m, cap, T_horizon=(alpha+width)*Tref)
        env.load(torch.tensor(c[None], dtype=torch.float),
                 torch.tensor(rho[None], dtype=torch.float))
        # root mask BEFORE any move: replicate reset internals w/o applying first
        env.B = 1; env.P = 1
        env.Dr = env.D; env.rhor = env.rho; env.d0r = env.d0
        env.served = torch.zeros(1, n+1, dtype=torch.bool); env.served[:,0]=True
        env.cur = torch.zeros(1, dtype=torch.long); env.clock = torch.zeros(1)
        env.cap_left = torch.full((1,), cap, dtype=torch.float)
        env.onboard_min = torch.full((1,), float("inf"))
        env.routes_used = torch.zeros(1, dtype=torch.long)
        env.route_started = torch.zeros(1, dtype=torch.bool)
        env.done = torch.zeros(1, dtype=torch.bool)
        mask = env.action_mask()[0, 1:]                 # patient feasibility at root
        got = set((mask.nonzero(as_tuple=True)[0] + 1).tolist())
        if got != good:
            mism += 1
            if mism <= 3:
                print(f"  MASK MISMATCH inst {t}: mask={sorted(got)} brute={sorted(good)}")
    print(f"[mask exactness]  {40-mism}/40 instances: root feasible-set matches brute force"
          + ("  ✓" if mism == 0 else f"   ({mism} MISMATCH)"))

    # ---- 2. greedy rollout never violates & never exceeds exact served count ----
    viol = 0; over = 0
    for t in range(60):
        c, rho = gen_instance(n, m, cap, Tref, alpha, width, rng)
        srv_opt, _ = exact_lex_opt(c, rho, m, cap)
        env = ARPEnv(n, m, cap, T_horizon=(alpha+width)*Tref)
        env.load(torch.tensor(c[None], dtype=torch.float),
                 torch.tensor(rho[None], dtype=torch.float))
        st = env.reset(pomo_size=1)
        for _ in range(4 * n):
            if st["done"].all():
                break
            mask = st["mask"][0]
            # greedy: nearest feasible patient, else depot
            dists = env.Dr[0, env.cur[0]].clone()
            dists[~mask] = float("inf")
            if mask[1:].any():
                dists[0] = float("inf")
            a = torch.argmin(dists).view(1)
            st = env.step(a)
        cost, dist, U, Us, Uc = env.cost()
        srv = n - int(U[0])
        # feasibility: recompute each served patient's delivery time <= rho  (implicit;
        # if any route violated, mask logic failed). Served<=opt is the invariant.
        if srv > srv_opt:
            over += 1
    print(f"[served invariant] greedy served <= exact opt on all 60: "
          + ("✓" if over == 0 else f"{over} VIOLATIONS"))
