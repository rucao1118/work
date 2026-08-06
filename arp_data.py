"""
ARP-hard  |  batched instance generator + frozen test sets
===========================================================
Everything lives in normalised units: coordinates in [0,1]^2 and speed f = 1,
so a Euclidean distance IS a travel time. Ahmadi's raw units (100x100 km grid,
f = 2 distance-units per time-unit) map into this frame by

        travel_time_raw = d_raw / f = (100 * d_norm) / 2 = 50 * d_norm
   =>   rho_norm = rho_raw / 50

which is applied automatically by the `ahmadi_*` modes below.

Three instance modes
--------------------
  "calibrated"    rho_j ~ U[alpha*T_ref, (alpha+width)*T_ref]      <-- main experiments
  "ahmadi_paper"  rho_j ~ U[240, 360] / 50   (IET ITS 2026 text)
  "ahmadi_repo"   rho_j ~ U[360, 460] / 50   (github ARP_DeepRL_attention)

T_ref is the mean per-vehicle route duration of the DEADLINE-FREE solution, so
alpha is a scale-free tightness knob: alpha = 0.8 means "a patient's survival
time is 0.8x the duration a vehicle would normally need". T_ref shrinks as n
grows (points get denser), which is why it is recomputed per problem size.

Structurally hopeless patients (2*d(j,depot) > rho_j) are KEPT, not resampled:
they cost every method the same constant lambda so they cancel in the POMO
shared baseline, and keeping them lets us split unserved into
"hopeless" (unavoidable) vs "scarcity" (what actually measures policy quality).
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from dataclasses import dataclass, field

import numpy as np
import torch

from arp_gen import estimate_Tref

# Ahmadi's raw-to-normalised time factor: loc_scale / speed = 100 / 2
AHMADI_TIME_FACTOR = 50.0


@dataclass
class ARPConfig:
    n: int = 10
    cap: int = 5
    kappa: float = 1.0                    # fleet slack = m*cap/n
    alpha: float = 0.8                    # tightness (calibrated mode)
    width: float = 0.30                   # deadline heterogeneity
    beta: float = 0.30                    # tightness (slack mode)
    width_rel: float = 0.375              # sigma width as a fraction of beta
    mode: str = "slack"                   # slack | calibrated | ahmadi_paper | ahmadi_repo
    lam: float = 100.0                    # rejection penalty (lexicographic)
    seed_Tref: int = 0
    # filled in by __post_init__
    m: int = field(init=False)
    sigma_lo: float = field(init=False, default=0.0)
    sigma_hi: float = field(init=False, default=0.0)
    T_ref: float = field(init=False)
    T_horizon: float = field(init=False)
    rho_lo: float = field(init=False)
    rho_hi: float = field(init=False)

    def __post_init__(self):
        self.m = max(1, int(round(self.kappa * self.n / self.cap)))
        rng = np.random.default_rng(self.seed_Tref)
        self.T_ref = estimate_Tref(self.n, self.m, self.cap, rng, n_samples=200)

        if self.mode == "slack":
            # rho_j = 2*d(j,hospital) + sigma_j  with sigma_j ~ U[b*T_ref, (b+w*b)*T_ref]
            #
            # Position-independent deadlines (the `calibrated` mode, and Ahmadi's
            # generator) have a pathology that only shows up at scale: tightening
            # them removes FAR patients -- 2*d(j,0) > rho_j, unsavable by anyone --
            # long before it makes the grouping decision hard. Measured at n=50,
            # alpha=0.5 leaves 49.5% of patients structurally hopeless while the
            # reference solver still serves 97% of the rest. The knob controls
            # reachability, not scarcity, and at n=50 no value of alpha lands in
            # the discriminative band at all.
            #
            # Writing the deadline as "direct transport time plus a survival
            # margin" fixes this. sigma > 0 makes every patient individually
            # savable, so a single-patient route is always feasible and the
            # constraint binds ONLY when patients share a vehicle -- which is
            # exactly the competition for vehicle time we want to study.
            # Measured at n=50: beta 0.10 -> 40% served, 0.45 -> 96%, with zero
            # hopeless patients and zero fully-served instances throughout.
            self.sigma_lo = self.beta * self.T_ref
            self.sigma_hi = self.beta * (1.0 + self.width_rel) * self.T_ref
            self.rho_lo, self.rho_hi = self.sigma_lo, self.sigma_hi   # reported as sigma
        elif self.mode == "calibrated":
            self.rho_lo = self.alpha * self.T_ref
            self.rho_hi = (self.alpha + self.width) * self.T_ref
        elif self.mode == "ahmadi_paper":
            self.rho_lo, self.rho_hi = 240.0 / AHMADI_TIME_FACTOR, 360.0 / AHMADI_TIME_FACTOR
        elif self.mode == "ahmadi_repo":
            self.rho_lo, self.rho_hi = 360.0 / AHMADI_TIME_FACTOR, 460.0 / AHMADI_TIME_FACTOR
        else:
            raise ValueError(f"unknown mode {self.mode!r}")

        # Upper bound of both the clock and the slack channel under single-trip
        # feasibility: a route never lasts longer than the loosest deadline it
        # carries. A FIXED constant of the distribution -- never a batch statistic.
        if self.mode == "slack":
            # rho depends on position, so take a high quantile over a large
            # sample once and freeze it (same treatment as T_ref).
            g = np.random.default_rng(12345)
            f = g.random(4000 * (self.n + 1) * 3).reshape(4000, self.n + 1, 3)
            c = f[:, :, :2]
            dd = np.linalg.norm(c - c[:, :1, :], axis=2)
            rr = 2 * dd + self.sigma_lo + f[:, :, 2] * (self.sigma_hi - self.sigma_lo)
            self.T_horizon = float(np.quantile(rr[:, 1:].max(axis=1), 0.99))
        else:
            self.T_horizon = self.rho_hi

    # ------------------------------------------------------------------
    def describe(self):
        if self.mode == "slack":
            return (f"ARPConfig  mode=slack  n={self.n} m={self.m} cap={self.cap} "
                    f"kappa={self.kappa}\n"
                    f"           T_ref={self.T_ref:.4f}  beta={self.beta}  "
                    f"rho_j = 2*d(j,hosp) + sigma_j,  "
                    f"sigma~U[{self.sigma_lo:.3f},{self.sigma_hi:.3f}]\n"
                    f"           T_horizon={self.T_horizon:.4f}  lambda={self.lam}"
                    f"   (no structurally hopeless patients by construction)")
        t = self.rho_lo / self.T_ref, self.rho_hi / self.T_ref
        s = (f"ARPConfig  mode={self.mode}  n={self.n} m={self.m} cap={self.cap} "
             f"kappa={self.kappa}\n"
             f"           T_ref={self.T_ref:.4f}  rho~U[{self.rho_lo:.3f},{self.rho_hi:.3f}]"
             f"  = [{t[0]:.2f}x, {t[1]:.2f}x] T_ref\n"
             f"           T_horizon={self.T_horizon:.4f}  lambda={self.lam}")
        if t[0] >= 1.2:
            s += ("\n  !! WARNING: rho >= 1.2x T_ref -- the exact optimum serves ~100% of\n"
                  "     patients on essentially every instance. Deadlines are inactive and\n"
                  "     all methods will tie. Use mode='calibrated' for discriminative runs.")
        return s


# ---------------------------------------------------------------------------
def generate_batch(cfg: ARPConfig, batch_size: int, rng: np.random.Generator):
    """-> coords (B, n+1, 2) float32, rho (B, n+1) float32 with rho[:,0]=+inf.

    Instance k is drawn from ONE contiguous block of the stream, so the first K
    instances are identical whatever batch_size is asked for. Drawing coords for
    the whole batch and then rho for the whole batch (the obvious way) does NOT
    have this property: changing batch_size shifts the generator state between
    the two calls and every rho changes. That silently makes a 15-instance
    calibration set and a 128-instance evaluation set disjoint."""
    per = (cfg.n + 1) * 3                      # 2 coords + 1 deadline draw per node
    flat = rng.random(batch_size * per).reshape(batch_size, cfg.n + 1, 3)
    coords = flat[:, :, :2].astype(np.float32)
    if cfg.mode == "slack":
        d0 = np.linalg.norm(flat[:, :, :2] - flat[:, :1, :2], axis=2)
        sigma = cfg.sigma_lo + flat[:, :, 2] * (cfg.sigma_hi - cfg.sigma_lo)
        rho = (2.0 * d0 + sigma).astype(np.float32)
    else:
        rho = (cfg.rho_lo + flat[:, :, 2] * (cfg.rho_hi - cfg.rho_lo)).astype(np.float32)
    rho[:, 0] = np.inf
    return torch.from_numpy(coords), torch.from_numpy(rho)


def hopeless_fraction(coords, rho):
    """Fraction of patients that NO solution can serve: 2*d(j,depot) > rho_j."""
    d0 = torch.cdist(coords, coords)[:, :, 0]
    return float(((2 * d0[:, 1:]) > rho[:, 1:]).float().mean())


def make_test_set(cfg: ARPConfig, n_inst: int, seed: int, path: str = None):
    """Frozen evaluation set. Generate ONCE, reuse for every method, never
    regenerate -- OR-Tools, Gurobi, ALNS and the policy must all see the same
    instances or the comparison is meaningless."""
    rng = np.random.default_rng(seed)
    coords, rho = generate_batch(cfg, n_inst, rng)
    blob = {"coords": coords, "rho": rho, "cfg": cfg.__dict__, "seed": seed}
    if path:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(blob, path)
    return blob


def load_test_set(path):
    blob = torch.load(path, weights_only=False)
    return blob["coords"], blob["rho"], blob["cfg"]


if __name__ == "__main__":
    for mode in ["calibrated", "ahmadi_paper", "ahmadi_repo"]:
        cfg = ARPConfig(n=10, mode=mode)
        print(cfg.describe())
        c, r = generate_batch(cfg, 512, np.random.default_rng(0))
        print(f"           hopeless patients: {100*hopeless_fraction(c, r):.2f}%\n")

    print("scaling of the calibrated mode:")
    for n in [10, 20, 50, 100]:
        cfg = ARPConfig(n=n, mode="calibrated")
        print(f"  n={n:4d} m={cfg.m:3d}  T_ref={cfg.T_ref:.4f}  T_horizon={cfg.T_horizon:.4f}")
