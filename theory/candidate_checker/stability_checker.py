"""DINO stability checker.

Given a DINO-style self-distillation configuration, report before training:
  1. whether the centring-teacher loop is stable (Theorem B; parameter-free core verdict),
  2. whether training escapes the uniform state, and how fast (Theorem A; temperature ratio),
  3. under beta / tau_t schedules, the epoch from which an unstable run becomes stable,
  4. how to fix an unstable configuration (largest safe m, batch-scaling rule, or Sinkhorn-Knopp).

Core verdict (parameter-free, from the analysis):
    centring loop stable  iff  x > x*,   x = (1 - m) / (1 - beta),   x* = tau_s / tau_t - 1.
Margin for fast teachers (derived, no fitted constant): the momentum beta_1 of the student's optimiser delays the
student, and the loop is stable for every student step size only when x > X(beta, beta_1) >= x*. X is the largest
x at which the characteristic polynomial of the discrete-time loop with a momentum student has a root on the unit
circle for some step size (momentum_bound below). X/x* is 1.005 at beta = .996 and 1.09, 1.26 and 2.00 at
beta = .996^8, .996^16 and .996^32 (beta_1 = .9, tau_t = .04).
Empirical guidance (calibrated post hoc on pre-registered runs; flagged as such in the output):
  - near the boundary (X < x < 1.2 X) convergence is slow and outcomes are seed-dependent;
  - temperature ratio tau_t / tau_s: <= 0.6 escapes quickly, 0.6-0.85 escapes slowly (critical slowing down),
    > 0.85 may never escape (depends on the excitation ratio rho, lowered by strong augmentation).

Usage:
    python3 stability_checker.py --m 0.9 --beta 0.996 --tau-t 0.04 --tau-s 0.1
    python3 stability_checker.py --m 0.9 --beta 0.996 --tau-t 0.04 --tau-t-end 0.07 --warmup-epochs 30 \
        --beta-schedule cosine --epochs 100 --batch-scale 32 --scale-rule ema
    python3 stability_checker.py --table
"""
from __future__ import annotations
import argparse
import cmath
import functools
import math
from dataclasses import dataclass, field, replace

NEAR_BAND = 1.2          # empirical: x in (X, 1.2 X) is slow / seed-dependent
FAST_KAPPA = 0.03        # only used for a note: 1 - beta above this is a fast teacher
RATIO_FAST, RATIO_RISK = 0.6, 0.85   # empirical temperature-ratio bands


@dataclass
class Config:
    m: float = 0.9                    # centring momentum (unused for Sinkhorn-Knopp)
    beta: float = 0.996               # teacher EMA momentum (start value if scheduled)
    tau_t: float = 0.04               # teacher temperature (start value if warmed up)
    tau_s: float = 0.1                # student temperature
    normalizer: str = "centering"     # "centering" or "sinkhorn"
    tau_t_end: float | None = None    # warm-up target (None = constant)
    warmup_epochs: float = 0.0
    beta_schedule: str = "constant"   # "constant" or "cosine" (beta -> 1, as in DINO)
    epochs: float = 100.0
    batch_scale: float = 1.0          # kappa = new batch / reference batch
    scale_rule: str = "ema"           # "ema": beta -> beta^kappa only; "ema+centring": also m -> m^kappa; "none"
    beta1: float = 0.9                # momentum of the student's optimiser (Adam / LAMB beta_1, or SGD momentum)


@dataclass
class Report:
    cfg: Config
    beta0: float
    m: float
    x0: float
    xstar0: float
    verdict: str
    notes: list = field(default_factory=list)
    crossover_epoch: float | None = None
    temp_band: str = ""
    max_safe_m: float | None = None
    need0: float | None = None


def scaled(cfg: Config) -> tuple[float, float]:
    """Teacher and centring momenta after batch scaling by kappa."""
    k = cfg.batch_scale
    beta = cfg.beta ** k if cfg.scale_rule in ("ema", "ema+centring") else cfg.beta
    m = cfg.m ** k if cfg.scale_rule == "ema+centring" else cfg.m
    return beta, m


def tau_t_at(cfg: Config, ep: float) -> float:
    if cfg.tau_t_end is None or cfg.warmup_epochs <= 0:
        return cfg.tau_t
    return cfg.tau_t + (cfg.tau_t_end - cfg.tau_t) * min(1.0, ep / cfg.warmup_epochs)


def beta_at(cfg: Config, beta0: float, ep: float) -> float:
    if cfg.beta_schedule == "cosine":
        return 1 - (1 - beta0) * 0.5 * (1 + math.cos(math.pi * min(ep, cfg.epochs) / cfg.epochs))
    return beta0


def x_of(m: float, beta: float) -> float:
    return float("inf") if beta >= 1 else (1 - m) / (1 - beta)


def xstar_of(tau_t: float, tau_s: float) -> float:
    return tau_s / tau_t - 1


@functools.lru_cache(maxsize=None)
def momentum_bound(beta: float, r: float, beta1: float = 0.9, n: int = 6000) -> float:
    """Required speed ratio X: the loop is stable for every student step size when x > X.

    The discrete-time common part with a student that follows a running mean of its gradients (momentum beta1) has
    the characteristic polynomial D(z) + k N(z), with k proportional to the student's step size,
        D = (z - beta)(z - m)(z - 1)(z - beta1),   N = z [(z - beta)(z - m) - (1 - beta) r z (z - 1)],   r = tau_s / tau_t.
    A root sits at z = exp(j w) for some k > 0 exactly when -D/N is real and positive there, and "real" is a quadratic
    in m. X is the largest x = (1 - m)/(1 - beta) over all frequencies w and all step sizes for which the student
    alone is stable (0 < k < 2 (1 + beta1)). Returns x* when the teacher does not move.
    """
    eb = 1 - beta
    if eb <= 0:
        return r - 1
    best = (r - 1) / beta if beta > 0 else float("inf")      # no-momentum discrete bound; the scan can only raise it
    klim = 2 * (1 + beta1)
    for i in range(1, n):
        w = math.pi * (i / n) ** 2                             # denser at low frequency, where the worst case sits
        cw = math.cos(w); c = 1 - cw; z = cmath.exp(1j * w)
        a = (1 - beta1) * (1 - 2 * beta * cw + beta * beta)
        b = 2 * c * eb * r * ((beta + beta1) - 2 * beta * beta1 * cw) - 2 * a * cw
        cc = a - 2 * c * eb * r * (1 - beta * beta1)
        disc = b * b - 4 * a * cc
        if disc < 0:
            continue
        for sgn in (1, -1):
            m = (-b + sgn * math.sqrt(disc)) / (2 * a)
            if not (0 <= m < 1) or (1 - m) / eb <= best:
                continue
            d = (z - beta) * (z - m) * (z - 1) * (z - beta1)
            nn = z * ((z - beta) * (z - m) - eb * r * z * (z - 1))
            if 0 < (-d / nn).real < klim:
                best = (1 - m) / eb
    return best


def instant_centre_limit(beta: float, beta1: float = 0.9) -> float:
    """Largest temperature ratio tau_s / tau_t at which a centre that follows the teacher within one step (m = 0) is
    stable for every student step size. Above it no guarantee for every step size exists near m = 0, and for still
    faster teachers no centring momentum is safe for every step size (Sinkhorn-Knopp has no such loop)."""
    if beta >= 1:
        return float("inf")
    return (1 + beta * beta1) * (1 + beta) * (1 - beta1) / (2 * (1 + beta1) * (1 - beta) * (1 - beta * beta1))


def required_x(cfg: Config, beta: float, tau_t: float) -> float:
    return momentum_bound(round(beta, 8), round(cfg.tau_s / tau_t, 8), cfg.beta1)


def within_limit(cfg: Config, beta: float, tau_t: float) -> bool:
    """True when the lemma applies: a centre that follows the teacher within one step is stable for every step size."""
    return cfg.tau_s / tau_t <= instant_centre_limit(beta, cfg.beta1)


def safe_for_every_step(cfg: Config, m: float, beta: float, tau_t: float) -> bool:
    return within_limit(cfg, beta, tau_t) and x_of(m, beta) > required_x(cfg, beta, tau_t)


def check(cfg: Config) -> Report:
    beta0, m = scaled(cfg)
    tau0 = tau_t_at(cfg, 0.0)
    x0, xs0 = x_of(m, beta0), xstar_of(tau0, cfg.tau_s)
    r = Report(cfg=cfg, beta0=beta0, m=m, x0=x0, xstar0=xs0, verdict="")

    # Theorem A: temperature ratio (applies to centring and Sinkhorn-Knopp alike)
    ratio = tau0 / cfg.tau_s
    if ratio <= RATIO_FAST:
        r.temp_band = f"tau_t/tau_s = {ratio:.2f}: escapes the uniform state quickly"
    elif ratio <= RATIO_RISK:
        r.temp_band = (f"tau_t/tau_s = {ratio:.2f}: escapes slowly (critical slowing down); "
                       "strong augmentation lowers the threshold [empirical]")
    else:
        r.temp_band = (f"tau_t/tau_s = {ratio:.2f}: may never escape the uniform state "
                       "(threshold is rho*tau_s, rho < 1) [empirical band]")
    if cfg.tau_t_end is not None and cfg.tau_t_end / cfg.tau_s > RATIO_RISK:
        r.notes.append(f"warm-up target tau_t/tau_s = {cfg.tau_t_end / cfg.tau_s:.2f} is in the risk band; "
                       "warm-up raises the ceiling only if the network has escaped before it ends")

    if cfg.normalizer == "sinkhorn":
        r.verdict = "STABLE (no centring loop)"
        r.notes.append("Sinkhorn-Knopp normalises per batch (instantaneous centring): the m-beta failure mode does not "
                       "apply. Only the temperature check matters.")
        return r

    kappa0 = 1 - beta0
    need = required_x(cfg, beta0, tau0)
    r.need0 = need
    inside = within_limit(cfg, beta0, tau0)
    if inside and x0 > need * NEAR_BAND:
        r.verdict = "STABLE"
    elif inside and x0 > need:
        r.verdict = "STABLE (near boundary: slow convergence, seed-dependent) [empirical band]"
    elif x0 > xs0 and not inside:
        r.verdict = ("AT RISK (teacher too fast: no centring momentum is guaranteed for every student step size with "
                     f"optimiser momentum {cfg.beta1:g})")
    elif x0 > xs0:
        r.verdict = (f"AT RISK (x* < x < X = {need / xs0:.2f} x*: unstable for a range of student step sizes with "
                     f"optimiser momentum {cfg.beta1:g})")
    else:
        r.verdict = "UNSTABLE at onset (x < x*): partial or dominant collapse"
    if not inside:
        r.notes.append(f"tau_s/tau_t = {cfg.tau_s / tau0:.2f} exceeds the limit {instant_centre_limit(beta0, cfg.beta1):.2f} below which a "
                       "centre that follows the teacher within one step is stable for every student step size; centring can "
                       "still work for small step sizes, and Sinkhorn-Knopp normalisation avoids the loop")
    if kappa0 > FAST_KAPPA and inside:
        r.notes.append(f"fast teacher (1-beta = {kappa0:.3f}): the optimiser's momentum raises the required ratio to "
                       f"X = {need / xs0:.2f} x*; a collapse here can be permanent (observed at 1-beta >= 0.09) [empirical]")

    # schedules: first epoch at which x(t) > x*(t)
    scheduled = cfg.beta_schedule == "cosine" or (cfg.tau_t_end is not None and cfg.warmup_epochs > 0)
    if not r.verdict.startswith("STABLE") and scheduled and x0 > xs0:
        ok = lambda ep: safe_for_every_step(cfg, m, beta_at(cfg, beta0, ep), tau_t_at(cfg, ep))
        lo = None
        for i in range(401):                                   # coarse scan, then bisection
            ep = cfg.epochs * i / 400
            if ok(ep):
                lo = (cfg.epochs * (i - 1) / 400, ep)
                break
        if lo is not None:
            a_, b_ = lo
            for _ in range(12):
                mid = 0.5 * (a_ + b_)
                if ok(mid):
                    b_ = mid
                else:
                    a_ = mid
            r.crossover_epoch = b_
            r.notes.append(f"schedules lift x above the required ratio from epoch ~{b_:.1f}")
    if x0 <= xs0 and scheduled:
        n = 20000
        for i in range(n + 1):
            ep = cfg.epochs * i / n
            if x_of(m, beta_at(cfg, beta0, ep)) > xstar_of(tau_t_at(cfg, ep), cfg.tau_s):
                r.crossover_epoch = ep
                break
        if r.crossover_epoch is not None:
            r.notes.append(f"schedules make the loop stable from epoch ~{r.crossover_epoch:.1f}; expect recovery to start "
                           "then (observed 0-8 epochs later), with a lasting accuracy cost from the collapsed epochs")
        else:
            r.notes.append("the loop never becomes stable within the run")

    # fix: largest m with x > NEAR_BAND * need over the whole run (worst case is the start)
    worst_need = max(required_x(cfg, beta0, tau_t_at(cfg, e)) for e in (0.0, cfg.warmup_epochs, cfg.epochs)) * NEAR_BAND
    r.max_safe_m = 1 - kappa0 * worst_need
    if not inside or r.max_safe_m <= 0:
        r.max_safe_m = None
    if not r.verdict.startswith("STABLE"):
        fixes = ([f"lower the centring momentum to m <= {r.max_safe_m:.4f}"] if r.max_safe_m is not None
                 else ["no centring momentum is safe for every student step size at this teacher speed"])
        if cfg.batch_scale != 1 and cfg.scale_rule == "ema":
            fixes.append(f"scale the centring momentum with the batch: m -> m^kappa = {cfg.m ** cfg.batch_scale:.4f}")
        fixes.append("or raise tau_t, or use Sinkhorn-Knopp normalisation")
        r.notes.append("fix: " + "; ".join(fixes))
    return r


def format_report(r: Report) -> str:
    c = r.cfg
    lines = [f"normalizer={c.normalizer}  m={r.m:.6g}  beta={r.beta0:.6g}  tau_t={tau_t_at(c, 0):.4g}  tau_s={c.tau_s:.4g}"
             + (f"  (batch x{c.batch_scale:g}, rule={c.scale_rule})" if c.batch_scale != 1 else "")]
    if c.normalizer != "sinkhorn":
        lines.append(f"x = (1-m)/(1-beta) = {r.x0:.3f}   x* = tau_s/tau_t - 1 = {r.xstar0:.3f}   x/x* = {r.x0 / r.xstar0:.2f}"
                     + (f"   required X/x* = {r.need0 / r.xstar0:.2f} (optimiser momentum {c.beta1:g})" if r.need0 else ""))
    lines.append(f"centring loop: {r.verdict}")
    lines.append(f"temperature:   {r.temp_band}")
    lines += [f"  - {n}" for n in r.notes]
    return "\n".join(lines)


def safe_m_table(betas=(0.99, 0.992, 0.996, 0.998, 0.999), taus=(0.04, 0.05, 0.06, 0.07), tau_s=0.1) -> str:
    """Largest safe centring momentum (with the empirical near-boundary margin) for constant schedules."""
    head = "beta \\ tau_t " + "".join(f"{t:>10.2f}" for t in taus)
    rows = [head]
    for b in betas:
        row = f"{b:<13}" + "".join(f"{check(Config(m=0.0, beta=b, tau_t=t, tau_s=tau_s)).max_safe_m:>10.4f}" for t in taus)
        rows.append(row)
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--m", type=float, default=0.9); p.add_argument("--beta", type=float, default=0.996)
    p.add_argument("--tau-t", type=float, default=0.04); p.add_argument("--tau-s", type=float, default=0.1)
    p.add_argument("--normalizer", choices=["centering", "sinkhorn"], default="centering")
    p.add_argument("--tau-t-end", type=float, default=None); p.add_argument("--warmup-epochs", type=float, default=0)
    p.add_argument("--beta-schedule", choices=["constant", "cosine"], default="constant")
    p.add_argument("--epochs", type=float, default=100); p.add_argument("--batch-scale", type=float, default=1.0)
    p.add_argument("--scale-rule", choices=["ema", "ema+centring", "none"], default="ema")
    p.add_argument("--beta1", type=float, default=0.9, help="momentum of the student's optimiser (default 0.9)")
    p.add_argument("--table", action="store_true", help="print the safe-m table and exit")
    a = p.parse_args()
    if a.table:
        print(safe_m_table()); return
    cfg = Config(m=a.m, beta=a.beta, tau_t=a.tau_t, tau_s=a.tau_s, normalizer=a.normalizer, tau_t_end=a.tau_t_end,
                 warmup_epochs=a.warmup_epochs, beta_schedule=a.beta_schedule, epochs=a.epochs,
                 batch_scale=a.batch_scale, scale_rule=a.scale_rule, beta1=a.beta1)
    print(format_report(check(cfg)))


if __name__ == "__main__":
    main()
