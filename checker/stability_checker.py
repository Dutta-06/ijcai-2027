"""DINO stability checker.

Given a DINO-style self-distillation configuration, report before training:
  1. whether the centring-teacher loop is stable (Theorem B; parameter-free core verdict),
  2. whether training escapes the uniform state, and how fast (Theorem A; temperature ratio),
  3. under beta / tau_t schedules, the epoch from which an unstable run becomes stable,
  4. how to fix an unstable configuration (largest safe m, batch-scaling rule, or Sinkhorn-Knopp).

Core verdict (parameter-free, from the analysis):
    centring loop stable  iff  x > x*,   x = (1 - m) / (1 - beta),   x* = tau_s / tau_t - 1.
Empirical guidance (calibrated post hoc on pre-registered runs; flagged as such in the output):
  - near the boundary (x* < x < 1.2 x*) convergence is slow and outcomes are seed-dependent;
  - fast teachers (1 - beta > 0.03) make the real boundary stricter (observed up to ~1.35 x*), and a collapse
    there can be permanent;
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
import math
from dataclasses import dataclass, field, replace

NEAR_BAND = 1.2          # empirical: x in (x*, 1.2 x*) is slow / seed-dependent
FAST_KAPPA = 0.03        # empirical: validated scope of the core verdict is 1 - beta <= 0.03
FAST_FACTOR = 1.35       # empirical: required x / x* when 1 - beta > 0.03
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
    need = xs0 * (FAST_FACTOR if kappa0 > FAST_KAPPA else 1.0)
    if x0 > need * NEAR_BAND:
        r.verdict = "STABLE"
    elif x0 > need:
        r.verdict = "STABLE (near boundary: slow convergence, seed-dependent) [empirical band]"
    elif x0 > xs0:
        r.verdict = "AT RISK (fast teacher: boundary stricter than x*) [empirical]"
    else:
        r.verdict = "UNSTABLE at onset (x < x*): partial or dominant collapse"
    if kappa0 > FAST_KAPPA:
        r.notes.append(f"fast teacher (1-beta = {kappa0:.3f} > {FAST_KAPPA}): outside the validated scope of the core "
                       "verdict; a collapse here can be permanent (observed at 1-beta >= 0.09) [empirical]")

    # schedules: first epoch at which x(t) > x*(t)
    scheduled = cfg.beta_schedule == "cosine" or (cfg.tau_t_end is not None and cfg.warmup_epochs > 0)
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
    worst_xs = max(xstar_of(tau_t_at(cfg, e), cfg.tau_s) for e in (0.0, cfg.warmup_epochs, cfg.epochs))
    worst_need = worst_xs * (FAST_FACTOR if kappa0 > FAST_KAPPA else 1.0) * NEAR_BAND
    r.max_safe_m = 1 - kappa0 * worst_need
    if not r.verdict.startswith("STABLE"):
        fixes = [f"lower the centring momentum to m <= {r.max_safe_m:.4f}"]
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
        lines.append(f"x = (1-m)/(1-beta) = {r.x0:.3f}   x* = tau_s/tau_t - 1 = {r.xstar0:.3f}   margin x/x* = {r.x0 / r.xstar0:.2f}")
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
    p.add_argument("--table", action="store_true", help="print the safe-m table and exit")
    a = p.parse_args()
    if a.table:
        print(safe_m_table()); return
    cfg = Config(m=a.m, beta=a.beta, tau_t=a.tau_t, tau_s=a.tau_s, normalizer=a.normalizer, tau_t_end=a.tau_t_end,
                 warmup_epochs=a.warmup_epochs, beta_schedule=a.beta_schedule, epochs=a.epochs,
                 batch_scale=a.batch_scale, scale_rule=a.scale_rule)
    print(format_report(check(cfg)))


if __name__ == "__main__":
    main()
