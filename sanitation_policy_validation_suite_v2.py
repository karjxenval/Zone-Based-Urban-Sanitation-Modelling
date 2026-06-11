"""
Synthetic validation and policy-use diagnostic suite for a zone-based
urban sanitation risk model.

What this script does
---------------------
1. Builds a synthetic city with heterogeneous sanitation zones.
2. Simulates the environmental-risk and infection-prevalence ODE model.
3. Creates sparse noisy observations, mimicking real municipal data gaps.
4. Calibrates zone-specific parameters from the noisy observations.
5. Computes validation metrics: RMSE, MAE, R^2, posterior interval coverage.
6. Generates posterior predictive uncertainty bands from an approximate
   parameter posterior.
7. Runs policy scenarios: baseline, improved capacity, anti-burning,
   enhanced clearance, and combined intervention.
8. Produces policy-facing ranking tables and publication-ready figures.

Important interpretation
------------------------
This is a synthetic stress-test and validation workflow demonstration.
It should not be described as real empirical validation unless the synthetic
inputs are replaced by real observations or proxy data.

Dependencies
------------
numpy, pandas, scipy, matplotlib

Run
---
python sanitation_policy_validation_suite_v2.py --out outputs_sanitation_policy_validation

Outputs are written to the chosen output folder, organized into figures/, tables/, and narratives/.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

RNG = np.random.default_rng(20260609)
OUT_DIR = Path("outputs_sanitation_policy_validation")
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
NARRATIVE_DIR = OUT_DIR / "narratives"

T_END = 180.0                 # days
N_GRID = 181                  # daily grid, inclusive of day 0
T_GRID = np.linspace(0.0, T_END, N_GRID)
OBS_EVERY = 10                # sparse observations every 10 days
T_OBS = T_GRID[::OBS_EVERY]
N_ZONES = 8
EPS = 0.05                    # regularization for low capacity
N_POSTERIOR = 80             # posterior samples per zone

# Observation noise: realistic enough to show uncertainty and imperfect records
SIGMA_R = 0.035
SIGMA_I = 0.018


@dataclass(frozen=True)
class ZoneInputs:
    """Time-dependent inputs and fixed zone attributes."""

    zone: str
    population0: float
    population_growth: float
    k_waste: float
    capacity0: float
    capacity_trend: float
    burning0: float
    burning_decay: float
    eta: float
    zeta_true: float
    beta_true: float
    lambda_true: float
    mu_true: float
    d_true: float
    R0_true: float
    I0_true: float


@dataclass(frozen=True)
class PolicyScenario:
    """Scenario multipliers and intervention schedule."""

    name: str
    capacity_gain: float = 0.0       # proportional increase after start day
    burning_reduction: float = 0.0   # proportional reduction after start day
    clearance_u: float = 0.0         # bounded intervention effort after start day
    start_day: float = 60.0


# -----------------------------------------------------------------------------
# Synthetic city construction
# -----------------------------------------------------------------------------

def build_synthetic_city(n_zones: int = N_ZONES) -> list[ZoneInputs]:
    """Create heterogeneous zones resembling urban service inequalities.

    The values are dimensionless or normalized. The point is not to reproduce
    one specific city, but to stress-test whether the model can recover and rank
    zones under plausible municipal-data limitations.
    """

    zones: list[ZoneInputs] = []
    archetypes = [
        # population0, pop_growth, waste, cap0, cap_trend, burning0, decay, eta
        (120_000, 0.035, 1.20, 0.28, 0.05, 0.58, 0.003, 0.70),
        (85_000, 0.025, 1.05, 0.42, 0.04, 0.38, 0.004, 0.62),
        (65_000, 0.015, 0.90, 0.62, 0.03, 0.18, 0.006, 0.55),
        (150_000, 0.040, 1.30, 0.22, 0.03, 0.65, 0.002, 0.74),
        (55_000, 0.020, 0.82, 0.75, 0.02, 0.08, 0.008, 0.50),
        (105_000, 0.030, 1.15, 0.36, 0.05, 0.46, 0.003, 0.66),
        (72_000, 0.018, 0.95, 0.55, 0.02, 0.25, 0.005, 0.58),
        (98_000, 0.032, 1.10, 0.31, 0.04, 0.52, 0.003, 0.69),
    ]

    for i in range(n_zones):
        p0, pg, kw, c0, ct, nb0, nb_decay, eta = archetypes[i % len(archetypes)]

        # True parameters are designed so high-burning, low-capacity zones are
        # harder to control and easier to identify as high priority.
        beta = 0.55 + 0.18 * (1.0 - c0) + RNG.normal(0, 0.025)
        zeta = 0.40 + 0.55 * nb0 + RNG.normal(0, 0.035)
        lam = 0.020 + 0.012 * (1.0 - c0) + RNG.normal(0, 0.002)
        mu = 0.070 + RNG.normal(0, 0.004)
        d = 0.045 + 0.020 * c0 + RNG.normal(0, 0.003)

        R0 = 0.08 + 0.13 * (1.0 - c0) + 0.06 * nb0
        I0 = 0.015 + 0.035 * R0

        zones.append(
            ZoneInputs(
                zone=f"Zone_{i+1}",
                population0=float(p0),
                population_growth=float(pg),
                k_waste=float(kw),
                capacity0=float(c0),
                capacity_trend=float(ct),
                burning0=float(nb0),
                burning_decay=float(nb_decay),
                eta=float(eta),
                zeta_true=max(0.05, float(zeta)),
                beta_true=max(0.05, float(beta)),
                lambda_true=max(0.002, float(lam)),
                mu_true=max(0.01, float(mu)),
                d_true=max(0.01, float(d)),
                R0_true=float(R0),
                I0_true=float(I0),
            )
        )
    return zones


# -----------------------------------------------------------------------------
# Input profiles and ODE model
# -----------------------------------------------------------------------------

def smooth_step(t: float | np.ndarray, start: float, width: float = 10.0) -> float | np.ndarray:
    """Smooth policy activation from 0 to 1."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(t) - start) / width))


def input_profiles(
    t: float | np.ndarray,
    zone: ZoneInputs,
    scenario: PolicyScenario | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return W(t), C(t), NB(t), zeta(t), u(t)."""

    tt = np.asarray(t, dtype=float)
    seasonal = 1.0 + 0.07 * np.sin(2.0 * np.pi * tt / 90.0)
    population = zone.population0 * (1.0 + zone.population_growth * tt / 365.0)

    # Normalize waste pressure to manageable model scale.
    W = (zone.k_waste * population / 100_000.0) * seasonal
    C = zone.capacity0 + zone.capacity_trend * tt / T_END
    NB = zone.burning0 * np.exp(-zone.burning_decay * tt)
    zeta = zone.zeta_true * (1.0 + 0.04 * np.sin(2.0 * np.pi * tt / 60.0 + 0.5))
    u = np.zeros_like(tt, dtype=float)

    if scenario is not None:
        s = smooth_step(tt, scenario.start_day)
        C = C * (1.0 + scenario.capacity_gain * s)
        NB = NB * (1.0 - scenario.burning_reduction * s)
        u = scenario.clearance_u * s

    C = np.clip(C, 0.0, None)
    NB = np.clip(NB, 0.0, 1.0)
    zeta = np.clip(zeta, 0.0, None)
    return W, C, NB, zeta, u


def risk_loading(
    t: float,
    zone: ZoneInputs,
    beta: float,
    zeta_scalar: float,
    scenario: PolicyScenario | None = None,
) -> float:
    """Theta_i(t) for the model.

    zeta_scalar is a fitted scaling around the zone's time-varying pattern.
    """

    W, C, NB, zeta_profile, _ = input_profiles(t, zone, scenario)
    zeta = zeta_scalar * (zeta_profile / zone.zeta_true)
    theta = beta / (C + EPS) * (1.0 - zone.eta * NB) + zeta * zone.eta * NB
    return float(theta)


def ode_rhs(
    t: float,
    y: np.ndarray,
    zone: ZoneInputs,
    params: Dict[str, float],
    scenario: PolicyScenario | None = None,
) -> list[float]:
    """ODE right-hand side for a single zone."""

    R, I = y
    W, _, _, _, u = input_profiles(t, zone, scenario)
    beta = params["beta"]
    zeta = params["zeta"]
    lam = params["lambda"]
    mu = params["mu"]
    d = params["d"]
    rho = params.get("rho", 0.040)

    theta = risk_loading(t, zone, beta=beta, zeta_scalar=zeta, scenario=scenario)
    dR = theta * float(W) - (d + rho * float(u)) * R
    dI = lam * R * (1.0 - I) - mu * I
    return [dR, dI]


def simulate_zone(
    zone: ZoneInputs,
    params: Dict[str, float],
    times: Iterable[float],
    y0: Tuple[float, float] | None = None,
    scenario: PolicyScenario | None = None,
) -> pd.DataFrame:
    """Fast fixed-step simulation for one zone.

    The model is integrated on the daily grid and then returned at the requested
    times. This is much faster than solving a fresh adaptive ODE problem during
    every least-squares evaluation, and is sufficient for synthetic validation.
    """

    requested = np.asarray(list(times), dtype=float)
    max_t = float(np.max(requested))
    grid = np.arange(0.0, max_t + 1.0, 1.0)
    if y0 is None:
        R = float(zone.R0_true)
        I = float(zone.I0_true)
    else:
        R = float(y0[0])
        I = float(y0[1])

    beta = params["beta"]
    zeta = params["zeta"]
    lam = params["lambda"]
    mu = params["mu"]
    d = params["d"]
    rho = params.get("rho", 0.040)

    R_vals = [max(R, 0.0)]
    I_vals = [float(np.clip(I, 0.0, 1.0))]

    for t in grid[:-1]:
        W, _, _, _, u = input_profiles(t, zone, scenario)
        theta = risk_loading(t, zone, beta=beta, zeta_scalar=zeta, scenario=scenario)
        dR = theta * float(W) - (d + rho * float(u)) * R
        dI = lam * R * (1.0 - I) - mu * I
        R = max(0.0, R + dR)
        I = float(np.clip(I + dI, 0.0, 1.0))
        R_vals.append(R)
        I_vals.append(I)

    R_interp = np.interp(requested, grid, np.asarray(R_vals))
    I_interp = np.interp(requested, grid, np.asarray(I_vals))

    rows = []
    for t, r, ii in zip(requested, R_interp, I_interp):
        W, C, NB, zeta_profile, u = input_profiles(t, zone, scenario)
        rows.append(
            {
                "zone": zone.zone,
                "t": t,
                "R": float(r),
                "I": float(ii),
                "W": float(W),
                "C": float(C),
                "NB": float(NB),
                "zeta_profile": float(zeta_profile),
                "u": float(u),
            }
        )
    return pd.DataFrame(rows)

def true_params(zone: ZoneInputs) -> Dict[str, float]:
    return {
        "beta": zone.beta_true,
        "zeta": zone.zeta_true,
        "lambda": zone.lambda_true,
        "mu": zone.mu_true,
        "d": zone.d_true,
        "rho": 0.040,
    }


# -----------------------------------------------------------------------------
# Synthetic observations and calibration
# -----------------------------------------------------------------------------

def generate_observations(zones: list[ZoneInputs]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate full truth and sparse noisy observations."""

    truth_frames = []
    obs_frames = []
    for zone in zones:
        truth = simulate_zone(zone, true_params(zone), T_GRID)
        truth_frames.append(truth.assign(source="truth"))

        obs = truth[truth["t"].isin(T_OBS)].copy()
        obs["R_obs"] = np.clip(obs["R"] + RNG.normal(0.0, SIGMA_R, size=len(obs)), 0.0, None)
        obs["I_obs"] = np.clip(obs["I"] + RNG.normal(0.0, SIGMA_I, size=len(obs)), 0.0, 1.0)
        obs_frames.append(obs[["zone", "t", "R_obs", "I_obs"]])

    truth_df = pd.concat(truth_frames, ignore_index=True)
    obs_df = pd.concat(obs_frames, ignore_index=True)
    return truth_df, obs_df


def pack_params(params: Dict[str, float]) -> np.ndarray:
    """Log-transform positive parameters for stable optimization."""
    return np.log([params["beta"], params["zeta"], params["lambda"], params["mu"], params["d"]])


def unpack_params(x: np.ndarray) -> Dict[str, float]:
    beta, zeta, lam, mu, d = np.exp(x)
    return {"beta": beta, "zeta": zeta, "lambda": lam, "mu": mu, "d": d, "rho": 0.040}


def fit_zone(zone: ZoneInputs, obs_df: pd.DataFrame) -> dict:
    """Fit beta, zeta, lambda, mu, d for one zone."""

    data = obs_df[obs_df["zone"] == zone.zone].sort_values("t")
    times = data["t"].to_numpy()
    R_obs = data["R_obs"].to_numpy()
    I_obs = data["I_obs"].to_numpy()

    # Initial guess deliberately not equal to truth.
    init = {
        "beta": 0.65,
        "zeta": 0.70,
        "lambda": 0.025,
        "mu": 0.065,
        "d": 0.055,
        "rho": 0.040,
    }
    x0 = pack_params(init)
    lower = np.log([0.05, 0.05, 0.002, 0.015, 0.010])
    upper = np.log([2.50, 3.00, 0.120, 0.250, 0.250])

    # Use the first observed point as a realistic field-data initialization.
    y0 = (float(max(R_obs[0], 1e-4)), float(np.clip(I_obs[0], 1e-4, 0.99)))

    def residuals(x: np.ndarray) -> np.ndarray:
        p = unpack_params(x)
        pred = simulate_zone(zone, p, times, y0=y0)
        res_R = (pred["R"].to_numpy() - R_obs) / SIGMA_R
        res_I = (pred["I"].to_numpy() - I_obs) / SIGMA_I
        # mild regularization against biologically implausible extremes
        reg = 0.03 * (x - x0)
        return np.concatenate([res_R, res_I, reg])

    result = least_squares(
        residuals,
        x0=x0,
        bounds=(lower, upper),
        max_nfev=180,
        xtol=1e-9,
        ftol=1e-9,
        gtol=1e-9,
    )
    xhat = result.x
    phat = unpack_params(xhat)
    pred = simulate_zone(zone, phat, T_GRID, y0=y0)
    pred_obs = simulate_zone(zone, phat, times, y0=y0)

    # Approximate covariance in transformed parameter space.
    residual_vec = residuals(xhat)
    n_res = len(residual_vec)
    p_dim = len(xhat)
    dof = max(1, n_res - p_dim)
    sigma2 = float(np.sum(residual_vec**2) / dof)
    JTJ = result.jac.T @ result.jac
    cov = sigma2 * np.linalg.pinv(JTJ + 1e-6 * np.eye(p_dim))

    return {
        "zone": zone.zone,
        "xhat": xhat,
        "params": phat,
        "cov": cov,
        "pred": pred,
        "pred_obs": pred_obs,
        "y0": y0,
        "success": result.success,
        "cost": float(result.cost),
    }


def compute_fit_metrics(zone: ZoneInputs, obs_df: pd.DataFrame, fit: dict) -> dict:
    data = obs_df[obs_df["zone"] == zone.zone].sort_values("t")
    pred_obs = fit["pred_obs"]
    R_obs = data["R_obs"].to_numpy()
    I_obs = data["I_obs"].to_numpy()
    R_hat = pred_obs["R"].to_numpy()
    I_hat = pred_obs["I"].to_numpy()

    def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y - yhat) ** 2)))

    def mae(y: np.ndarray, yhat: np.ndarray) -> float:
        return float(np.mean(np.abs(y - yhat)))

    def r2(y: np.ndarray, yhat: np.ndarray) -> float:
        denom = np.sum((y - np.mean(y)) ** 2)
        if denom <= 1e-12:
            return np.nan
        return float(1.0 - np.sum((y - yhat) ** 2) / denom)

    return {
        "zone": zone.zone,
        "rmse_R": rmse(R_obs, R_hat),
        "mae_R": mae(R_obs, R_hat),
        "r2_R": r2(R_obs, R_hat),
        "rmse_I": rmse(I_obs, I_hat),
        "mae_I": mae(I_obs, I_hat),
        "r2_I": r2(I_obs, I_hat),
        "calibration_cost": fit["cost"],
    }


# -----------------------------------------------------------------------------
# Approximate posterior predictive checks
# -----------------------------------------------------------------------------

def posterior_predictive(zone: ZoneInputs, fit: dict, times: np.ndarray) -> dict:
    """Approximate posterior predictive trajectories from fitted covariance."""

    xhat = fit["xhat"]
    cov = fit["cov"]
    y0 = fit["y0"]

    draws_R = []
    draws_I = []
    accepted = 0
    max_attempts = N_POSTERIOR * 6
    attempts = 0

    while accepted < N_POSTERIOR and attempts < max_attempts:
        attempts += 1
        try:
            x = RNG.multivariate_normal(xhat, cov)
            # keep sampled parameters inside broad plausible bounds
            p = unpack_params(x)
            if not (0.02 < p["beta"] < 3.0 and 0.02 < p["zeta"] < 4.0 and 0.001 < p["lambda"] < 0.2):
                continue
            sim = simulate_zone(zone, p, times, y0=y0)
            draws_R.append(sim["R"].to_numpy())
            draws_I.append(sim["I"].to_numpy())
            accepted += 1
        except Exception:
            continue

    if accepted == 0:
        raise RuntimeError(f"No posterior samples accepted for {zone.zone}")

    R = np.vstack(draws_R)
    I = np.vstack(draws_I)
    return {
        "R_mean": R.mean(axis=0),
        "R_q025": np.quantile(R, 0.025, axis=0),
        "R_q975": np.quantile(R, 0.975, axis=0),
        "I_mean": I.mean(axis=0),
        "I_q025": np.quantile(I, 0.025, axis=0),
        "I_q975": np.quantile(I, 0.975, axis=0),
        "n_accepted": accepted,
    }


def posterior_coverage(zone: ZoneInputs, obs_df: pd.DataFrame, pp: dict) -> dict:
    data = obs_df[obs_df["zone"] == zone.zone].sort_values("t")
    obs_times = data["t"].to_numpy()
    idx = np.searchsorted(T_GRID, obs_times)
    R_obs = data["R_obs"].to_numpy()
    I_obs = data["I_obs"].to_numpy()
    R_cov = np.mean((R_obs >= pp["R_q025"][idx]) & (R_obs <= pp["R_q975"][idx]))
    I_cov = np.mean((I_obs >= pp["I_q025"][idx]) & (I_obs <= pp["I_q975"][idx]))
    return {"zone": zone.zone, "coverage95_R": float(R_cov), "coverage95_I": float(I_cov)}


# -----------------------------------------------------------------------------
# Policy scenarios and prioritization
# -----------------------------------------------------------------------------

def policy_scenarios() -> list[PolicyScenario]:
    return [
        PolicyScenario("Baseline", capacity_gain=0.0, burning_reduction=0.0, clearance_u=0.0),
        PolicyScenario("Capacity improvement", capacity_gain=0.35, burning_reduction=0.0, clearance_u=0.0),
        PolicyScenario("Anti-burning intervention", capacity_gain=0.0, burning_reduction=0.55, clearance_u=0.0),
        PolicyScenario("Enhanced clearance", capacity_gain=0.0, burning_reduction=0.0, clearance_u=0.70),
        PolicyScenario("Combined package", capacity_gain=0.35, burning_reduction=0.55, clearance_u=0.70),
    ]


def summarize_policy(zones: list[ZoneInputs], fits: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scenarios = policy_scenarios()
    frames = []
    summary_rows = []

    for zone in zones:
        fit = fits[zone.zone]
        p = fit["params"]
        y0 = fit["y0"]
        baseline_cum_I = None
        baseline_cum_R = None
        for scen in scenarios:
            sim = simulate_zone(zone, p, T_GRID, y0=y0, scenario=scen)
            sim["scenario"] = scen.name
            frames.append(sim)
            cumulative_I = float(np.trapezoid(sim["I"].to_numpy(), sim["t"].to_numpy()))
            cumulative_R = float(np.trapezoid(sim["R"].to_numpy(), sim["t"].to_numpy()))
            peak_R = float(sim["R"].max())
            peak_I = float(sim["I"].max())
            final_R = float(sim["R"].iloc[-1])
            final_I = float(sim["I"].iloc[-1])

            # risk threshold used only for scenario comparison and zone screening
            days_high_R = float(np.sum(sim["R"].to_numpy() > 0.55) * (T_END / (N_GRID - 1)))

            if scen.name == "Baseline":
                baseline_cum_I = cumulative_I
                baseline_cum_R = cumulative_R
                avoided_I_pct = 0.0
                avoided_R_pct = 0.0
            else:
                avoided_I_pct = 100.0 * (baseline_cum_I - cumulative_I) / max(baseline_cum_I, 1e-9)
                avoided_R_pct = 100.0 * (baseline_cum_R - cumulative_R) / max(baseline_cum_R, 1e-9)

            summary_rows.append(
                {
                    "zone": zone.zone,
                    "scenario": scen.name,
                    "cumulative_R": cumulative_R,
                    "cumulative_I": cumulative_I,
                    "peak_R": peak_R,
                    "peak_I": peak_I,
                    "final_R": final_R,
                    "final_I": final_I,
                    "days_R_above_0_55": days_high_R,
                    "avoided_cumulative_R_pct": avoided_R_pct,
                    "avoided_cumulative_I_pct": avoided_I_pct,
                }
            )

    scenario_df = pd.concat(frames, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    # Priority score: baseline burden + burning prevalence + avoidable burden under combined package.
    base = summary_df[summary_df["scenario"] == "Baseline"].set_index("zone")
    combined = summary_df[summary_df["scenario"] == "Combined package"].set_index("zone")
    priority_rows = []
    for zone in zones:
        z = zone.zone
        baseline_burden = float(base.loc[z, "cumulative_I"])
        avoidable = float(base.loc[z, "cumulative_I"] - combined.loc[z, "cumulative_I"])
        high_risk_days = float(base.loc[z, "days_R_above_0_55"])
        burn_pressure = zone.burning0 * zone.eta
        priority_score = baseline_burden + 0.75 * avoidable + 0.10 * high_risk_days + 10.0 * burn_pressure
        priority_rows.append(
            {
                "zone": z,
                "priority_score": priority_score,
                "baseline_cumulative_I": baseline_burden,
                "avoidable_cumulative_I_combined": avoidable,
                "baseline_days_R_above_0_55": high_risk_days,
                "burning_pressure": burn_pressure,
                "recommended_policy_focus": recommend_policy_focus(zone, base.loc[z], combined.loc[z]),
            }
        )
    priority_df = pd.DataFrame(priority_rows).sort_values("priority_score", ascending=False)
    priority_df["rank"] = np.arange(1, len(priority_df) + 1)
    return scenario_df, summary_df, priority_df


def recommend_policy_focus(zone: ZoneInputs, base_row: pd.Series, combined_row: pd.Series) -> str:
    if zone.capacity0 < 0.35 and zone.burning0 > 0.45:
        return "Combined collection expansion and anti-burning enforcement"
    if zone.capacity0 < 0.40:
        return "Increase collection, containment, and clearance capacity"
    if zone.burning0 > 0.40:
        return "Reduce open burning through service access and enforcement"
    if base_row["days_R_above_0_55"] > 60:
        return "Target recurrent environmental-risk hotspots"
    return "Maintain monitoring and routine service improvement"


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def save_validation_plots(
    zones: list[ZoneInputs],
    truth_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    fits: dict[str, dict],
    posteriors: dict[str, dict],
    scenario_df: pd.DataFrame,
    priority_df: pd.DataFrame,
) -> None:
    """Create a compact set of publication and practitioner figures."""

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Use the highest-priority zone for detailed diagnostic figures.
    chosen_zone = str(priority_df.iloc[0]["zone"])
    obs = obs_df[obs_df["zone"] == chosen_zone]
    fit = fits[chosen_zone]["pred"]
    pp = posteriors[chosen_zone]

    # Figure 1: model-data fit for the priority zone.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    axes[0].plot(fit["t"], fit["R"], label="Fitted model")
    axes[0].scatter(obs["t"], obs["R_obs"], label="Observed/proxy data")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Environmental risk $R_i(t)$")
    axes[0].set_title("Environmental risk fit")
    axes[0].legend()
    axes[1].plot(fit["t"], fit["I"], label="Fitted model")
    axes[1].scatter(obs["t"], obs["I_obs"], label="Observed/proxy data")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Infection prevalence $I_i(t)$")
    axes[1].set_title("Infection prevalence fit")
    axes[1].legend()
    fig.suptitle(f"Observed/proxy data versus fitted model: {chosen_zone}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_1_model_fit_observed_vs_predicted.png", dpi=300)
    plt.close(fig)

    # Figure 2: posterior predictive uncertainty for the risk trajectory.
    plt.figure(figsize=(7.6, 4.8))
    plt.plot(T_GRID, pp["R_mean"], label="Posterior mean")
    plt.fill_between(T_GRID, pp["R_q025"], pp["R_q975"], alpha=0.25, label="95% predictive interval")
    plt.scatter(obs["t"], obs["R_obs"], label="Observed/proxy data")
    plt.xlabel("Time")
    plt.ylabel("Environmental risk $R_i(t)$")
    plt.title(f"Uncertainty-aware validation: {chosen_zone}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure_2_posterior_predictive_uncertainty.png", dpi=300)
    plt.close()

    # Figure 3: city-level scenario response.
    city = scenario_df.groupby(["scenario", "t"], as_index=False)[["R", "I"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for scenario_name, group in city.groupby("scenario"):
        axes[0].plot(group["t"], group["R"], label=scenario_name)
        axes[1].plot(group["t"], group["I"], label=scenario_name)
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Mean city environmental risk")
    axes[0].set_title("Risk response")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Mean city infection prevalence")
    axes[1].set_title("Health response")
    axes[1].legend(loc="best")
    fig.suptitle("Policy scenarios under the calibrated synthetic city")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_3_policy_scenario_city_response.png", dpi=300)
    plt.close(fig)

    # Figure 4: priority ranking.
    plt.figure(figsize=(7.6, 4.8))
    sorted_priority = priority_df.sort_values("priority_score")
    plt.barh(sorted_priority["zone"], sorted_priority["priority_score"])
    plt.xlabel("Priority score")
    plt.ylabel("Zone")
    plt.title("Zonal priority ranking from burden and avoidable risk")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure_4_zone_priority_ranking.png", dpi=300)
    plt.close()


def write_narratives(
    validation_summary: pd.DataFrame,
    scenario_summary_df: pd.DataFrame,
    priority_df: pd.DataFrame,
) -> None:
    """Write short practitioner and academic summaries of the synthetic validation."""

    NARRATIVE_DIR.mkdir(parents=True, exist_ok=True)

    means = validation_summary[["rmse_R", "rmse_I", "coverage95_R", "coverage95_I"]].mean()
    top = priority_df.head(3).copy()
    city_scen = scenario_summary_df.groupby("scenario", as_index=False)[
        ["cumulative_R", "cumulative_I", "avoided_cumulative_R_pct", "avoided_cumulative_I_pct"]
    ].mean()
    best = city_scen.sort_values("avoided_cumulative_I_pct", ascending=False).iloc[0]

    industry = f"""# Industry and government interpretation

This synthetic validation is designed as a municipal decision-support stress test. It asks whether the sanitation-risk model can do four practical things under sparse and noisy data: reproduce observed/proxy trends, express uncertainty, compare feasible intervention packages, and rank zones for action.

The model fitted the synthetic sparse observations with mean RMSE {means['rmse_R']:.4f} for environmental risk and {means['rmse_I']:.4f} for infection prevalence. The posterior predictive intervals give a practical uncertainty band rather than a single false-precision trajectory.

The highest-priority zones in this run were {', '.join(top['zone'].tolist())}. These zones combine high baseline burden, high avoidable burden, recurrent environmental-risk days, or open-burning pressure. The recommended actions are therefore not generic. They point to collection expansion, anti-burning enforcement, clearance improvement, or combined intervention depending on the zone profile.

The strongest city-level scenario was `{best['scenario']}`, with an average avoided cumulative infection burden of {best['avoided_cumulative_I_pct']:.2f}% relative to baseline in the synthetic experiment. For local governments, this table can be read as a budget-prioritization tool: invest first where the model predicts the largest avoidable burden under feasible action.

This is not a substitute for real surveillance data. It is a controlled validation workflow showing how the model should be used when real sanitation, waste, burning, and health data become available.
"""

    academic = f"""# Academic validation note

The validation suite has three purposes. First, it checks whether the proposed dynamical system can recover latent environmental-risk and infection trajectories from sparse noisy observations. Second, it evaluates uncertainty-aware prediction using approximate posterior sampling around calibrated parameters. Third, it performs policy stress tests by comparing baseline, capacity improvement, anti-burning intervention, enhanced clearance, and combined intervention scenarios.

The reported synthetic validation metrics were mean RMSE_R = {means['rmse_R']:.4f}, mean RMSE_I = {means['rmse_I']:.4f}, mean 95% coverage for R = {means['coverage95_R']:.4f}, and mean 95% coverage for I = {means['coverage95_I']:.4f}. These values should be interpreted as diagnostics of the validation workflow under controlled synthetic truth, not as empirical evidence from a particular Ugandan city.

The priority score combines baseline infection burden, avoidable cumulative infection under the combined intervention, high-risk environmental days, and open-burning pressure. This makes the ranking reproducible and interpretable while keeping the policy objective explicit.

For the manuscript, the recommended phrasing is: `Because complete longitudinal sanitation-risk data are rarely available at municipal scale, we complement the empirical calibration framework with a synthetic policy stress test. The experiment evaluates whether the model can recover latent risk trajectories, quantify uncertainty, distinguish intervention scenarios, and rank zones for prioritization under controlled data-sparse conditions.`
"""

    manuscript = f"""# Manuscript-ready result narrative

The synthetic validation experiment evaluates the model under a controlled data-sparse setting with heterogeneous urban zones. Sparse noisy observations were generated from known latent trajectories and then used for calibration. The fitted model reproduced the observed risk and infection patterns with mean RMSE values of {means['rmse_R']:.4f} for environmental risk and {means['rmse_I']:.4f} for infection prevalence. Posterior predictive bands were used to assess uncertainty rather than relying only on point forecasts.

Policy stress tests compared baseline conditions with capacity expansion, anti-burning intervention, enhanced environmental clearance, and a combined intervention package. The combined package produced the largest average reduction in cumulative infection burden in this synthetic experiment. The zone-priority table identifies locations where intervention is expected to yield the greatest avoidable burden reduction, thereby linking the mathematical model to municipal planning, budget allocation, and environmental-health surveillance.
"""

    (NARRATIVE_DIR / "industry_policy_brief.md").write_text(industry, encoding="utf-8")
    (NARRATIVE_DIR / "academic_validation_note.md").write_text(academic, encoding="utf-8")
    (NARRATIVE_DIR / "manuscript_results_text.md").write_text(manuscript, encoding="utf-8")


# -----------------------------------------------------------------------------
# Main execution
# -----------------------------------------------------------------------------

def main(out_dir: str | Path = "outputs_sanitation_policy_validation") -> None:
    global OUT_DIR, FIG_DIR, TABLE_DIR, NARRATIVE_DIR
    OUT_DIR = Path(out_dir)
    FIG_DIR = OUT_DIR / "figures"
    TABLE_DIR = OUT_DIR / "tables"
    NARRATIVE_DIR = OUT_DIR / "narratives"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    NARRATIVE_DIR.mkdir(parents=True, exist_ok=True)

    zones = build_synthetic_city()
    truth_df, obs_df = generate_observations(zones)

    fits: dict[str, dict] = {}
    metrics = []
    param_rows = []
    posterior_rows = []
    posteriors: dict[str, dict] = {}

    for zone in zones:
        fit = fit_zone(zone, obs_df)
        fits[zone.zone] = fit
        metrics.append(compute_fit_metrics(zone, obs_df, fit))

        pp = posterior_predictive(zone, fit, T_GRID)
        posteriors[zone.zone] = pp
        posterior_rows.append(posterior_coverage(zone, obs_df, pp) | {"n_posterior_samples": pp["n_accepted"]})

        est = fit["params"]
        tru = true_params(zone)
        for name in ["beta", "zeta", "lambda", "mu", "d"]:
            param_rows.append(
                {
                    "zone": zone.zone,
                    "parameter": name,
                    "true_value_synthetic": tru[name],
                    "estimated_value": est[name],
                    "relative_error_pct": 100.0 * abs(est[name] - tru[name]) / max(abs(tru[name]), 1e-12),
                }
            )

    metrics_df = pd.DataFrame(metrics)
    posterior_df = pd.DataFrame(posterior_rows)
    params_df = pd.DataFrame(param_rows)
    scenario_df, scenario_summary_df, priority_df = summarize_policy(zones, fits)
    validation_summary = metrics_df.merge(posterior_df, on="zone")

    # Tables kept deliberately compact: these are the ones that matter for the paper.
    validation_summary.to_csv(TABLE_DIR / "table_1_validation_metrics_by_zone.csv", index=False)
    scenario_summary_df.to_csv(TABLE_DIR / "table_2_policy_scenario_summary.csv", index=False)
    priority_df.to_csv(TABLE_DIR / "table_3_zone_priority_ranking.csv", index=False)
    params_df.to_csv(TABLE_DIR / "table_4_parameter_recovery_synthetic.csv", index=False)

    # Lightweight reproducibility files, kept in tables rather than a separate data folder.
    obs_df.to_csv(TABLE_DIR / "supplement_sparse_observations_synthetic.csv", index=False)
    truth_df.to_csv(TABLE_DIR / "supplement_truth_trajectories_synthetic.csv", index=False)

    save_validation_plots(zones, truth_df, obs_df, fits, posteriors, scenario_df, priority_df)
    write_narratives(validation_summary, scenario_summary_df, priority_df)

    print("\nSynthetic sanitation-risk validation completed.")
    print(f"Outputs written to: {OUT_DIR.resolve()}")
    print("\nOutput folders:")
    print(f"  figures:    {FIG_DIR.resolve()}")
    print(f"  tables:     {TABLE_DIR.resolve()}")
    print(f"  narratives: {NARRATIVE_DIR.resolve()}")
    print("\nMean validation metrics:")
    print(validation_summary[["rmse_R", "rmse_I", "coverage95_R", "coverage95_I"]].mean().round(4))
    print("\nTop policy-priority zones:")
    print(priority_df[["rank", "zone", "priority_score", "recommended_policy_focus"]].head(5).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthetic validation and policy stress-testing for a sanitation-risk dynamical model."
    )
    parser.add_argument(
        "--out",
        default="outputs_sanitation_policy_validation",
        help="Output folder. The script creates figures/, tables/, and narratives/ inside it.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.out)
