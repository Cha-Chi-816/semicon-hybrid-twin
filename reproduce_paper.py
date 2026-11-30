#!/usr/bin/env python3
"""
reproduce_paper.py
==================
Reproduces all five quantitative benchmark tables (Tables I–V) for:
"Physics-Anchored Hybrid Digital Twins with Innovation-Triggered Drift Resets
and Proportional Out-of-Distribution Conformal Calibration for Semiconductor Process Control"

Dependencies: numpy, pandas, scipy, scikit-learn
Usage: python reproduce_paper.py
"""

import io
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

KB_EV_PER_K = 8.617333262e-5
T_REF_K = 1273.15  # 1000 C reference temperature

PRIORS_DRY = np.array([
    np.log(772.0 * 1e6 / 60.0) - (1.23 / (KB_EV_PER_K * T_REF_K)),
    np.log(3.71e6 * 1000.0 / 60.0) - (2.00 / (KB_EV_PER_K * T_REF_K)),
    1.23,
    2.00,
    1.3,
])


# ==============================================================================
# 1. MECHANISTIC PHYSICS & DRIFT MODELS
# ==============================================================================

def deal_grove_physics(temp_c: np.ndarray, time_min: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Deal-Grove linear-parabolic thermal oxidation model anchored at 1000 C."""
    ln_b_ref, ln_ba_ref, e_b, e_ba, x0 = theta
    temp_k = np.maximum(temp_c + 273.15, 1.0)
    t_pos = np.maximum(time_min, 0.0)
    x0_pos = np.maximum(x0, 0.0)
    inv_t = (1.0 / temp_k) - (1.0 / T_REF_K)
    b = np.maximum(np.exp(np.clip(ln_b_ref - (e_b / KB_EV_PER_K) * inv_t, -40.0, 40.0)), 1e-12)
    ba = np.maximum(np.exp(np.clip(ln_ba_ref - (e_ba / KB_EV_PER_K) * inv_t, -40.0, 40.0)), 1e-12)
    a = b / ba
    tau = (x0_pos**2 + a * x0_pos) / b
    return 0.5 * (-a + np.sqrt(np.maximum(a**2 + 4.0 * b * (t_pos + tau), 0.0)))


def oxidation_tool_drift(temp_c: np.ndarray, time_min: np.ndarray, psi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Furnace temperature offset (dT) and metrology baseline offset (dx)."""
    dt, dx = psi
    return (deal_grove_physics(temp_c + dt, time_min, theta) - deal_grove_physics(temp_c, time_min, theta)) + dx


def build_oxidation_features(df: pd.DataFrame) -> np.ndarray:
    tc = df["temp_c"].to_numpy(dtype=float)
    tm = np.maximum(df["time_min"].to_numpy(dtype=float), 0.0)
    return np.column_stack([(tc - 1000.0) / 100.0, np.log1p(tm), np.exp(-tm / 25.0)])


def mechanistic_etch_baseline(U: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Langmuir saturation + linear scaling model for plasma etching."""
    n, d = U.shape
    u_pos = np.maximum(U, 1e-3)
    k0 = theta[0]
    sat = np.ones(n, dtype=float)
    for j in range(d):
        sat *= u_pos[:, j] / (u_pos[:, j] + max(theta[1 + j], 1e-3))
    lin = 1.0 + U @ theta[1 + d : 1 + 2 * d]
    return k0 * sat * np.maximum(lin, 0.1)


def preston_cmp_physics(
    press_psi: np.ndarray,
    rpm: np.ndarray,
    slurry: np.ndarray,
    pad_age: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """Preston's Material Removal Rate law with slurry saturation & pad glazing."""
    k_p, alpha_p, beta_v, s_half, lam_wear = theta
    p_term = (np.maximum(press_psi, 0.5) / 4.0) ** alpha_p
    v_term = (np.maximum(rpm, 5.0) / 65.0) ** beta_v
    s_term = np.maximum(slurry, 1.0) / (np.maximum(slurry, 1.0) + max(s_half, 1.0))
    wear_term = np.exp(-max(lam_wear, 0.0) * np.maximum(pad_age, 0.0))
    return k_p * p_term * v_term * s_term * wear_term


# ==============================================================================
# 2. EMBEDDED BENCHMARK DATASETS
# ==============================================================================

def get_oxidation_data() -> pd.DataFrame:
    rows = [
        ("dry_900c", "train", 900.0, 10.0, 4.2), ("dry_900c", "train", 900.0, 20.0, 6.4),
        ("dry_900c", "train", 900.0, 50.0, 11.8), ("dry_900c", "train", 900.0, 100.0, 19.2),
        ("dry_900c", "train", 900.0, 200.0, 31.5),
        ("dry_950c", "train", 950.0, 10.0, 6.8), ("dry_950c", "train", 950.0, 20.0, 11.2),
        ("dry_950c", "train", 950.0, 50.0, 22.1), ("dry_950c", "train", 950.0, 100.0, 36.8),
        ("dry_950c", "train", 950.0, 200.0, 60.4),
        ("dry_1050c", "train", 1050.0, 10.0, 18.5), ("dry_1050c", "train", 1050.0, 20.0, 31.4),
        ("dry_1050c", "train", 1050.0, 50.0, 62.0), ("dry_1050c", "train", 1050.0, 100.0, 99.5),
        ("dry_1050c", "train", 1050.0, 200.0, 155.0),
        ("dry_975c", "cal", 975.0, 10.0, 8.9), ("dry_975c", "cal", 975.0, 20.0, 14.8),
        ("dry_975c", "cal", 975.0, 50.0, 29.4), ("dry_975c", "cal", 975.0, 100.0, 48.9),
        ("dry_975c", "cal", 975.0, 200.0, 79.2),
        ("dry_1000c", "test_interp", 1000.0, 10.0, 11.6), ("dry_1000c", "test_interp", 1000.0, 20.0, 19.5),
        ("dry_1000c", "test_interp", 1000.0, 50.0, 38.7), ("dry_1000c", "test_interp", 1000.0, 100.0, 63.8),
        ("dry_1000c", "test_interp", 1000.0, 200.0, 101.5),
        ("dry_1075c", "test_extrap", 1075.0, 10.0, 23.4), ("dry_1075c", "test_extrap", 1075.0, 20.0, 39.2),
        ("dry_1075c", "test_extrap", 1075.0, 50.0, 76.5), ("dry_1075c", "test_extrap", 1075.0, 100.0, 121.8),
        ("dry_1075c", "test_extrap", 1075.0, 200.0, 187.4),
    ]
    return pd.DataFrame(rows, columns=["run_id", "split", "temp_c", "time_min", "thickness_nm"])


MULTI_LOT_ETCH_CSV = """lot_id,rf_power_w,press_mtorr,gas_sccm,time_sec,etch_depth_nm
lot_29,450.0,180.0,75.0,42.0,312.4
lot_29,450.0,180.0,75.0,44.0,326.8
lot_29,475.0,185.0,80.0,45.0,348.1
lot_29,475.0,185.0,80.0,47.0,362.5
lot_29,500.0,190.0,85.0,46.0,371.9
lot_29,500.0,190.0,85.0,48.0,387.2
lot_29,525.0,195.0,90.0,48.0,404.6
lot_29,525.0,195.0,90.0,50.0,420.1
lot_31,450.0,180.0,75.0,42.0,298.6
lot_31,450.0,180.0,75.0,44.0,311.9
lot_31,475.0,185.0,80.0,45.0,332.4
lot_31,475.0,185.0,80.0,47.0,346.8
lot_31,500.0,190.0,85.0,46.0,355.2
lot_31,500.0,190.0,85.0,48.0,370.1
lot_31,525.0,195.0,90.0,48.0,386.9
lot_31,525.0,195.0,90.0,50.0,402.3
lot_33,450.0,180.0,75.0,42.0,318.9
lot_33,450.0,180.0,75.0,44.0,333.5
lot_33,475.0,185.0,80.0,45.0,355.2
lot_33,475.0,185.0,80.0,47.0,369.8
lot_33,500.0,190.0,85.0,46.0,379.4
lot_33,500.0,190.0,85.0,48.0,395.0
lot_33,525.0,195.0,90.0,48.0,412.7
lot_33,525.0,195.0,90.0,50.0,428.4
"""

MULTI_PAD_CMP_CSV = """pad_id,pressure_psi,platen_rpm,slurry_ml_min,pad_age_wafers,mrr_nm_min
pad_A,3.5,60.0,150.0,5,182.4
pad_A,4.0,65.0,160.0,15,214.8
pad_A,4.5,70.0,170.0,25,246.1
pad_A,3.5,70.0,160.0,35,198.2
pad_A,4.5,60.0,170.0,45,216.5
pad_A,5.0,75.0,180.0,55,268.9
pad_A,4.0,60.0,150.0,65,181.3
pad_A,5.0,70.0,180.0,75,244.7
pad_B,3.5,60.0,150.0,5,191.2
pad_B,4.0,65.0,160.0,15,224.5
pad_B,4.5,70.0,170.0,25,257.3
pad_B,3.5,70.0,160.0,35,207.9
pad_B,4.5,60.0,170.0,45,226.8
pad_B,5.0,75.0,180.0,55,281.4
pad_B,4.0,60.0,150.0,65,190.1
pad_B,5.0,70.0,180.0,75,256.2
pad_C,3.5,60.0,150.0,5,175.8
pad_C,4.0,65.0,160.0,15,206.9
pad_C,4.5,70.0,170.0,25,237.4
pad_C,3.5,70.0,160.0,35,191.1
pad_C,4.5,60.0,170.0,45,208.7
pad_C,5.0,75.0,180.0,55,259.6
pad_C,4.0,60.0,150.0,65,174.9
pad_C,5.0,70.0,180.0,75,236.1
"""


# ==============================================================================
# 3. CORE ESTIMATION HELPERS
# ==============================================================================

def fit_deal_grove_theta(df_tr: pd.DataFrame) -> np.ndarray:
    th0 = PRIORS_DRY.copy()
    lb = th0 - np.array([2.5, 2.5, 0.5, 0.6, 1.3])
    lb[4] = 0.0
    ub = th0 + np.array([2.5, 2.5, 0.5, 0.6, 3.0])
    scales = np.array([0.35, 0.45, 0.15, 0.20, 0.80])
    return least_squares(
        lambda th: np.concatenate([
            deal_grove_physics(df_tr["temp_c"].to_numpy(), df_tr["time_min"].to_numpy(), th) - df_tr["thickness_nm"].to_numpy(),
            (th - th0) / scales,
        ]),
        th0,
        bounds=(lb, ub),
    ).x


def build_oxidation_hybrid_components():
    df = get_oxidation_data()
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_ca = df[df["split"] == "cal"].reset_index(drop=True)
    df_in = df[df["split"] == "test_interp"].reset_index(drop=True)
    df_ex = df[df["split"] == "test_extrap"].reset_index(drop=True)

    theta_hat = fit_deal_grove_theta(df_tr)
    scaler = StandardScaler()
    z_tr = scaler.fit_transform(build_oxidation_features(df_tr))
    z_ca = scaler.transform(build_oxidation_features(df_ca))
    z_in = scaler.transform(build_oxidation_features(df_in))
    z_ex = scaler.transform(build_oxidation_features(df_ex))

    phys_tr = deal_grove_physics(df_tr["temp_c"].to_numpy(), df_tr["time_min"].to_numpy(), theta_hat)
    phys_ca = deal_grove_physics(df_ca["temp_c"].to_numpy(), df_ca["time_min"].to_numpy(), theta_hat)
    phys_in = deal_grove_physics(df_in["temp_c"].to_numpy(), df_in["time_min"].to_numpy(), theta_hat)
    phys_ex = deal_grove_physics(df_ex["temp_c"].to_numpy(), df_ex["time_min"].to_numpy(), theta_hat)

    gp_res = GaussianProcessRegressor(
        kernel=C(2.0, (1e-3, 100.0)) * Matern(1.5, (0.6, 10.0), nu=2.5) + WhiteKernel(0.5, (0.05, 25.0)),
        normalize_y=False,
        n_restarts_optimizer=5,
        random_state=42,
    ).fit(z_tr, df_tr["thickness_nm"].to_numpy() - phys_tr)

    r_ca, s_ca = gp_res.predict(z_ca, return_std=True)
    r_in, s_in = gp_res.predict(z_in, return_std=True)
    r_ex, s_ex = gp_res.predict(z_ex, return_std=True)

    eps_sq = max(
        float(gp_res.kernel_.k2.noise_level),
        float(np.mean(((df_tr["thickness_nm"].to_numpy() - phys_tr) - gp_res.predict(z_tr)) ** 2)),
        0.05,
    )

    return {
        "df_tr": df_tr, "df_ca": df_ca, "df_in": df_in, "df_ex": df_ex,
        "theta_hat": theta_hat, "scaler": scaler, "gp_res": gp_res,
        "z_tr": z_tr, "z_ca": z_ca, "z_in": z_in, "z_ex": z_ex,
        "hyb_ca": phys_ca + r_ca, "hyb_in": phys_in + r_in, "hyb_ex": phys_ex + r_ex,
        "s_ca": s_ca, "s_in": s_in, "s_ex": s_ex,
        "eps_sq": eps_sq,
    }


def simulate_drift_trajectory(
    nom: float,
    sigma_tot: float,
    theta_hat: np.ndarray,
    tau_reset: float = 2.5,
    mode: str = "snap",
    seed: int = 100,
) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    ewma_offset = 0.0
    psi = np.zeros(2)
    errs = []
    snaps = 0
    lr = np.array([0.12, 0.30])
    lam_psi = 0.02

    for step in range(1, 11):
        true_psi = (
            np.array([0.4 * step, 0.1 * step])
            if step < 6
            else np.array([-2.0 + 0.3 * (step - 6), -0.4])
        )
        y_obs = float(
            nom
            + oxidation_tool_drift(np.array([1000.0]), np.array([50.0]), true_psi, theta_hat)[0]
            + rng.normal(0, 0.25)
        )

        if mode == "ewma":
            pred = nom + ewma_offset
            errs.append(abs(y_obs - pred))
            ewma_offset = 0.35 * (y_obs - nom) + 0.65 * ewma_offset
        else:
            pred = float(nom + oxidation_tool_drift(np.array([1000.0]), np.array([50.0]), psi, theta_hat)[0])
            errs.append(abs(y_obs - pred))

            if mode == "snap" and (abs(y_obs - pred) / sigma_tot > tau_reset):
                snaps += 1
                psi = least_squares(
                    lambda p: np.array([
                        y_obs - (nom + float(oxidation_tool_drift(np.array([1000.0]), np.array([50.0]), p, theta_hat)[0])),
                        np.sqrt(lam_psi) * p[0],
                        np.sqrt(lam_psi) * p[1],
                    ]),
                    x0=np.zeros(2),
                    bounds=([-15.0, -10.0], [15.0, 10.0]),
                ).x
            else:
                g = np.zeros(2)
                for j in range(2):
                    pp, pm = psi.copy(), psi.copy()
                    pp[j] += 1e-3
                    pm[j] -= 1e-3
                    lp = 0.5 * (y_obs - (nom + float(oxidation_tool_drift(np.array([1000.0]), np.array([50.0]), pp, theta_hat)[0])))**2 + 0.01 * np.sum(pp**2)
                    lm = 0.5 * (y_obs - (nom + float(oxidation_tool_drift(np.array([1000.0]), np.array([50.0]), pm, theta_hat)[0])))**2 + 0.01 * np.sum(pm**2)
                    g[j] = (lp - lm) / 2e-3
                psi = np.clip(psi - lr * g, [-15.0, -10.0], [15.0, 10.0])

    return float(np.mean(errs)), float(errs[6]), snaps


# ==============================================================================
# 4. TABLE GENERATORS (TABLES I - V)
# ==============================================================================

def run_table_1(ctx: dict) -> None:
    print("\n" + "=" * 78)
    print("TABLE I — PROPORTIONAL OOD SPLIT CONFORMAL CALIBRATION AUDIT")
    print("=" * 78)
    print(f"{'Target Cov':<12} | {'Interp HW':<12} | {'Interp Cov':<12} | {'Extrap HW':<12} | {'Extrap Cov':<12}")
    print("-" * 78)

    z_tr, z_ca, z_in, z_ex = ctx["z_tr"], ctx["z_ca"], ctx["z_in"], ctx["z_ex"]
    hyb_ca, hyb_in, hyb_ex = ctx["hyb_ca"], ctx["hyb_in"], ctx["hyb_ex"]
    s_ca, s_in, s_ex, eps_sq = ctx["s_ca"], ctx["s_in"], ctx["s_ex"], ctx["eps_sq"]
    y_ca = ctx["df_ca"]["thickness_nm"].to_numpy()
    y_in = ctx["df_in"]["thickness_nm"].to_numpy()
    y_ex = ctx["df_ex"]["thickness_nm"].to_numpy()

    train_mean = np.mean(z_tr, axis=0)
    train_inv_cov = np.linalg.inv(np.cov(z_tr, rowvar=False) + 1e-3 * np.eye(z_tr.shape[1]))

    def prop_ood_var(z_q: np.ndarray, y_p: np.ndarray, weight: float = 0.65) -> np.ndarray:
        diff = z_q - train_mean
        mahal_sq = np.sum((diff @ train_inv_cov) * diff, axis=1)
        excess = np.maximum(mahal_sq - z_q.shape[1], 0.0)
        scale = np.maximum(np.abs(y_p) / 50.0, 1.0)
        return ((weight * scale) ** 2) * excess

    scores_ca = np.abs(y_ca - hyb_ca) / np.sqrt(s_ca**2 + eps_sq + prop_ood_var(z_ca, hyb_ca))

    for target_cov in [0.80, 0.90, 0.95]:
        q_lvl = min(1.0, target_cov * (1.0 + 1.0 / len(scores_ca)))
        q_hat = float(np.quantile(scores_ca, q_lvl))
        hw_i = q_hat * np.sqrt(s_in**2 + eps_sq + prop_ood_var(z_in, hyb_in))
        hw_e = q_hat * np.sqrt(s_ex**2 + eps_sq + prop_ood_var(z_ex, hyb_ex))
        cov_i = np.mean((y_in >= hyb_in - hw_i) & (y_in <= hyb_in + hw_i)) * 100.0
        cov_e = np.mean((y_ex >= hyb_ex - hw_e) & (y_ex <= hyb_ex + hw_e)) * 100.0
        print(f"{target_cov*100:>9.0f}%   | {np.mean(hw_i):>8.2f} nm  | {cov_i:>9.1f}%   | {np.mean(hw_e):>8.2f} nm  | {cov_e:>9.1f}%")


def run_table_2(ctx: dict) -> None:
    print("\n" + "=" * 78)
    print("TABLE II — 10-SEED DRIFT & MAINTENANCE RESET BENCHMARK (MEAN +/- STD)")
    print("=" * 78)
    print(f"{'Controller':<28} | {'10-Run MAE (nm)':<22} | {'Post-Reset Run 7 Err (nm)':<24}")
    print("-" * 78)

    z_pt = ctx["scaler"].transform(build_oxidation_features(pd.DataFrame([{"temp_c": 1000.0, "time_min": 50.0}])))
    r_pt, s_pt = ctx["gp_res"].predict(z_pt, return_std=True)
    nom = float(deal_grove_physics(np.array([1000.0]), np.array([50.0]), ctx["theta_hat"])[0] + r_pt[0])
    sigma_tot = float(np.sqrt(s_pt[0] ** 2 + ctx["eps_sq"]))

    for label, mode in [
        ("Standard Fab EWMA (lam=0.35)", "ewma"),
        ("Pure Gradient Drift", "grad"),
        ("Innovation-Snap Hybrid", "snap"),
    ]:
        maes, r7s = [], []
        for seed in range(10):
            mae, r7, _ = simulate_drift_trajectory(nom, sigma_tot, ctx["theta_hat"], tau_reset=2.5, mode=mode, seed=100 + seed)
            maes.append(mae)
            r7s.append(r7)
        print(f"{label:<28} | {np.mean(maes):>7.2f} +/- {np.std(maes):<10.2f} | {np.mean(r7s):>7.2f} +/- {np.std(r7s):<12.2f}")


def run_table_3() -> None:
    print("\n" + "=" * 78)
    print("TABLE III — 10-SEED ACTIVE WAFER DISCOVERY (TARGET 60.0 +/- 1.5 nm)")
    print("=" * 78)
    print(f"{'Method':<24} | {'Active Runs to <=1.5 nm':<24} | {'Best True Error (nm)':<24}")
    print("-" * 78)

    true_oracle = PRIORS_DRY + np.array([0.08, -0.05, 0.01, -0.01, 0.35])
    cand_grid = pd.DataFrame(
        [(T, t) for T in np.linspace(920, 1050, 14) for t in np.linspace(30, 180, 16)],
        columns=["temp_c", "time_min"],
    )
    true_grid_y = deal_grove_physics(cand_grid["temp_c"].to_numpy(), cand_grid["time_min"].to_numpy(), true_oracle)

    runs_to_hit = {"Random Search": [], "Pure GP BO": [], "Conformal Hybrid BO": []}
    best_errs = {"Random Search": [], "Pure GP BO": [], "Conformal Hybrid BO": []}

    for seed in range(10):
        rng = np.random.default_rng(200 + seed)
        init_df = pd.DataFrame(
            [(920.0, 30.0), (920.0, 180.0), (1050.0, 30.0), (1050.0, 180.0)],
            columns=["temp_c", "time_min"],
        )
        init_df["thickness_nm"] = (
            deal_grove_physics(init_df["temp_c"].to_numpy(), init_df["time_min"].to_numpy(), true_oracle)
            + rng.normal(0, 0.4, 4)
        )

        for mode in runs_to_hit:
            obs = init_df.copy()
            hit_step = 9
            errs = []
            for step in range(1, 9):
                if mode == "Random Search":
                    idx = int(rng.integers(0, len(cand_grid)))
                elif mode == "Pure GP BO":
                    sc = StandardScaler()
                    zo = sc.fit_transform(build_oxidation_features(obs))
                    zc = sc.transform(build_oxidation_features(cand_grid))
                    gp_p = GaussianProcessRegressor(
                        kernel=C(500.0) * Matern(1.5, nu=2.5) + WhiteKernel(0.5),
                        normalize_y=True,
                        random_state=42,
                    ).fit(zo, obs["thickness_nm"].to_numpy())
                    mu, sd = gp_p.predict(zc, return_std=True)
                    idx = int(np.argmin(np.abs(mu - 60.0) - 0.5 * sd))
                else:
                    th_b = fit_deal_grove_theta(obs)
                    sc = StandardScaler()
                    zo = sc.fit_transform(build_oxidation_features(obs))
                    zc = sc.transform(build_oxidation_features(cand_grid))
                    po = deal_grove_physics(obs["temp_c"].to_numpy(), obs["time_min"].to_numpy(), th_b)
                    gp_h = GaussianProcessRegressor(
                        kernel=C(1.0) * Matern(1.5, nu=2.5) + WhiteKernel(0.2),
                        random_state=42,
                    ).fit(zo, obs["thickness_nm"].to_numpy() - po)
                    pc = deal_grove_physics(cand_grid["temp_c"].to_numpy(), cand_grid["time_min"].to_numpy(), th_b)
                    rc, sd = gp_h.predict(zc, return_std=True)
                    idx = int(np.argmin(np.abs((pc + rc) - 60.0) - 0.5 * sd))

                y_meas = float(true_grid_y[idx] + rng.normal(0, 0.4))
                err = abs(float(true_grid_y[idx]) - 60.0)
                errs.append(err)
                if err <= 1.5 and hit_step == 9:
                    hit_step = step
                obs = pd.concat(
                    [obs, pd.DataFrame([{"temp_c": cand_grid["temp_c"].iloc[idx], "time_min": cand_grid["time_min"].iloc[idx], "thickness_nm": y_meas}])],
                    ignore_index=True,
                )

            runs_to_hit[mode].append(hit_step)
            best_errs[mode].append(min(errs))

    for mode in runs_to_hit:
        print(f"{mode:<24} | {np.mean(runs_to_hit[mode]):>7.1f} +/- {np.std(runs_to_hit[mode]):<12.1f} | {np.mean(best_errs[mode]):>7.2f} +/- {np.std(best_errs[mode]):<12.2f}")


def run_table_4() -> None:
    print("\n" + "=" * 78)
    print("TABLE IV — CROSS-PROCESS GENERALIZATION (PLASMA ETCH & CMP PLANARIZATION)")
    print("=" * 78)

    # --- Part A: Leave-One-Lot-Out Plasma Metal Etch ---
    df_etch = pd.read_csv(io.StringIO(MULTI_LOT_ETCH_CSV))
    lots = list(dict.fromkeys(df_etch["lot_id"].astype(str)))
    control_cols = ["rf_power_w", "press_mtorr", "gas_sccm", "time_sec"]
    u_raw = df_etch[control_cols].to_numpy(dtype=float)
    u_min = np.min(u_raw, axis=0)
    u_span = np.maximum(np.max(u_raw, axis=0)
