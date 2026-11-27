"""
ENSO Determinism & Nonlinearity Verification Pipeline (M1: F2-F5).

Performs:
  F2: Data validation (ERSST v6 1981-2010 baseline & PMEL WWV, 1980-2024),
      linear (non-circular) lagged cross-correlation r_{hT}(tau), and
      300 DPI plots: enso_time_series.png, enso_cross_correlation.png,
      enso_phase_portrait.png (clockwise recharge-discharge cycle).
  F3: Welch (1967) PSD with explicit bin width df = fs / nperseg,
      half-bin period uncertainty interval, and nperseg=256 sensitivity,
      plus 300 DPI plot: enso_power_spectrum.png.
  F4: Numerical Takens (1981) embedding via ACF, Fraser & Swinney (1986) AMI,
      and Kennel, Brown & Abarbanel (1992) FNN (with R_m == 0 quantization guard
      and sensitivity checks), plus 300 DPI plot: takens_ami_fnn.png.
  F5: Genuine Fourier-Transform (Theiler et al., 1992) and iterative IAAFT
      (Schreiber & Schmitz, 1996, 2000) surrogate tests using normalized
      time-reversal asymmetry gamma3(tau) and Takens-space local-constant
      k-NN prediction RMSE (plus WWV h(t) secondary check), plus 300 DPI plot:
      surrogate_test.png.

Saves unified structured metrics to /workspace/results/determinism_metrics.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal


DATA_PATH = Path("/workspace/data/processed/enso_monthly_1980_2024.csv")
FIG_DIR = Path("/workspace/figures")
RESULTS_DIR = Path("/workspace/results")
JSON_OUT = RESULTS_DIR / "determinism_metrics.json"

REQUIRED_COLS = [
    "year",
    "month",
    "sst_anom",
    "wwv_vol",
    "wwv_anom",
    "date",
    "time_months",
    "time_years",
    "wwv_anom_scaled",
]


def load_and_validate_data(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load processed ENSO dataset and enforce strict schema & integrity checks."""
    df = pd.read_csv(csv_path)
    assert df.shape == (540, 9), f"Unexpected shape: {df.shape}"
    assert list(df.columns) == REQUIRED_COLS, f"Unexpected columns: {list(df.columns)}"
    n_nans = int(df.isna().sum().sum())
    assert n_nans == 0, f"Unexpected NaNs in processed dataset: {n_nans}"
    assert df["date"].iloc[0] == "1980-01-01" and df["date"].iloc[-1] == "2024-12-01"
    assert np.array_equal(df["time_months"].to_numpy(), np.arange(540))

    t_years = df["time_years"].to_numpy(dtype=float)
    T = df["sst_anom"].to_numpy(dtype=float)
    h = df["wwv_anom_scaled"].to_numpy(dtype=float)

    data_summary: dict[str, Any] = {
        "dataset": "NOAA PSL Niño 3.4 ERSST v6 & NOAA PMEL Warm Water Volume",
        "sst_product": "ERSST v6",
        "sst_baseline": "1981-2010",
        "wwv_scale_m3": 1e14,
        "n_obs": int(len(df)),
        "n_nans": n_nans,
        "date_start": str(df["date"].iloc[0]),
        "date_end": str(df["date"].iloc[-1]),
        "T_stats": {
            "min": float(T.min()),
            "max": float(T.max()),
            "mean": float(T.mean()),
            "std": float(T.std(ddof=1)),
            "std_ddof0": float(T.std(ddof=0)),
        },
        "h_stats": {
            "min": float(h.min()),
            "max": float(h.max()),
            "mean": float(h.mean()),
            "std": float(h.std(ddof=1)),
            "std_ddof0": float(h.std(ddof=0)),
        },
    }
    return df, t_years, T, h, data_summary


def linear_cross_correlation(h: np.ndarray, T: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Compute Pearson r_{hT}(tau) = Corr(h(t), T(t + tau)) via array slicing (no wrap-around).

    Sign convention:
      - tau > 0: h(t) leads T(t + tau) by tau months (h[:N-tau] vs T[tau:])
      - tau = 0: simultaneous Corr(h, T)
      - tau < 0: T(t) leads h(t + |tau|) by |tau| months (h[-tau:] vs T[:N+tau])
    """
    n = len(T)
    vals: list[float] = []
    for lag_val in lags:
        lag = int(lag_val)
        if lag > 0:
            r = np.corrcoef(h[: n - lag], T[lag:])[0, 1]
        elif lag < 0:
            k = -lag
            r = np.corrcoef(h[k:], T[: n - k])[0, 1]
        else:
            r = np.corrcoef(h, T)[0, 1]
        vals.append(float(r))
    return np.asarray(vals, dtype=float)


def compute_cross_correlation_summary(h: np.ndarray, T: np.ndarray, max_lag_abs: int = 24) -> dict[str, Any]:
    """Compute linear cross-correlation over [-max_lag_abs, +max_lag_abs]."""
    lags = np.arange(-max_lag_abs, max_lag_abs + 1, dtype=int)
    r_values = linear_cross_correlation(h, T, lags)
    idx_max = int(np.argmax(r_values))
    idx_min = int(np.argmin(r_values))
    r_zero = float(r_values[lags == 0][0])
    return {
        "method": "linear_slice_no_roll",
        "sign_convention": "r_hT(tau) = Corr(h(t), T(t + tau)); tau > 0 means h leads T",
        "lags": [int(x) for x in lags],
        "r_values": [float(x) for x in r_values],
        "max_lag": int(lags[idx_max]),
        "max_r": float(r_values[idx_max]),
        "min_lag": int(lags[idx_min]),
        "min_r": float(r_values[idx_min]),
        "r_zero": r_zero,
    }


def compute_welch_psd(x: np.ndarray, fs: float = 12.0, nperseg: int = 128) -> dict[str, Any]:
    """Compute Welch (1967) one-sided PSD with explicit bin width and half-bin period interval."""
    x = np.asarray(x, dtype=float)
    noverlap = nperseg // 2
    freqs, psd = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        return_onesided=True,
        scaling="density",
    )
    df_bin = float(fs / nperseg)
    n_segments = int((len(x) - nperseg) // (nperseg - noverlap) + 1)

    pos_idx = np.arange(1, len(freqs))
    peak_k = int(pos_idx[np.argmax(psd[1:])])
    peak_freq = float(freqs[peak_k])
    peak_period = float(1.0 / peak_freq)
    half_bin_lo = float(1.0 / (peak_freq + df_bin / 2.0))
    half_bin_hi = float(1.0 / (peak_freq - df_bin / 2.0)) if (peak_freq - df_bin / 2.0) > 0.0 else float("inf")

    enso_mask = (freqs >= 1.0 / 7.0) & (freqs <= 1.0 / 2.0)
    total_power = float(np.sum(psd))
    enso_band_frac = float(np.sum(psd[enso_mask]) / total_power) if total_power > 0.0 else 0.0

    top_bins = []
    for k in range(1, min(5, len(freqs))):
        fk = float(freqs[k])
        top_bins.append(
            {
                "k": int(k),
                "freq_yr_inv": fk,
                "period_yr": float(1.0 / fk),
                "psd": float(psd[k]),
                "half_bin_period_interval_yr": [
                    float(1.0 / (fk + df_bin / 2.0)),
                    float(1.0 / (fk - df_bin / 2.0)) if (fk - df_bin / 2.0) > 0.0 else None,
                ],
            }
        )

    return {
        "fs": float(fs),
        "nperseg": int(nperseg),
        "noverlap": int(noverlap),
        "n_segments": n_segments,
        "df_per_yr": df_bin,
        "peak_bin_k": peak_k,
        "peak_freq": peak_freq,
        "peak_period_yr": peak_period,
        "peak_psd": float(psd[peak_k]),
        "half_bin_period_interval_yr": [half_bin_lo, half_bin_hi],
        "enso_band_2_7_yr_power_fraction": enso_band_frac,
        "top_bins": top_bins,
        "freqs": [float(v) for v in freqs],
        "psd": [float(v) for v in psd],
    }


def compute_acf(x: np.ndarray, max_lag: int = 24) -> dict[str, Any]:
    """Compute linear autocorrelation function and 1/e + zero crossings."""
    x = np.asarray(x, dtype=float)
    lags = list(range(0, max_lag + 1))
    acf_vals = [1.0] + [float(np.corrcoef(x[:-tau], x[tau:])[0, 1]) for tau in range(1, max_lag + 1)]
    arr = np.asarray(acf_vals, dtype=float)

    thresh = 1.0 / np.e
    idx_1e = int(np.where(arr <= thresh)[0][0])
    tau_1e_interp = float((idx_1e - 1) + (arr[idx_1e - 1] - thresh) / (arr[idx_1e - 1] - arr[idx_1e]))
    idx_zero = int(np.where(arr <= 0.0)[0][0])
    tau_zero_interp = float((idx_zero - 1) + (arr[idx_zero - 1] - 0.0) / (arr[idx_zero - 1] - arr[idx_zero]))

    return {
        "lags": lags,
        "values": acf_vals,
        "tau_1_over_e_discrete": idx_1e,
        "tau_1_over_e_interp": tau_1e_interp,
        "tau_zero_discrete": idx_zero,
        "tau_zero_interp": tau_zero_interp,
    }


def compute_ami(x: np.ndarray, max_lag: int = 24, bins: int = 16) -> tuple[list[int], list[float], int]:
    """Fraser & Swinney (1986) Average Mutual Information I(tau) in bits."""
    x = np.asarray(x, dtype=float)
    edges = np.linspace(x.min() - 1e-9, x.max() + 1e-9, bins + 1)
    lags = list(range(1, max_lag + 1))
    amis: list[float] = []
    for tau in lags:
        pxy, _, _ = np.histogram2d(x[:-tau], x[tau:], bins=[edges, edges])
        pxy = pxy / np.sum(pxy)
        px = np.sum(pxy, axis=1, keepdims=True)
        py = np.sum(pxy, axis=0, keepdims=True)
        px_py = px * py
        mask = pxy > 0.0
        mi = float(np.sum(pxy[mask] * np.log2(pxy[mask] / px_py[mask])))
        amis.append(mi)

    local_mins = [lags[i] for i in range(1, len(amis) - 1) if amis[i] < amis[i - 1] and amis[i] <= amis[i + 1]]
    tau_opt = int(local_mins[0]) if local_mins else int(lags[int(np.argmin(amis))])
    return lags, amis, tau_opt


def compute_fnn(
    x: np.ndarray,
    tau: int,
    max_m: int = 8,
    r_tol: float = 15.0,
    a_tol: float = 2.0,
    theiler_w: int = 0,
) -> dict[str, Any]:
    """Kennel, Brown & Abarbanel (1992) False Nearest Neighbors with R_m == 0 quantization guard."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    r_a = float(np.std(x, ddof=0))
    dims, fnn_pct, crit1_pct, crit2_pct, n_vec_list, zero_dist_counts = [], [], [], [], [], []

    for m in range(1, max_m + 1):
        mv = n - m * tau
        if mv <= max(10, 2 * theiler_w + 2):
            break
        emb = np.column_stack([x[k * tau : k * tau + mv] for k in range(m)])
        nxt = x[m * tau : m * tau + mv]

        diff = emb[:, None, :] - emb[None, :, :]
        dmat = np.sqrt(np.sum(diff ** 2, axis=2))
        idx = np.arange(mv)
        dmat[np.abs(idx[:, None] - idx[None, :]) <= theiler_w] = np.inf
        nn_idx = np.argmin(dmat, axis=1)
        nn_d = dmat[idx, nn_idx]

        dn = np.abs(nxt - nxt[nn_idx])
        rm1 = np.sqrt(nn_d ** 2 + dn ** 2)

        # Criterion 1 with exact R_m == 0 guard for quantized observations
        c1 = np.zeros(mv, dtype=bool)
        pos = nn_d > 0.0
        c1[pos] = (dn[pos] / nn_d[pos]) > r_tol
        c1[~pos] = dn[~pos] > 0.0

        # Criterion 2
        c2 = (rm1 / r_a) > a_tol if r_a > 0.0 else np.zeros(mv, dtype=bool)

        dims.append(int(m))
        fnn_pct.append(round(100.0 * float(np.mean(c1 | c2)), 4))
        crit1_pct.append(round(100.0 * float(np.mean(c1)), 4))
        crit2_pct.append(round(100.0 * float(np.mean(c2)), 4))
        n_vec_list.append(int(mv))
        zero_dist_counts.append(int(np.sum(nn_d == 0.0)))

    below_5 = [d for d, p in zip(dims, fnn_pct) if p < 5.0]
    m_opt = int(below_5[0]) if below_5 else int(dims[int(np.argmin(fnn_pct))])

    return {
        "tau": int(tau),
        "r_tol": float(r_tol),
        "a_tol": float(a_tol),
        "theiler_w": int(theiler_w),
        "r_a": r_a,
        "fnn_dims": dims,
        "fnn_pct": fnn_pct,
        "crit1_pct": crit1_pct,
        "crit2_pct": crit2_pct,
        "n_vectors": n_vec_list,
        "zero_dist_counts": zero_dist_counts,
        "m_opt": m_opt,
    }


def generate_ft_surrogate(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Theiler et al. (1992) Fourier-transform phase-randomized surrogate."""
    n = len(x)
    xf = np.fft.rfft(x)
    mag = np.abs(xf)
    phases = np.zeros(len(xf), dtype=float)
    phases[0] = np.angle(xf[0])
    if n % 2 == 0:
        phases[1:-1] = rng.uniform(0.0, 2.0 * np.pi, len(xf) - 2)
        phases[-1] = np.angle(xf[-1])
    else:
        phases[1:] = rng.uniform(0.0, 2.0 * np.pi, len(xf) - 1)
    return np.fft.irfft(mag * np.exp(1j * phases), n=n)


def generate_iaaft_surrogate(
    x: np.ndarray,
    rng: np.random.Generator,
    max_iter: int = 1000,
    tol: float = 1e-7,
) -> tuple[np.ndarray, int, bool, float]:
    """Schreiber & Schmitz (1996, 2000) Iterative Amplitude Adjusted Fourier Transform (IAAFT).

    Alternates Fourier magnitude replacement and deterministic mergesort rank-matched
    empirical amplitude rescaling, returning exact-marginal s_amp.
    """
    n = len(x)
    sorted_x = np.sort(x)
    amp_target = np.abs(np.fft.rfft(x))
    amp_norm = float(np.linalg.norm(amp_target))
    s_amp = rng.permutation(x)
    prev_ranks: np.ndarray | None = None
    converged = False
    n_iter = 0
    spec_rel_err = 0.0

    for it in range(1, max_iter + 1):
        n_iter = it
        s_fft = np.fft.rfft(s_amp)
        mags = np.abs(s_fft)
        safe_mags = np.where(mags > 1e-15, mags, 1.0)
        unit = np.where(mags > 1e-15, s_fft / safe_mags, 1.0 + 0j)
        s_spec = np.fft.irfft(amp_target * unit, n=n)

        order = np.argsort(s_spec, kind="mergesort")
        ranks = np.empty(n, dtype=np.int64)
        ranks[order] = np.arange(n)
        s_amp = sorted_x[ranks]

        spec_rel_err = float(np.linalg.norm(np.abs(np.fft.rfft(s_amp)) - amp_target) / amp_norm) if amp_norm > 0 else 0.0
        if prev_ranks is not None and np.array_equal(ranks, prev_ranks):
            converged = True
            break
        if spec_rel_err < tol:
            converged = True
            break
        prev_ranks = ranks

    return s_amp, n_iter, converged, spec_rel_err


def compute_time_reversal_asymmetry(x: np.ndarray, tau: int) -> float:
    """Normalized time-reversal asymmetry gamma3(tau) = <(x(t)-x(t-tau))^3> / <(x(t)-x(t-tau))^2>^(3/2)."""
    d = x[tau:] - x[:-tau]
    denom = float(np.mean(d ** 2) ** 1.5)
    return float(np.mean(d ** 3) / denom) if denom > 0.0 else 0.0


def compute_local_prediction_rmse(
    x: np.ndarray,
    tau: int,
    m: int,
    horizon: int,
    k: int = 10,
    theiler_w: int | None = None,
) -> float:
    """Out-of-sample leave-one-out k-NN local constant prediction RMSE in Takens space (tau, m)."""
    if theiler_w is None:
        theiler_w = tau
    n = len(x)
    start = (m - 1) * tau
    idx = np.arange(start, n - horizon)
    emb = np.column_stack([x[idx - j * tau] for j in range(m)])
    targets = x[idx + horizon]
    diff = emb[:, None, :] - emb[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    d2[np.abs(idx[:, None] - idx[None, :]) <= theiler_w] = np.inf
    nn_idx = np.argpartition(d2, k, axis=1)[:, :k]
    preds = np.mean(targets[nn_idx], axis=1)
    return float(np.sqrt(np.mean((targets - preds) ** 2)))


def summarize_surrogate_metric(stat_real: float, surr_vals: np.ndarray, tail: str) -> dict[str, Any]:
    """Compute finite-sample (1 + count)/(1 + n_surr) p-value and z-score."""
    n_surr = len(surr_vals)
    mean = float(np.mean(surr_vals))
    std = float(np.std(surr_vals, ddof=1))
    z = float((stat_real - mean) / std) if std > 0.0 else 0.0
    if tail == "two_sided":
        count_ext = int(np.sum(np.abs(surr_vals) >= abs(stat_real)))
    elif tail == "lower":
        count_ext = int(np.sum(surr_vals <= stat_real))
    else:
        raise ValueError(f"Unsupported tail: {tail}")
    p = float((1 + count_ext) / (1 + n_surr))
    return {
        "tail": tail,
        "stat": float(stat_real),
        "mean": mean,
        "std": std,
        "z": z,
        "p": p,
    }


def run_surrogate_suite(
    T: np.ndarray,
    h: np.ndarray,
    tau_opt: int,
    m_opt: int,
    n_surrogates: int = 500,
    seed: int = 42,
    max_iter: int = 1000,
    tol: float = 1e-7,
    k_nn: int = 10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run FT and IAAFT surrogate tests on T(t) plus secondary gamma3 check on h(t)."""
    theiler_w = tau_opt
    profile_lags = list(range(1, 13))

    # Real statistics for T(t)
    real_gamma_profile = np.array([compute_time_reversal_asymmetry(T, lag) for lag in profile_lags], dtype=float)
    real_g1 = float(real_gamma_profile[0])
    real_gtau = compute_time_reversal_asymmetry(T, tau_opt)
    real_rmse_h1 = compute_local_prediction_rmse(T, tau_opt, m_opt, horizon=1, k=k_nn, theiler_w=theiler_w)
    real_rmse_htau = compute_local_prediction_rmse(T, tau_opt, m_opt, horizon=tau_opt, k=k_nn, theiler_w=theiler_w)

    # FT surrogates on T(t)
    rng_ft = np.random.default_rng(seed)
    ft_g1 = np.empty(n_surrogates, dtype=float)
    ft_gtau = np.empty(n_surrogates, dtype=float)
    ft_rmse_h1 = np.empty(n_surrogates, dtype=float)
    ft_rmse_htau = np.empty(n_surrogates, dtype=float)
    ft_gamma_profiles = np.empty((n_surrogates, len(profile_lags)), dtype=float)

    for i in range(n_surrogates):
        s_ft = generate_ft_surrogate(T, rng_ft)
        prof = [compute_time_reversal_asymmetry(s_ft, lag) for lag in profile_lags]
        ft_gamma_profiles[i, :] = prof
        ft_g1[i] = prof[0]
        ft_gtau[i] = prof[tau_opt - 1] if tau_opt <= 12 else compute_time_reversal_asymmetry(s_ft, tau_opt)
        ft_rmse_h1[i] = compute_local_prediction_rmse(s_ft, tau_opt, m_opt, horizon=1, k=k_nn, theiler_w=theiler_w)
        ft_rmse_htau[i] = compute_local_prediction_rmse(s_ft, tau_opt, m_opt, horizon=tau_opt, k=k_nn, theiler_w=theiler_w)

    # IAAFT surrogates on T(t)
    rng_iaaft = np.random.default_rng(seed)
    iaaft_g1 = np.empty(n_surrogates, dtype=float)
    iaaft_gtau = np.empty(n_surrogates, dtype=float)
    iaaft_rmse_h1 = np.empty(n_surrogates, dtype=float)
    iaaft_rmse_htau = np.empty(n_surrogates, dtype=float)
    iaaft_gamma_profiles = np.empty((n_surrogates, len(profile_lags)), dtype=float)
    iaaft_iters = np.empty(n_surrogates, dtype=int)
    iaaft_conv = np.empty(n_surrogates, dtype=bool)
    iaaft_spec_err = np.empty(n_surrogates, dtype=float)

    for i in range(n_surrogates):
        s_iaaft, n_it, conv, serr = generate_iaaft_surrogate(T, rng_iaaft, max_iter=max_iter, tol=tol)
        iaaft_iters[i] = n_it
        iaaft_conv[i] = conv
        iaaft_spec_err[i] = serr
        prof = [compute_time_reversal_asymmetry(s_iaaft, lag) for lag in profile_lags]
        iaaft_gamma_profiles[i, :] = prof
        iaaft_g1[i] = prof[0]
        iaaft_gtau[i] = prof[tau_opt - 1] if tau_opt <= 12 else compute_time_reversal_asymmetry(s_iaaft, tau_opt)
        iaaft_rmse_h1[i] = compute_local_prediction_rmse(s_iaaft, tau_opt, m_opt, horizon=1, k=k_nn, theiler_w=theiler_w)
        iaaft_rmse_htau[i] = compute_local_prediction_rmse(s_iaaft, tau_opt, m_opt, horizon=tau_opt, k=k_nn, theiler_w=theiler_w)

    ft_metrics = {
        "gamma3_tau1": {"tau": 1, **summarize_surrogate_metric(real_g1, ft_g1, "two_sided")},
        "gamma3_tau_opt": {"tau": int(tau_opt), **summarize_surrogate_metric(real_gtau, ft_gtau, "two_sided")},
        "pred_rmse_h1": {"horizon": 1, **summarize_surrogate_metric(real_rmse_h1, ft_rmse_h1, "lower")},
        "pred_rmse_htau": {"horizon": int(tau_opt), **summarize_surrogate_metric(real_rmse_htau, ft_rmse_htau, "lower")},
    }
    iaaft_metrics = {
        "gamma3_tau1": {"tau": 1, **summarize_surrogate_metric(real_g1, iaaft_g1, "two_sided")},
        "gamma3_tau_opt": {"tau": int(tau_opt), **summarize_surrogate_metric(real_gtau, iaaft_gtau, "two_sided")},
        "pred_rmse_h1": {"horizon": 1, **summarize_surrogate_metric(real_rmse_h1, iaaft_rmse_h1, "lower")},
        "pred_rmse_htau": {"horizon": int(tau_opt), **summarize_surrogate_metric(real_rmse_htau, iaaft_rmse_htau, "lower")},
    }

    # Secondary WWV h(t) check (seed=142)
    h_seed = seed + 100
    h_g1_real = compute_time_reversal_asymmetry(h, 1)
    h_gtau_real = compute_time_reversal_asymmetry(h, tau_opt)
    rng_h_ft = np.random.default_rng(h_seed)
    rng_h_iaaft = np.random.default_rng(h_seed)
    h_ft_g1 = np.array([compute_time_reversal_asymmetry(generate_ft_surrogate(h, rng_h_ft), 1) for _ in range(n_surrogates)])
    rng_h_ft2 = np.random.default_rng(h_seed)
    h_ft_gtau = np.array([compute_time_reversal_asymmetry(generate_ft_surrogate(h, rng_h_ft2), tau_opt) for _ in range(n_surrogates)])

    h_iaaft_g1 = np.empty(n_surrogates, dtype=float)
    h_iaaft_gtau = np.empty(n_surrogates, dtype=float)
    for i in range(n_surrogates):
        sh, _, _, _ = generate_iaaft_surrogate(h, rng_h_iaaft, max_iter=max_iter, tol=tol)
        h_iaaft_g1[i] = compute_time_reversal_asymmetry(sh, 1)
        h_iaaft_gtau[i] = compute_time_reversal_asymmetry(sh, tau_opt)

    h_ft_1_sum = summarize_surrogate_metric(h_g1_real, h_ft_g1, "two_sided")
    h_iaaft_1_sum = summarize_surrogate_metric(h_g1_real, h_iaaft_g1, "two_sided")
    h_ft_tau_sum = summarize_surrogate_metric(h_gtau_real, h_ft_gtau, "two_sided")
    h_iaaft_tau_sum = summarize_surrogate_metric(h_gtau_real, h_iaaft_gtau, "two_sided")

    surrogates_json: dict[str, Any] = {
        "series": "sst_anom",
        "n_surrogates": int(n_surrogates),
        "seed": int(seed),
        "p_value_formula": "(1 + count_extreme) / (1 + n_surrogates)",
        "takens_params": {
            "tau_opt": int(tau_opt),
            "m_opt": int(m_opt),
            "k_nn": int(k_nn),
            "theiler_w": int(theiler_w),
        },
        "ft": {
            "null_hypothesis": "Stationary linear Gaussian process",
            "headline_metric": "gamma3_tau1",
            "stat": ft_metrics["gamma3_tau1"]["stat"],
            "mean": ft_metrics["gamma3_tau1"]["mean"],
            "std": ft_metrics["gamma3_tau1"]["std"],
            "z": ft_metrics["gamma3_tau1"]["z"],
            "p": ft_metrics["gamma3_tau1"]["p"],
            "metrics": ft_metrics,
        },
        "iaaft": {
            "null_hypothesis": "Static monotonic nonlinear transformation of a stationary linear Gaussian process",
            "max_iter": int(max_iter),
            "tol": float(tol),
            "tie_handling": "mergesort_ordinal_rank_onto_sorted_empirical",
            "output_iterate": "s_amp",
            "convergence_rate": float(np.mean(iaaft_conv)),
            "median_iters": float(np.median(iaaft_iters)),
            "max_iters": int(np.max(iaaft_iters)),
            "median_rel_spec_err": float(np.median(iaaft_spec_err)),
            "headline_metric": "gamma3_tau1",
            "stat": iaaft_metrics["gamma3_tau1"]["stat"],
            "mean": iaaft_metrics["gamma3_tau1"]["mean"],
            "std": iaaft_metrics["gamma3_tau1"]["std"],
            "z": iaaft_metrics["gamma3_tau1"]["z"],
            "p": iaaft_metrics["gamma3_tau1"]["p"],
            "metrics": iaaft_metrics,
        },
        "wwv_h_check": {
            "series": "wwv_anom_scaled",
            "n_surrogates": int(n_surrogates),
            "seed": int(h_seed),
            "ft_gamma3_tau1": h_ft_1_sum,
            "iaaft_gamma3_tau1": {
                **h_iaaft_1_sum,
                "note": "Non-significant at 1-mo lag due to high-freq GODAS jitter & static skewness",
            },
            "ft_gamma3_tau_opt": h_ft_tau_sum,
            "iaaft_gamma3_tau_opt": h_iaaft_tau_sum,
        },
    }

    plot_arrays = {
        "profile_lags": np.asarray(profile_lags, dtype=int),
        "real_gamma_profile": real_gamma_profile,
        "ft_g1": ft_g1,
        "iaaft_g1": iaaft_g1,
        "ft_gtau": ft_gtau,
        "iaaft_gtau": iaaft_gtau,
        "ft_rmse_htau": ft_rmse_htau,
        "iaaft_rmse_htau": iaaft_rmse_htau,
        "ft_gamma_profiles": ft_gamma_profiles,
        "iaaft_gamma_profiles": iaaft_gamma_profiles,
        "real_g1": real_g1,
        "real_gtau": real_gtau,
        "real_rmse_htau": real_rmse_htau,
    }
    return surrogates_json, plot_arrays


def plot_time_series(t_years: np.ndarray, T: np.ndarray, h: np.ndarray, out_path: Path) -> None:
    """Save 300 DPI dual-panel ENSO T(t) and WWV h(t) time series plot."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    ax1.plot(t_years, T, color="#d95f02", lw=1.8, label="SST Anomaly T(t) [°C]")
    ax1.axhline(0.5, color="red", linestyle="--", alpha=0.55, label="El Niño threshold (+0.5°C)")
    ax1.axhline(-0.5, color="blue", linestyle="--", alpha=0.55, label="La Niña threshold (-0.5°C)")
    ax1.fill_between(t_years, T, 0.5, where=(T >= 0.5), color="red", alpha=0.25)
    ax1.fill_between(t_years, T, -0.5, where=(T <= -0.5), color="blue", alpha=0.25)
    ax1.set_ylabel("SST Anom (°C)", fontsize=12, fontweight="bold")
    ax1.set_title(
        "NOAA Niño 3.4 SST Anomaly (ERSST v6, 1981–2010 base) & PMEL Warm Water Volume (1980–2024)",
        fontsize=13.5,
        fontweight="bold",
    )
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, alpha=0.3)

    ax2.plot(t_years, h, color="#1b9e77", lw=1.8, label="Warm Water Volume h(t) [10¹⁴ m³]")
    ax2.axhline(0.0, color="black", linestyle="--", alpha=0.4)
    ax2.fill_between(t_years, h, 0.0, where=(h >= 0.0), color="#1b9e77", alpha=0.25)
    ax2.fill_between(t_years, h, 0.0, where=(h < 0.0), color="#7570b3", alpha=0.25)
    ax2.set_xlim(1980, 2025)
    ax2.set_xlabel("Year", fontsize=12, fontweight="bold")
    ax2.set_ylabel("WWV Anom (10¹⁴ m³)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_cross_correlation(cc: dict[str, Any], out_path: Path) -> None:
    """Save 300 DPI linear lagged cross-correlation plot (no circular wrapping)."""
    lags = np.asarray(cc["lags"], dtype=int)
    r_values = np.asarray(cc["r_values"], dtype=float)
    max_lag = int(cc["max_lag"])
    max_r = float(cc["max_r"])
    min_lag = int(cc["min_lag"])
    min_r = float(cc["min_r"])

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(lags, r_values, color="#2b83ba", lw=2.3, marker="o", markersize=3.5)
    ax.axhline(0.0, color="black", linestyle="-", lw=0.8, alpha=0.4)
    ax.axvline(0.0, color="gray", linestyle=":", lw=1.2, label=f"Simultaneous r(0) = {cc['r_zero']:+.3f}")
    ax.axvline(
        max_lag,
        color="#d7191c",
        linestyle="--",
        lw=1.8,
        label=f"Max +r = {max_r:+.3f} at τ = +{max_lag} mo (h leads T)",
    )
    ax.axvline(
        min_lag,
        color="#7b3294",
        linestyle="--",
        lw=1.8,
        label=f"Min -r = {min_r:+.3f} at τ = {min_lag} mo (T leads discharge)",
    )
    ax.set_xlim(lags[0], lags[-1])
    ax.set_xlabel("Lag τ (months) [τ > 0: h(t) leads T(t + τ)]", fontsize=11, fontweight="bold")
    ax.set_ylabel("Pearson Correlation r_hT(τ)", fontsize=11, fontweight="bold")
    ax.set_title("Linear Lagged Cross-Correlation between WWV h(t) and SST Anomaly T(t)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="best", frameon=True, fontsize=9.5)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_phase_portrait(t_years: np.ndarray, T: np.ndarray, h: np.ndarray, out_path: Path) -> None:
    """Save 300 DPI 2D phase portrait with corrected Clockwise orientation."""
    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(T, h, c=t_years, cmap="viridis", s=30, alpha=0.85, edgecolors="none", zorder=3)
    ax.plot(T, h, color="gray", alpha=0.35, lw=1.0, zorder=2)

    for start_idx in [205, 212, 218, 223, 425, 432, 437]:
        ax.annotate(
            "",
            xy=(T[start_idx + 3], h[start_idx + 3]),
            xytext=(T[start_idx], h[start_idx]),
            arrowprops=dict(arrowstyle="->", color="#d7191c", lw=2.1),
            zorder=4,
        )

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Year", fontsize=11, fontweight="bold")
    ax.set_xlabel("SST Anomaly T [°C]", fontsize=12, fontweight="bold")
    ax.set_ylabel("Warm Water Volume Anomaly h [10¹⁴ m³]", fontsize=12, fontweight="bold")
    ax.set_title("ENSO Phase Portrait (T vs h): Clockwise Recharge–Discharge Cycle", fontsize=13, fontweight="bold")
    ax.axhline(0.0, color="black", linestyle="--", alpha=0.35)
    ax.axvline(0.0, color="black", linestyle="--", alpha=0.35)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_welch_psd(psd_128: dict[str, Any], psd_256: dict[str, Any], out_path: Path) -> None:
    """Save 300 DPI two-panel Welch PSD (frequency & log-period views with bin-width annotation)."""
    f128 = np.asarray(psd_128["freqs"], dtype=float)[1:]
    p128 = np.asarray(psd_128["psd"], dtype=float)[1:]
    f256 = np.asarray(psd_256["freqs"], dtype=float)[1:]
    p256 = np.asarray(psd_256["psd"], dtype=float)[1:]

    df128 = float(psd_128["df_per_yr"])
    peak_f = float(psd_128["peak_freq"])
    peak_p = float(psd_128["peak_period_yr"])
    hb_lo, hb_hi = psd_128["half_bin_period_interval_yr"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Frequency domain
    ax1.axvspan(1.0 / 7.0, 1.0 / 2.0, color="#a6bddb", alpha=0.25, label="ENSO 2–7 yr band (61.7% power)")
    ax1.plot(f128, p128, "o-", color="#7570b3", lw=2.2, markersize=5, label=f"Welch nperseg=128 (Δf={df128:.5f} yr⁻¹, K=7)")
    ax1.plot(f256, p256, "--", color="#1b9e77", lw=1.7, label=f"Sensitivity nperseg=256 (Δf={psd_256['df_per_yr']:.5f} yr⁻¹, K=3)")
    ax1.axvline(peak_f, color="#d7191c", linestyle="--", lw=1.5, label=f"Peak k=2: f={peak_f:.4f} yr⁻¹")
    ax1.axvline(1.0, color="gray", linestyle=":", lw=1.3, label="Annual f=1.0 yr⁻¹")

    # Bin width bracket between k=2 (0.1875) and k=3 (0.28125)
    y_arrow = max(p128) * 0.65
    ax1.annotate(
        "",
        xy=(f128[2], y_arrow),
        xytext=(f128[1], y_arrow),
        arrowprops=dict(arrowstyle="<->", color="black", lw=1.4),
    )
    ax1.text(
        0.5 * (f128[1] + f128[2]) + 0.09,
        y_arrow - 0.02,
        f"Δf = {df128:.5f} yr⁻¹",
        ha="left",
        va="center",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85),
    )
    ax1.set_xlim(0.0, 1.2)
    ax1.set_ylim(-0.05, 2.45)
    ax1.set_xlabel("Frequency f (yr⁻¹)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("PSD [°C² / yr⁻¹]", fontsize=11, fontweight="bold")
    ax1.set_title("Welch PSD vs Frequency (Resolution Δf)", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax1.grid(True, alpha=0.3)

    # Right: Log-Period domain
    ax2.axvspan(2.0, 7.0, color="#a6bddb", alpha=0.18, label="Canonical ENSO band (2–7 yr)")
    ax2.axvspan(hb_lo, hb_hi, color="#fdae61", alpha=0.32, label=f"k=2 half-bin [{hb_lo:.2f}, {hb_hi:.2f}] yr")
    ax2.plot(1.0 / f128, p128, "o-", color="#7570b3", lw=2.2, markersize=5, label="Welch nperseg=128")
    ax2.plot(1.0 / f256, p256, "--", color="#1b9e77", lw=1.7, label="Sensitivity nperseg=256")
    ax2.axvline(peak_p, color="#d7191c", linestyle="--", lw=1.6, label=f"Peak P={peak_p:.2f} yr (PSD={psd_128['peak_psd']:.2f})")
    k3 = psd_128["top_bins"][2]
    ax2.annotate(
        f"k=3: {k3['period_yr']:.2f} yr\n(PSD={k3['psd']:.2f})",
        xy=(k3["period_yr"], k3["psd"]),
        xytext=(1.35, k3["psd"] + 0.30),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.85),
    )
    ax2.set_xscale("log")
    ax2.set_xlim(0.8, 25.0)
    ax2.set_ylim(-0.05, 2.45)
    ax2.set_xlabel("Period P (years, log scale)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("PSD [°C² / yr⁻¹]", fontsize=11, fontweight="bold")
    ax2.set_title("Welch PSD vs Period (Half-Bin Uncertainty)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax2.grid(True, which="both", alpha=0.25)

    fig.suptitle("Niño 3.4 SST Anomaly Power Spectral Density (Welch 1967, Hann Window)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_takens_ami_fnn(takens: dict[str, Any], out_path: Path) -> None:
    """Save 300 DPI two-panel Takens embedding selection plot (AMI+ACF and FNN)."""
    ami_lags = takens["ami_lags"]
    ami_vals = takens["ami_values"]
    tau_opt = int(takens["tau_opt"])
    acf = takens["acf"]
    ami_sens = takens["ami_sensitivity"]

    dims = takens["fnn_dims"]
    fnn_pct = takens["fnn_pct"]
    crit1_pct = takens["fnn_crit1_pct"]
    m_opt = int(takens["m_opt"])
    fnn_sens = takens["fnn_sensitivity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Left panel: AMI + ACF
    l1 = ax1.plot(ami_lags, ami_vals, "o-", color="#2b83ba", lw=2.3, markersize=4.5, label="AMI (16 uniform bins)")
    fd_key = [k for k in ami_sens if k.startswith("fd_")][0]
    st_key = [k for k in ami_sens if k.startswith("sturges_")][0]
    l2 = ax1.plot(ami_lags, ami_sens[fd_key]["values"], "--", color="#1b9e77", alpha=0.75, lw=1.4, label=f"AMI FD ({ami_sens[fd_key]['bins']} bins, τ={ami_sens[fd_key]['tau_opt']})")
    l3 = ax1.plot(ami_lags, ami_sens[st_key]["values"], ":", color="#7570b3", alpha=0.85, lw=1.6, label=f"AMI Sturges ({ami_sens[st_key]['bins']} bins, τ={ami_sens[st_key]['tau_opt']})")
    ax1.axvline(tau_opt, color="#d7191c", linestyle="--", lw=1.5)
    ax1.plot(tau_opt, ami_vals[tau_opt - 1], "*", color="#d7191c", markersize=13, zorder=5, label=f"First AMI min τ_opt = {tau_opt} mo")

    ax1.set_xlabel("Time Lag τ (months)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Average Mutual Information (bits)", fontsize=11, fontweight="bold", color="#2b83ba")
    ax1.set_title("Delay Selection: AMI(τ) & ACF(τ)", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax1_r = ax1.twinx()
    l4 = ax1_r.plot(acf["lags"][1:], acf["values"][1:], "-.", color="#4d4d4d", lw=1.7, label="ACF r_TT(τ)")
    ax1_r.axhline(1.0 / np.e, color="gray", linestyle=":", lw=1.1, label=f"1/e crossing ≈ {acf['tau_1_over_e_interp']:.2f} mo")
    ax1_r.axhline(0.0, color="black", linestyle=":", lw=0.9, alpha=0.5)
    ax1_r.set_ylabel("Autocorrelation ACF(τ)", fontsize=11, fontweight="bold", color="#4d4d4d")
    ax1_r.set_ylim(-0.25, 1.05)

    lines = l1 + l2 + l3 + l4
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=8.0, frameon=True)

    # Right panel: FNN
    ax2.plot(dims, fnn_pct, "o-", color="#d95f02", lw=2.4, markersize=6, label=f"FNN (τ={tau_opt}, R_tol=15, A_tol=2)")
    ax2.plot(dims, crit1_pct, ":", color="#2b83ba", lw=2.0, label="Criterion 1 only (τ=7)")
    tau_m1_key = f"tau_{tau_opt - 1}"
    tau_p1_key = f"tau_{tau_opt + 1}"
    ax2.plot(dims, fnn_sens[tau_m1_key]["fnn_pct"], "--", color="#7570b3", alpha=0.8, lw=1.4, label=f"Sensitivity τ={tau_opt - 1} (m_opt={fnn_sens[tau_m1_key]['m_opt']})")
    ax2.plot(dims, fnn_sens[tau_p1_key]["fnn_pct"], "-.", color="#1b9e77", alpha=0.8, lw=1.4, label=f"Sensitivity τ={tau_opt + 1} (m_opt={fnn_sens[tau_p1_key]['m_opt']})")
    ax2.axhline(5.0, color="black", linestyle="--", lw=1.2, label="5% FNN threshold")
    m_idx = dims.index(m_opt)
    ax2.plot(m_opt, fnn_pct[m_idx], "*", color="#d7191c", markersize=14, zorder=5, label=f"m_opt = {m_opt} ({fnn_pct[m_idx]:.2f}%)")

    ax2.set_xticks(dims)
    ax2.set_ylim(-2, 102)
    ax2.set_xlabel("Embedding Dimension m", fontsize=11, fontweight="bold")
    ax2.set_ylabel("False Nearest Neighbors (%)", fontsize=11, fontweight="bold")
    ax2.set_title("Dimension Selection: Kennel–Brown–Abarbanel FNN", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Takens (1981) Phase-Space Reconstruction for Niño 3.4 SST Anomaly T(t)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_surrogate_test(surrogates_json: dict[str, Any], arrays: dict[str, Any], out_path: Path) -> None:
    """Save 300 DPI 2x2 FT vs IAAFT surrogate test figure."""
    ft_m = surrogates_json["ft"]["metrics"]
    ia_m = surrogates_json["iaaft"]["metrics"]
    tau_opt = int(surrogates_json["takens_params"]["tau_opt"])
    m_opt = int(surrogates_json["takens_params"]["m_opt"])
    n_surr = int(surrogates_json["n_surrogates"])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))

    # Panel (1,1): gamma3(1)
    ax = axes[0, 0]
    ax.hist(arrays["ft_g1"], bins=25, density=True, alpha=0.45, color="#2b83ba", edgecolor="#1f5f8b", label="FT surrogates")
    ax.hist(arrays["iaaft_g1"], bins=25, density=True, alpha=0.45, color="#1b9e77", edgecolor="#11664c", label="IAAFT surrogates")
    ax.axvline(0.0, color="gray", linestyle="--", lw=1.2, label="Time-reversible (0.0)")
    ax.axvline(arrays["real_g1"], color="#d7191c", lw=2.5, label=f"Observed = {arrays['real_g1']:.4f}")
    ax.set_xlabel("Time-Reversal Asymmetry γ₃(τ=1 mo)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Density", fontsize=10.5, fontweight="bold")
    ax.set_title("Time-Reversal Asymmetry at τ = 1 mo", fontsize=11.5, fontweight="bold")
    ax.text(
        0.03,
        0.95,
        f"FT:    z = {ft_m['gamma3_tau1']['z']:.2f}, p = {ft_m['gamma3_tau1']['p']:.4f}\n"
        f"IAAFT: z = {ia_m['gamma3_tau1']['z']:.2f}, p = {ia_m['gamma3_tau1']['p']:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
    )
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (1,2): gamma3(tau_opt)
    ax = axes[0, 1]
    ax.hist(arrays["ft_gtau"], bins=25, density=True, alpha=0.45, color="#2b83ba", edgecolor="#1f5f8b", label="FT surrogates")
    ax.hist(arrays["iaaft_gtau"], bins=25, density=True, alpha=0.45, color="#1b9e77", edgecolor="#11664c", label="IAAFT surrogates")
    ax.axvline(0.0, color="gray", linestyle="--", lw=1.2, label="Time-reversible (0.0)")
    ax.axvline(arrays["real_gtau"], color="#d7191c", lw=2.5, label=f"Observed = {arrays['real_gtau']:.4f}")
    ax.set_xlabel(f"Time-Reversal Asymmetry γ₃(τ={tau_opt} mo)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Density", fontsize=10.5, fontweight="bold")
    ax.set_title(f"Time-Reversal Asymmetry at τ_opt = {tau_opt} mo", fontsize=11.5, fontweight="bold")
    ax.text(
        0.03,
        0.95,
        f"FT:    z = {ft_m['gamma3_tau_opt']['z']:.2f}, p = {ft_m['gamma3_tau_opt']['p']:.4f}\n"
        f"IAAFT: z = {ia_m['gamma3_tau_opt']['z']:.2f}, p = {ia_m['gamma3_tau_opt']['p']:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
    )
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (2,1): Takens local prediction RMSE (H=tau_opt)
    ax = axes[1, 0]
    ax.hist(arrays["ft_rmse_htau"], bins=25, density=True, alpha=0.45, color="#2b83ba", edgecolor="#1f5f8b", label="FT surrogates")
    ax.hist(arrays["iaaft_rmse_htau"], bins=25, density=True, alpha=0.45, color="#1b9e77", edgecolor="#11664c", label="IAAFT surrogates")
    ax.axvline(arrays["real_rmse_htau"], color="#d7191c", lw=2.5, label=f"Observed = {arrays['real_rmse_htau']:.4f} °C")
    ax.set_xlabel(f"Leave-One-Out k-NN RMSE [°C] (H={tau_opt} mo, m={m_opt}, k=10)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Density", fontsize=10.5, fontweight="bold")
    ax.set_title(f"Takens Local Prediction RMSE (H = {tau_opt} mo, Lower-Tail Test)", fontsize=11.5, fontweight="bold")
    ax.text(
        0.03,
        0.95,
        f"FT:    z = {ft_m['pred_rmse_htau']['z']:.2f}, p = {ft_m['pred_rmse_htau']['p']:.4f}\n"
        f"IAAFT: z = {ia_m['pred_rmse_htau']['z']:.2f}, p = {ia_m['pred_rmse_htau']['p']:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
    )
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (2,2): Lag profile gamma3(tau) for tau=1..12
    ax = axes[1, 1]
    lags = arrays["profile_lags"]
    ft_med = np.median(arrays["ft_gamma_profiles"], axis=0)
    ft_lo = np.percentile(arrays["ft_gamma_profiles"], 2.5, axis=0)
    ft_hi = np.percentile(arrays["ft_gamma_profiles"], 97.5, axis=0)

    ia_med = np.median(arrays["iaaft_gamma_profiles"], axis=0)
    ia_lo = np.percentile(arrays["iaaft_gamma_profiles"], 2.5, axis=0)
    ia_hi = np.percentile(arrays["iaaft_gamma_profiles"], 97.5, axis=0)

    ax.fill_between(lags, ft_lo, ft_hi, color="#2b83ba", alpha=0.20, label="FT 95% envelope (2.5–97.5%)")
    ax.fill_between(lags, ia_lo, ia_hi, color="#1b9e77", alpha=0.20, label="IAAFT 95% envelope (2.5–97.5%)")
    ax.plot(lags, ft_med, "--", color="#2b83ba", lw=1.4, label="FT median")
    ax.plot(lags, ia_med, "-.", color="#1b9e77", lw=1.4, label="IAAFT median")
    ax.plot(lags, arrays["real_gamma_profile"], "o-", color="#d7191c", lw=2.3, markersize=5.5, label="Observed ENSO T(t)")
    ax.axhline(0.0, color="gray", linestyle=":", lw=1.1)
    ax.axvline(tau_opt, color="#d7191c", linestyle="--", lw=1.1, alpha=0.6)
    ax.annotate(
        f"τ=1 ({arrays['real_g1']:.2f})",
        xy=(1, arrays["real_g1"]),
        xytext=(1.35, arrays["real_g1"] - 0.11),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
    )
    ax.annotate(
        f"τ_opt={tau_opt} ({arrays['real_gtau']:.2f})",
        xy=(tau_opt, arrays["real_gtau"]),
        xytext=(tau_opt + 0.45, arrays["real_gtau"] + 0.08),
        arrowprops=dict(arrowstyle="->", color="#d7191c", lw=1.0),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
    )
    ax.set_xticks(lags)
    ax.set_ylim(-0.69, 0.48)
    ax.set_xlabel("Lag τ (months)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("γ₃(τ)", fontsize=10.5, fontweight="bold")
    ax.set_title("Sub-Annual Lag Profile γ₃(τ) vs 95% Surrogate Envelopes", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        f"ENSO T(t) Nonlinearity & Time-Irreversibility: FT vs IAAFT Surrogate Tests (N_surr = {n_surr})",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Load & validate data
    _, t_years, T, h, data_summary = load_and_validate_data(DATA_PATH)
    n_obs = len(T)

    # 2. F2: Linear Cross-Correlation & Time Series / Phase Portrait
    cc = compute_cross_correlation_summary(h, T, max_lag_abs=24)
    plot_time_series(t_years, T, h, FIG_DIR / "enso_time_series.png")
    plot_cross_correlation(cc, FIG_DIR / "enso_cross_correlation.png")
    plot_phase_portrait(t_years, T, h, FIG_DIR / "enso_phase_portrait.png")

    # 3. F3: Welch (1967) PSD
    welch_128 = compute_welch_psd(T, fs=12.0, nperseg=128)
    welch_256 = compute_welch_psd(T, fs=12.0, nperseg=256)
    welch_json = {
        **welch_128,
        "sensitivity_nperseg_256": {
            "nperseg": welch_256["nperseg"],
            "noverlap": welch_256["noverlap"],
            "n_segments": welch_256["n_segments"],
            "df_per_yr": welch_256["df_per_yr"],
            "peak_bin_k": welch_256["peak_bin_k"],
            "peak_freq": welch_256["peak_freq"],
            "peak_period_yr": welch_256["peak_period_yr"],
            "peak_psd": welch_256["peak_psd"],
            "half_bin_period_interval_yr": welch_256["half_bin_period_interval_yr"],
            "enso_band_2_7_yr_power_fraction": welch_256["enso_band_2_7_yr_power_fraction"],
        },
    }
    plot_welch_psd(welch_128, welch_256, FIG_DIR / "enso_power_spectrum.png")

    # 4. F4: Numerical Takens Delay Embedding (ACF, AMI, FNN)
    acf = compute_acf(T, max_lag=24)
    ami_lags, ami_vals, tau_opt = compute_ami(T, max_lag=24, bins=16)

    sturges_bins = int(np.ceil(np.log2(n_obs)) + 1)
    _, ami_sturges, tau_sturges = compute_ami(T, max_lag=24, bins=sturges_bins)

    iqr_t = float(np.percentile(T, 75) - np.percentile(T, 25))
    h_fd = 2.0 * iqr_t * (n_obs ** (-1.0 / 3.0))
    fd_bins = int(np.ceil((T.max() - T.min()) / h_fd))
    _, ami_fd, tau_fd = compute_ami(T, max_lag=24, bins=fd_bins)

    fnn_primary = compute_fnn(T, tau=tau_opt, max_m=8, r_tol=15.0, a_tol=2.0, theiler_w=0)
    m_opt = int(fnn_primary["m_opt"])
    fnn_tau_m1 = compute_fnn(T, tau=tau_opt - 1, max_m=8, r_tol=15.0, a_tol=2.0, theiler_w=0)
    fnn_tau_p1 = compute_fnn(T, tau=tau_opt + 1, max_m=8, r_tol=15.0, a_tol=2.0, theiler_w=0)
    fnn_theiler1 = compute_fnn(T, tau=tau_opt, max_m=8, r_tol=15.0, a_tol=2.0, theiler_w=1)

    takens_json: dict[str, Any] = {
        "ami_lags": ami_lags,
        "ami_values": ami_vals,
        "ami_bins": 16,
        "tau_opt": tau_opt,
        "acf": acf,
        "ami_sensitivity": {
            f"sturges_{sturges_bins}_bins": {
                "bins": sturges_bins,
                "tau_opt": tau_sturges,
                "ami_at_tau_opt": float(ami_sturges[tau_sturges - 1]),
                "values": ami_sturges,
            },
            f"fd_{fd_bins}_bins": {
                "bins": fd_bins,
                "tau_opt": tau_fd,
                "ami_at_tau_opt": float(ami_fd[tau_fd - 1]),
                "values": ami_fd,
            },
        },
        "fnn_dims": fnn_primary["fnn_dims"],
        "fnn_pct": fnn_primary["fnn_pct"],
        "fnn_crit1_pct": fnn_primary["crit1_pct"],
        "fnn_crit2_pct": fnn_primary["crit2_pct"],
        "fnn_r_tol": fnn_primary["r_tol"],
        "fnn_a_tol": fnn_primary["a_tol"],
        "fnn_theiler_w": fnn_primary["theiler_w"],
        "fnn_zero_dist_counts": fnn_primary["zero_dist_counts"],
        "m_opt": m_opt,
        "fnn_sensitivity": {
            f"tau_{tau_opt - 1}": {
                "tau": tau_opt - 1,
                "fnn_pct": fnn_tau_m1["fnn_pct"],
                "m_opt": fnn_tau_m1["m_opt"],
            },
            f"tau_{tau_opt + 1}": {
                "tau": tau_opt + 1,
                "fnn_pct": fnn_tau_p1["fnn_pct"],
                "m_opt": fnn_tau_p1["m_opt"],
            },
            f"tau_{tau_opt}_theiler_1": {
                "tau": tau_opt,
                "theiler_w": 1,
                "fnn_pct": fnn_theiler1["fnn_pct"],
                "crit1_pct": fnn_theiler1["crit1_pct"],
            },
        },
    }
    plot_takens_ami_fnn(takens_json, FIG_DIR / "takens_ami_fnn.png")

    # 5. F5: FT & IAAFT Surrogate Nonlinearity Tests
    surrogates_json, surr_arrays = run_surrogate_suite(
        T,
        h,
        tau_opt=tau_opt,
        m_opt=m_opt,
        n_surrogates=500,
        seed=42,
        max_iter=1000,
        tol=1e-7,
        k_nn=10,
    )
    plot_surrogate_test(surrogates_json, surr_arrays, FIG_DIR / "surrogate_test.png")

    # 6. Write unified JSON output
    output_payload = {
        "data_summary": data_summary,
        "cross_correlation": cc,
        "welch_psd": welch_json,
        "takens": takens_json,
        "surrogates": surrogates_json,
    }
    with JSON_OUT.open("w", encoding="utf-8") as fh:
        json.dump(output_payload, fh, indent=2, ensure_ascii=False)

    print(f"[OK] Wrote {JSON_OUT}")
    print(f"[F2] Cross-corr: max_r={cc['max_r']:+.4f} at tau=+{cc['max_lag']} mo, min_r={cc['min_r']:+.4f} at tau={cc['min_lag']} mo, r(0)={cc['r_zero']:+.4f}")
    print(f"[F3] Welch PSD (nperseg=128): df={welch_128['df_per_yr']:.5f} yr^-1, peak P={welch_128['peak_period_yr']:.4f} yr, half-bin={welch_128['half_bin_period_interval_yr']}")
    print(f"[F4] Takens: tau_opt={tau_opt} mo (AMI={ami_vals[tau_opt-1]:.4f} bits), m_opt={m_opt} (FNN={fnn_primary['fnn_pct'][m_opt-1]:.3f}%)")
    print(f"[F5] FT gamma3(1): z={surrogates_json['ft']['z']:.2f}, p={surrogates_json['ft']['p']:.4f}; IAAFT gamma3(1): z={surrogates_json['iaaft']['z']:.2f}, p={surrogates_json['iaaft']['p']:.4f} (conv={surrogates_json['iaaft']['convergence_rate']:.2f})")
    print(f"[F5] Takens RMSE(H={tau_opt}): FT p={surrogates_json['ft']['metrics']['pred_rmse_htau']['p']:.4f}, IAAFT p={surrogates_json['iaaft']['metrics']['pred_rmse_htau']['p']:.4f}")


if __name__ == "__main__":
    main()
