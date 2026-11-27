#!/usr/bin/env python3
"""Isolated single-process EPDE discovery runner for ENSO (M2: F6-F9).

Runs exactly one (variant, train_frac, seed) discovery in a fresh Python process
so EPDE's module-level caches, active_config, and EvolutionaryParams singleton remain
completely isolated across runs, matching the architecture of EPDE/projects/pic/.
Uses 100% standard out-of-the-box EPDE components from the domain_refactor branch.
"""

from __future__ import annotations

import os
import sys

# Pin BLAS threads BEFORE importing numpy / torch / epde
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["MPLBACKEND"] = "Agg"

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PIC_DIR = Path("/workspace/EPDE/projects/pic")
EPDE_ROOT = Path("/workspace/EPDE")
for _p in (str(EPDE_ROOT), str(PIC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import epde
from epde.interface.prepared_tokens import TrigonometricTokens
from epde_bench.metrics import canonical_tokens

DATA_PATH = Path("/workspace/data/processed/enso_monthly_1980_2024.csv")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_variant_spec(variant: str, epochs: int, pop_size: int) -> dict[str, Any]:
    """Return physical EpdeSearch configuration using standard EPDE domain_refactor defaults."""
    base_cfg: dict[str, Any] = {
        "domain": {"boundary_width": "auto", "time_axis": 0, "evaluation_form": "strong"},
        "preprocessing": {
            "default_preprocessor_type": "poly",
            "preprocessor_kwargs": {"polynomial_window": 11, "poly_order": 3, "mp_poolsize": 1},
            "max_deriv_order": [1],
        },
        "search_space": {
            "data_fun_pow": 3,
            "deriv_fun_pow": 1,
            "equation_terms_max_number": 6,
            "equation_factors_max_number": {"factors_num": [1, 2], "probas": [0.65, 0.35]},
            "system_rps_mode": "repair",
        },
        "objectives": {},  # 100% standard domain_refactor defaults (WAPE + Dyad Instability + VWSR)
        "solver": {"use_solver": False, "device": "cpu"},
        "evolution": {
            "population_size": int(pop_size),
            "training_epochs": int(epochs),
            "early_stopping_patience": max(5, int(epochs // 2)),
        },
        "runtime": {
            "memory_for_cache": 2,
            "verbose_params": {"show_iter_idx": False, "candidate_objectives": False},
        },
    }

    if variant == "autonomous_fd":
        base_cfg["preprocessing"] = {
            "default_preprocessor_type": "FD",
            "preprocessor_kwargs": {"scheme": "central", "accuracy": 4},
            "max_deriv_order": [1],
        }
    elif variant == "autonomous_poly":
        pass
    elif variant == "seasonal_poly":
        pass
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return base_cfg


def build_additional_tokens(variant: str) -> list[Any]:
    tokens: list[Any] = []
    if variant == "seasonal_poly":
        tokens.append(
            TrigonometricTokens(freq_values=[float(2.0 * np.pi)], dimensionality=0, meaningful=True)
        )
    return tokens


def run_isolated(variant: str, seed: int, train_frac: float, epochs: int, pop_size: int) -> dict[str, Any]:
    seed_everything(seed)
    df = pd.read_csv(DATA_PATH)
    t_all = df["time_years"].to_numpy(dtype=float)
    t_all = t_all - t_all[0]
    T_all = df["sst_anom"].to_numpy(dtype=float)
    h_all = df["wwv_anom_scaled"].to_numpy(dtype=float)

    split = len(t_all) if train_frac >= 1.0 else int(len(t_all) * train_frac)
    t_arr = t_all[:split].copy()
    T_arr = T_all[:split].copy()
    h_arr = h_all[:split].copy()

    cfg = build_variant_spec(variant, epochs=epochs, pop_size=pop_size)

    t0 = time.perf_counter()
    with epde.EpdeSearch(config=cfg) as search:
        _, dom = search.createDomain([t_arr], ID=0)
        tokens = build_additional_tokens(variant)
        _, traj = search.createTrajectory(
            {"T": T_arr, "h": h_arr},
            dom,
            cache_id=0,
            preprocessor=None,
        )
        search.fit(data=[traj], additional_tokens=tokens)
        fit_seconds = float(time.perf_counter() - t0)

        level0 = search.equations(only_print=False, num=1)
        lvl0 = level0[0] if level0 else []

        fronts: list[list[str]] = []
        objectives: list[list[float]] = []
        for sol in lvl0:
            eq_lines = [
                line.strip()
                for line in sol.text_form.split("\n")
                if "=" in line and not line.strip().startswith("{")
            ]
            fronts.append(eq_lines)
            obj_vals = [float(v) for v in list(sol.obj_fun)]
            objectives.append(obj_vals)

        by_var = search.equations_by_variable(only_print=False)
        per_var_fronts: dict[str, list[dict[str, Any]]] = {"T": [], "h": []}
        for var in ("T", "h"):
            for eq in by_var.get(var, []):
                tf = eq.text_form.strip()
                weights_f = [float(x) for x in np.asarray(eq.weights_final, dtype=float).ravel()]
                stab = float(eq.coefficients_stability)
                wape_val = float(eq.fitness_value)
                per_var_fronts[var].append(
                    {
                        "text_form": tf,
                        "canonical": repr(canonical_tokens([tf])),
                        "wape": wape_val,
                        "instability": stab,
                        "weights_final": weights_f,
                    }
                )

        inner_shape = [int(x) for x in dom.inner_shape] if hasattr(dom, "inner_shape") else []
        boundary_w = [int(x) for x in dom.boundary_width] if isinstance(getattr(dom, "boundary_width", None), (list, tuple, np.ndarray)) else [int(getattr(dom, "boundary_width", 0))]

    return {
        "status": "ok",
        "pid": int(os.getpid()),
        "variant": variant,
        "seed": int(seed),
        "train_frac": float(train_frac),
        "n_samples": int(len(t_arr)),
        "inner_shape": inner_shape,
        "boundary_width": boundary_w,
        "fit_seconds": fit_seconds,
        "search_config": cfg,
        "front": fronts,
        "objectives": objectives,
        "per_variable_fronts": per_var_fronts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one isolated EPDE seed on ENSO data.")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-frac", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--pop-size", type=int, default=32)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record = run_isolated(
        variant=args.variant,
        seed=args.seed,
        train_frac=args.train_frac,
        epochs=args.epochs,
        pop_size=args.pop_size,
    )
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] {args.variant} tf={args.train_frac} seed={args.seed} pid={record['pid']} "
        f"dt={record['fit_seconds']:.1f}s pareto0={len(record['front'])} "
        f"T={len(record['per_variable_fronts']['T'])} h={len(record['per_variable_fronts']['h'])}"
    )


if __name__ == "__main__":
    main()
