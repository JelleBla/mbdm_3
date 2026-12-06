"""
Experiment runners and policy helpers for the EV Stag Hunt model.

Top half: the functions you actually need for Assignment 3
  - policy_subsidy_factory, policy_infrastructure_boost_factory
  - run_timeseries_trial
  - phase_sweep_X0_vs_I0_df
  - collect_topology_comparison_trials

Bottom half: older ratio-sweep / fanchart / density helpers kept around for
backwards compatibility (you dont need these unless you want extra plots).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ev_core import (
    EVStagHuntModel,
    final_mean_adoption_vs_ratio,
    phase_sweep_X0_vs_I0,
    phase_sweep_X0_vs_ratio,
    run_simulation_trial,
    set_initial_adopters,
)
from ev_plotting import (
    plot_density,
    plot_fanchart,
    plot_intervention_comparison,
    plot_phase_plot,
    plot_phase_X0_vs_I0,
    plot_ratio_sweep,
    plot_spaghetti,
    plot_topology_comparison,
)


# ============================================================
# Part 1: Assignment 3 policy factories and experiment runners
# ============================================================

def policy_subsidy_factory(start: int, end: int, delta_a0: float = 0.3, delta_beta_I: float = 0.0) -> Callable:
    # returns a policy(model, step) closure that boosts a0/beta_I during [start, end)
    # and puts them back afterwards
    def policy(model, step):
        # record baseline params at step 0 so you can safely reuse the same policy across seeds
        if step == 0 or not hasattr(policy, "base_a0"):
            policy.base_a0 = model.a0
            policy.base_beta_I = model.beta_I

        if start <= step < end:
            model.a0 = policy.base_a0 + delta_a0
            model.beta_I = policy.base_beta_I + delta_beta_I
        else:
            model.a0 = policy.base_a0
            model.beta_I = policy.base_beta_I

    return policy


def policy_infrastructure_boost_factory(start: int, boost: float = 0.2, once: bool = True) -> Callable:
    # returns a policy(model, step) closure that adds `boost` to infrastructure at step `start`
    def policy(model, step):
        # reset the done flag at step 0 so reusing this policy across multiple trials still works
        if step == 0:
            policy.done = False
        if step < start:
            return
        if once:
            if not getattr(policy, "done", False):
                model.infrastructure = float(np.clip(model.infrastructure + boost, 0.0, 1.0))
                policy.done = True
        else:
            model.infrastructure = float(np.clip(model.infrastructure + boost, 0.0, 1.0))

    return policy


def run_timeseries_trial(
    T: int = 200,
    scenario_kwargs: Optional[Dict] = None,
    seed: Optional[int] = None,
    policy: Optional[Callable] = None,
    strategy_choice_func: str = "imitate",
    tau: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Run one simulation for T steps and return (X_trace, I_trace, model_df)."""
    scenario = {
        # either pass `ratio` (which computes a0 = ratio*b - beta_I*I0) or set `a0` directly
        "a0": 2.0,
        "ratio": None,
        "beta_I": 3.0,
        "b": 1.0,
        "g_I": 0.1,
        "I0": 0.05,
        "network_type": "random",
        "n_nodes": 100,
        "p": 0.05,
        "m": 2,
        "collect": True,
        "X0_frac": 0.0,
        "init_method": "random",
    }
    if scenario_kwargs:
        scenario.update(scenario_kwargs)

    a0_for_model = scenario["a0"]
    if scenario.get("ratio") is not None:
        a0_for_model = float(scenario["ratio"]) * float(scenario["b"]) - float(scenario["beta_I"]) * float(scenario["I0"])

    model = EVStagHuntModel(
        a0=a0_for_model,
        beta_I=scenario["beta_I"],
        b=scenario["b"],
        g_I=scenario["g_I"],
        I0=scenario["I0"],
        seed=seed,
        network_type=scenario["network_type"],
        n_nodes=scenario["n_nodes"],
        p=scenario["p"],
        m=scenario["m"],
        collect=True,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
    )

    if scenario.get("X0_frac", 0.0) > 0.0:
        set_initial_adopters(
            model,
            scenario["X0_frac"],
            method=scenario.get("init_method", "random"),
            seed=seed,
            high=scenario.get("high", True),
        )

    for t in range(T):
        if policy is not None:
            policy(model, t)
        model.step()

    df = model.datacollector.get_model_vars_dataframe().copy()
    return df["X"].to_numpy(), df["I"].to_numpy(), df


def phase_sweep_X0_vs_I0_df(
    X0_values: Optional[np.ndarray] = None,
    I0_values: Optional[np.ndarray] = None,
    scenario_kwargs: Optional[Dict] = None,
    T: int = 150,
    n_seeds: int = 10,
    strategy_choice_func: str = "imitate",
    tau: float = 1.0,
    max_workers: int | None = None,
    backend: str = "process",
) -> pd.DataFrame:
    """Part 1 helper: sweep (X0, I0) and return a DataFrame with ['X0', 'I0', 'X_final']."""
    if X0_values is None:
        X0_values = np.linspace(0.0, 1.0, 15)
    if I0_values is None:
        I0_values = np.linspace(0.0, 1.0, 15)

    scenario = {
        "a0": 1.0,
        "beta_I": 2.5,
        "b": 1.0,
        "g_I": 0.1,
        "network_type": "complete",
        "n_nodes": 200,
        "p": 0.03,
        "m": 3,
        "init_method": "random",
    }
    if scenario_kwargs:
        scenario.update(scenario_kwargs)

    X_final = phase_sweep_X0_vs_I0(
        X0_values=X0_values,
        I0_values=I0_values,
        a0=scenario["a0"],
        beta_I=scenario["beta_I"],
        b=scenario["b"],
        g_I=scenario["g_I"],
        T=T,
        network_type=scenario["network_type"],
        n_nodes=scenario["n_nodes"],
        p=scenario["p"],
        m=scenario["m"],
        n_seeds=n_seeds,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
        init_method=scenario["init_method"],
        max_workers=max_workers,
        backend=backend,
    )

    rows = []
    for i, I0 in enumerate(I0_values):
        for j, X0 in enumerate(X0_values):
            rows.append((float(X0), float(I0), float(X_final[i, j])))
    return pd.DataFrame(rows, columns=["X0", "I0", "X_final"])


def _row_for_delta_task(args: Dict) -> Tuple[np.ndarray, np.ndarray]:
    # worker that computes one row of the (end, delta_a0) subsidy heatmaps for a fixed delta_a0,
    # returning (mean final adoption, success rate) per end value
    # (the policy is built in here because closures cant be pickled for ProcessPoolExecutor)
    sc = args["scenario"]
    end_values = args["end_values"]

    row = np.empty(len(end_values), dtype=float)
    success_row = np.empty(len(end_values), dtype=float)
    for j, end in enumerate(end_values):
        finals: List[float] = []
        for s in range(args["n_seeds"]):
            # same seeds in every cell (and as Part 3), so cells only differ in the policy
            x_star = run_simulation_trial(
                X0_frac=sc["X0_frac"],
                a0=sc["a0"],
                beta_I=sc["beta_I"],
                b=sc["b"],
                g_I=sc["g_I"],
                I0=sc["I0"],
                T=args["T"],
                network_type=sc["network_type"],
                n_nodes=sc["n_nodes"],
                p=sc["p"],
                m=sc["m"],
                seed=args["seed_base"] + s,
                init_method=sc["init_method"],
                strategy_choice_func=args["strategy_choice_func"],
                policy=policy_subsidy_factory(start=0, end=int(end), delta_a0=args["delta_a0"]),
            )
            finals.append(x_star)
        row[j] = float(np.mean(finals))
        success_row[j] = float(np.mean(np.array(finals) > 0.5))  # same success criterion as Part 3
    return row, success_row


def subsidy_sweep_end_vs_delta_df(
    end_values: np.ndarray,
    delta_a0_values: np.ndarray,
    scenario_kwargs: Optional[Dict] = None,
    T: int = 150,
    n_seeds: int = 10,
    seed_base: int = 200,
    strategy_choice_func: str = "imitate",
    max_workers: int | None = None,
    backend: str = "process",
) -> pd.DataFrame:
    """Part 3 helper: sweep subsidy (end, delta_a0) with start = 0 and return a DataFrame with ['end', 'delta_a0', 'X_final', 'success_rate']."""
    scenario = {
        "a0": 1.0,
        "beta_I": 2.5,
        "b": 1.0,
        "g_I": 0.1,
        "I0": 0.30,
        "network_type": "BA",
        "n_nodes": 200,
        "p": 0.03,
        "m": 3,
        "X0_frac": 0.10,
        "init_method": "random",
    }
    if scenario_kwargs:
        scenario.update(scenario_kwargs)

    end_values = list(end_values)
    delta_a0_values = list(delta_a0_values)
    X_final = np.zeros((len(delta_a0_values), len(end_values)), dtype=float)
    success_rate = np.zeros((len(delta_a0_values), len(end_values)), dtype=float)

    tasks = [
        {
            "delta_a0": float(delta_a0),
            "end_values": end_values,
            "scenario": scenario,
            "T": T,
            "n_seeds": n_seeds,
            "seed_base": seed_base,
            "strategy_choice_func": strategy_choice_func,
        }
        for delta_a0 in delta_a0_values
    ]

    if max_workers is None:
        max_workers = os.cpu_count() or 1

    if max_workers > 1:
        Executor = ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor
        with Executor(max_workers=max_workers) as ex:
            futures = [ex.submit(_row_for_delta_task, args) for args in tasks]
            for i, fut in enumerate(futures):
                X_final[i, :], success_rate[i, :] = fut.result()
    else:
        for i, args in enumerate(tasks):
            X_final[i, :], success_rate[i, :] = _row_for_delta_task(args)

    rows = []
    for i, delta_a0 in enumerate(delta_a0_values):
        for j, end in enumerate(end_values):
            rows.append((int(end), float(delta_a0), float(X_final[i, j]), float(success_rate[i, j])))
    return pd.DataFrame(rows, columns=["end", "delta_a0", "X_final", "success_rate"])


def collect_topology_comparison_trials(
    X0_frac: float = 0.20,
    I0: float = 0.20,
    n_trials: int = 15,
    T: int = 150,
    n_nodes: int = 200,
    p: float = 0.03,
    m: int = 3,
    seed_base: int = 42,
    a0: float = 1.0,
    beta_I: float = 2.5,
    b: float = 1.0,
    g_I: float = 0.1,
    strategy_choice_func: str = "imitate",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], pd.DataFrame, pd.DataFrame]:
    """Part 2 helper: run paired ER and BA ensembles from the same (X0_frac, I0)."""
    base = {
        "a0": a0,
        "beta_I": beta_I,
        "b": b,
        "g_I": g_I,
        "I0": I0,
        "n_nodes": n_nodes,
        "X0_frac": X0_frac,
        "init_method": "random",
    }
    er_scenario = {**base, "network_type": "random", "p": p}
    ba_scenario = {**base, "network_type": "BA", "m": m}

    # run the same seeds on both networks so the comparison is fair
    er_X, er_I, ba_X, ba_I = [], [], [], []
    for i in range(n_trials):
        seed = seed_base + i
        x_er, i_er, _ = run_timeseries_trial(T=T, scenario_kwargs=er_scenario, seed=seed, strategy_choice_func=strategy_choice_func)
        x_ba, i_ba, _ = run_timeseries_trial(T=T, scenario_kwargs=ba_scenario, seed=seed, strategy_choice_func=strategy_choice_func)
        er_X.append(x_er)
        er_I.append(i_er)
        ba_X.append(x_ba)
        ba_I.append(i_ba)

    def summarize(X_list: List[np.ndarray]) -> pd.DataFrame:
        mat = np.vstack(X_list)
        return pd.DataFrame({
            "X_mean": mat.mean(axis=0),
            "X_std": mat.std(axis=0),
            "X_med": np.median(mat, axis=0),
            "X_q10": np.quantile(mat, 0.10, axis=0),
            "X_q90": np.quantile(mat, 0.90, axis=0),
        })

    return er_X, er_I, ba_X, ba_I, summarize(er_X), summarize(ba_X)


# ============================================================
# Part 2: Extra / legacy helpers (kept for backwards compatibility)
# ============================================================

def _timeseries_trial_worker(args_dict: Dict) -> Tuple[np.ndarray, np.ndarray]:
    # worker for parallel runs - rebuilds policy closures inside the child process
    policy_spec = args_dict.get("policy", None)
    policy = None
    if isinstance(policy_spec, dict):
        ptype = policy_spec.get("type")
        if ptype == "subsidy":
            policy = policy_subsidy_factory(**policy_spec["params"])
        elif ptype == "infrastructure":
            policy = policy_infrastructure_boost_factory(**policy_spec["params"])

    X, I, _df = run_timeseries_trial(
        T=args_dict["T"],
        scenario_kwargs=args_dict.get("scenario_kwargs", {}),
        seed=args_dict.get("seed", None),
        policy=policy,
        strategy_choice_func=args_dict.get("strategy_choice_func", "imitate"),
        tau=args_dict.get("tau", 1.0),
    )
    return X, I


def collect_intervention_trials(
    n_trials: int = 10,
    T: int = 200,
    scenario_kwargs: Optional[Dict] = None,
    subsidy_params: Optional[Dict] = None,
    max_workers: int = 1,
    seed_base: int = 42,
    strategy_choice_func: str = "imitate",
    tau: float = 1.0,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], pd.DataFrame, pd.DataFrame]:
    # runs n_trials of baseline and subsidy in parallel (or sequentially if max_workers=1)
    scenario = scenario_kwargs or {}
    subsidy = subsidy_params or {"start": 30, "end": 80, "delta_a0": 0.3, "delta_beta_I": 0.0}

    baseline_args = [
        {"T": T, "scenario_kwargs": scenario, "seed": seed_base + i, "policy": None, "strategy_choice_func": strategy_choice_func, "tau": tau}
        for i in range(n_trials)
    ]
    subsidy_args = [
        {"T": T, "scenario_kwargs": scenario, "seed": seed_base + i, "policy": {"type": "subsidy", "params": subsidy}, "strategy_choice_func": strategy_choice_func, "tau": tau}
        for i in range(n_trials)
    ]

    baseline_X, baseline_I = [], []
    subsidy_X, subsidy_I = [], []

    # collect futures in submission order so X and I stay paired with the same seed
    Executor = ThreadPoolExecutor if max_workers == 1 else ProcessPoolExecutor
    with Executor(max_workers=max_workers) as ex:
        baseline_futs = [ex.submit(_timeseries_trial_worker, args) for args in baseline_args]
        subsidy_futs = [ex.submit(_timeseries_trial_worker, args) for args in subsidy_args]
        for fut in baseline_futs:
            X, I = fut.result()
            baseline_X.append(X)
            baseline_I.append(I)
        for fut in subsidy_futs:
            X, I = fut.result()
            subsidy_X.append(X)
            subsidy_I.append(I)

    def summarize(X_list: List[np.ndarray]) -> pd.DataFrame:
        mat = np.vstack(X_list)
        return pd.DataFrame({
            "X_mean": mat.mean(axis=0),
            "X_med": np.median(mat, axis=0),
            "X_q10": np.quantile(mat, 0.10, axis=0),
            "X_q25": np.quantile(mat, 0.25, axis=0),
            "X_q75": np.quantile(mat, 0.75, axis=0),
            "X_q90": np.quantile(mat, 0.90, axis=0),
        })

    return baseline_X, baseline_I, subsidy_X, subsidy_I, summarize(baseline_X), summarize(subsidy_X)


def traces_to_long_df(baseline_X: List[np.ndarray], subsidy_X: List[np.ndarray]) -> pd.DataFrame:
    # convert trajectory lists to a tidy DataFrame with columns ['group', 'trial', 'time', 'X']
    rows = []
    for trial, X in enumerate(baseline_X):
        for t, x in enumerate(X):
            rows.append(("baseline", trial, t, float(x)))
    for trial, X in enumerate(subsidy_X):
        for t, x in enumerate(X):
            rows.append(("subsidy", trial, t, float(x)))
    return pd.DataFrame(rows, columns=["group", "trial", "time", "X"])


def ratio_sweep_df(
    X0_frac: float = 0.40,
    ratio_values: Optional[np.ndarray] = None,
    scenario_kwargs: Optional[Dict] = None,
    T: int = 250,
    batch_size: int = 16,
    init_noise_I: float = 0.04,
    strategy_choice_func: str = "logit",
    tau: float = 1.0,
) -> pd.DataFrame:
    scenario = {
        "beta_I": 2.0,
        "b": 1.0,
        "g_I": 0.05,
        "I0": 0.05,
        "network_type": "BA",
        "n_nodes": 120,
        "p": 0.05,
        "m": 2,
    }
    if scenario_kwargs:
        scenario.update(scenario_kwargs)
    if ratio_values is None:
        ratio_values = np.linspace(0.8, 3.5, 41)

    X_means = final_mean_adoption_vs_ratio(
        X0_frac,
        ratio_values,
        I0=scenario["I0"],
        beta_I=scenario["beta_I"],
        b=scenario["b"],
        g_I=scenario["g_I"],
        T=T,
        network_type=scenario["network_type"],
        n_nodes=scenario["n_nodes"],
        p=scenario["p"],
        m=scenario["m"],
        batch_size=batch_size,
        init_noise_I=init_noise_I,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
    )
    return pd.DataFrame({"ratio": ratio_values, "X_mean": X_means})


def phase_sweep_df(
    max_workers: int | None = None,
    backend: str = "process",
    X0_values: Optional[np.ndarray] = None,
    ratio_values: Optional[np.ndarray] = None,
    scenario_kwargs: Optional[Dict] = None,
    batch_size: int = 16,
    init_noise_I: float = 0.04,
    T: int = 250,
    strategy_choice_func: str = "logit",
    tau: float = 1.0,
) -> pd.DataFrame:
    if X0_values is None:
        X0_values = np.linspace(0.0, 1.0, 21)
    if ratio_values is None:
        ratio_values = np.linspace(0.8, 3.5, 41)

    scenario = {
        "I0": 0.05,
        "beta_I": 2.0,
        "b": 1.0,
        "g_I": 0.05,
        "network_type": "BA",
        "n_nodes": 120,
        "p": 0.05,
        "m": 2,
    }
    if scenario_kwargs:
        scenario.update(scenario_kwargs)

    X_final = phase_sweep_X0_vs_ratio(
        X0_values,
        ratio_values,
        I0=scenario["I0"],
        beta_I=scenario["beta_I"],
        b=scenario["b"],
        g_I=scenario["g_I"],
        T=T,
        network_type=scenario["network_type"],
        n_nodes=scenario["n_nodes"],
        p=scenario["p"],
        m=scenario["m"],
        batch_size=batch_size,
        init_noise_I=init_noise_I,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
        max_workers=max_workers or 1,
        backend=backend,
    )

    rows = []
    for i, X0 in enumerate(X0_values):
        for j, ratio in enumerate(ratio_values):
            rows.append((float(X0), float(ratio), float(X_final[j, i])))
    return pd.DataFrame(rows, columns=["X0", "ratio", "X_final"])


# legacy plot wrappers (delegate to ev_plotting so we dont duplicate all the matplotlib code)

def plot_intervention_fanchart(
    baseline_X: List[np.ndarray],
    subsidy_X: List[np.ndarray],
    out_path: Optional[str] = None,
) -> str:
    if out_path is None:
        out_path = os.path.join(os.getcwd(), "ev_intervention_fanchart.png")
    return plot_fanchart(traces_to_long_df(baseline_X, subsidy_X), out_path=out_path)


def plot_spaghetti_traces(
    baseline_X: List[np.ndarray],
    subsidy_X: List[np.ndarray],
    *,
    max_traces: int = 100,
    alpha: float = 0.15,
    out_path: Optional[str] = None,
) -> str:
    if out_path is None:
        out_path = os.path.join(os.getcwd(), "ev_spaghetti.png")
    return plot_spaghetti(traces_to_long_df(baseline_X, subsidy_X), max_traces=max_traces, alpha=alpha, out_path=out_path)


def plot_time_evolving_density(
    baseline_X: List[np.ndarray],
    subsidy_X: List[np.ndarray],
    *,
    x_bins: int = 50,
    time_bins: Optional[int] = None,
    out_path: Optional[str] = None,
) -> str:
    if not baseline_X or not subsidy_X:
        raise ValueError("Need non-empty baseline and subsidy trajectories")
    if out_path is None:
        out_path = os.path.join(os.getcwd(), "ev_density.png")
    return plot_density(traces_to_long_df(baseline_X, subsidy_X), x_bins=x_bins, time_bins=time_bins, out_path=out_path)


def run_ratio_sweep_plot(
    X0_frac: float = 0.40,
    ratio_values: Optional[np.ndarray] = None,
    scenario_kwargs: Optional[Dict] = None,
    T: int = 250,
    batch_size: int = 16,
    init_noise_I: float = 0.04,
    strategy_choice_func: str = "logit",
    tau: float = 1.0,
    out_path: Optional[str] = None,
) -> str:
    sweep_df = ratio_sweep_df(
        X0_frac=X0_frac,
        ratio_values=ratio_values,
        scenario_kwargs=scenario_kwargs,
        T=T,
        batch_size=batch_size,
        init_noise_I=init_noise_I,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
    )
    if out_path is None:
        out_path = os.path.join(os.getcwd(), "ev_ratio_sweep.png")
    return plot_ratio_sweep(sweep_df, out_path=out_path)


def run_phase_plot_X0_vs_ratio_network(
    max_workers: int | None = None,
    backend: str = "process",
    X0_values: Optional[np.ndarray] = None,
    ratio_values: Optional[np.ndarray] = None,
    scenario_kwargs: Optional[Dict] = None,
    batch_size: int = 16,
    init_noise_I: float = 0.04,
    T: int = 250,
    strategy_choice_func: str = "logit",
    tau: float = 1.0,
    out_path: Optional[str] = None,
):
    df = phase_sweep_df(
        max_workers=max_workers,
        backend=backend,
        X0_values=X0_values,
        ratio_values=ratio_values,
        scenario_kwargs=scenario_kwargs,
        batch_size=batch_size,
        init_noise_I=init_noise_I,
        T=T,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
    )
    if out_path is None:
        out_path = os.path.join(os.getcwd(), "ev_phase_plot.png")
    return plot_phase_plot(df, out_path=out_path)


def run_intervention_example(
    n_trials: int = 10,
    T: int = 200,
    scenario_kwargs: Optional[Dict] = None,
    subsidy_params: Optional[Dict] = None,
    max_workers: int = 1,
    seed_base: int = 42,
    strategy_choice_func: str = "imitate",
    tau: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    baseline_X, baseline_I, subsidy_X, subsidy_I, baseline_df, subsidy_df = collect_intervention_trials(
        n_trials=n_trials,
        T=T,
        scenario_kwargs=scenario_kwargs,
        subsidy_params=subsidy_params,
        max_workers=max_workers,
        seed_base=seed_base,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
    )
    traces_df = traces_to_long_df(baseline_X, subsidy_X)
    img_path = plot_fanchart(traces_df)
    return baseline_df, subsidy_df, img_path


def main():
    # quick demo of the older ratio/density/fanchart helpers (for Assignment 3, run example_solution.py instead)
    n_trials = 30
    T = 200
    scenario = dict(
        ratio=2.3,
        beta_I=2.0,
        b=1.0,
        g_I=0.10,
        I0=0.05,
        network_type="BA",
        n_nodes=300,
        m=2,
        collect=True,
        X0_frac=0.40,
        init_method="random",
        p=0.05,
    )
    subsidy = dict(start=10, end=60, delta_a0=0.4, delta_beta_I=0.0)

    baseline_df, subsidy_df, img_path = run_intervention_example(
        n_trials=n_trials,
        T=T,
        scenario_kwargs=scenario,
        subsidy_params=subsidy,
        max_workers=1,
        seed_base=100,
        strategy_choice_func="imitate",
        tau=1.0,
    )
    print("Saved fanchart:", img_path)
    print("Baseline final X_mean:", float(baseline_df["X_mean"].iloc[-1]))
    print("Subsidy  final X_mean:", float(subsidy_df["X_mean"].iloc[-1]))

    phase_df = phase_sweep_df(
        max_workers=1,
        backend="thread",
        X0_values=np.linspace(0.0, 1.0, 21),
        ratio_values=np.linspace(0.8, 3.5, 31),
        batch_size=8,
        T=200,
        strategy_choice_func="logit",
        tau=1.0,
    )
    print("Saved phase plot:", plot_phase_plot(phase_df))

    baseline_X, _, subsidy_X, _, _, _ = collect_intervention_trials(
        n_trials=100,
        T=200,
        scenario_kwargs=scenario,
        subsidy_params=subsidy,
        max_workers=1,
        seed_base=100,
        strategy_choice_func="imitate",
        tau=1.0,
    )
    traces_df = traces_to_long_df(baseline_X, subsidy_X)
    print("Saved spaghetti plot:", plot_spaghetti(traces_df, max_traces=100, alpha=0.15))
    print("Saved density plot:", plot_density(traces_df, x_bins=50, time_bins=200))

    sweep_df = ratio_sweep_df(
        X0_frac=scenario.get("X0_frac", 0.40),
        ratio_values=np.linspace(0.8, 3.5, 31),
        scenario_kwargs=scenario,
        T=200,
        batch_size=8,
        strategy_choice_func="logit",
        tau=1.0,
    )
    print("Saved ratio sweep plot:", plot_ratio_sweep(sweep_df))


if __name__ == "__main__":
    main()
