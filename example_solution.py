"""
Assignment 3 starter script - EV adoption, coordination and policy intervention.
Model-Based Decision Making (2026), University of Amsterdam.

Look for the # TODO comments below to adjust parameters, compute your metrics,
and define your two competing policies. Run with: python example_solution.py
"""

import os
import sys
import numpy as np

# make sure local imports work even if you run this script from another folder
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from ev_experiments import (
    collect_topology_comparison_trials,
    phase_sweep_X0_vs_I0_df,
    policy_infrastructure_boost_factory,
    policy_subsidy_factory,
    run_timeseries_trial,
)
from ev_plotting import (
    plot_intervention_comparison,
    plot_phase_X0_vs_I0,
    plot_topology_comparison,
)


def run_part1_baseline():
    # Part 1: 2D parameter sweep on the complete network K_200 to map the tipping boundary
    print("\n--- Part 1: Baseline tipping landscape (2D sweep) ---")

    # TODO: adjust grid size if you want a finer heatmap (15x15 is a good starting point)
    n_grid = 15
    X0_values = np.linspace(0.0, 1.0, n_grid)
    I0_values = np.linspace(0.0, 1.0, n_grid)
    network_types = ["complete", "ER", "BA"]


    for network_type in network_types:
        # baseline params from the assignment pdf (complete graph K_200, degree-normalised payoffs)
        scenario_kwargs = {
            "a0": 1.0,
            "beta_I": 2.5,
            "b": 1.0,
            "g_I": 0.1,
            "network_type": network_type,
            "n_nodes": 200,
            "init_method": "random",
        }

        T = 150
        n_seeds = 15  # justify your number of seeds in the report

        print(f"Sweeping {n_grid}x{n_grid} grid over (X0, I0) on K_200 ({n_seeds} seeds per cell)...")
        phase_df = phase_sweep_X0_vs_I0_df(
            X0_values=X0_values,
            I0_values=I0_values,
            scenario_kwargs=scenario_kwargs,
            T=T,
            n_seeds=n_seeds,
            strategy_choice_func="imitate",
            max_workers=None,
            backend="process",
        )

        out_path = os.path.join(script_dir, "plots", f"figure1_phase_heatmap{n_grid}_{network_type}.png")
        plot_phase_X0_vs_I0(phase_df, out_path=out_path)
        print("saved figure 1 to", out_path)

    # TODO: compare the empirical boundary in figure 1 against the analytic
    # threshold X*(I) = b / (a0 + beta_I * I) from the assignment description
    pivot = phase_df.pivot(index="I0", columns="X0", values="X_final")
    print("\nSample of mean final adoption X*(X0, I0):")
    print(pivot.iloc[::3, ::3].round(2))

    print("\nAnalytic mean-field threshold X*(I) = b / (a0 + beta_I * I):")
    for I_val in [0.0, 0.25, 0.50, 0.75, 1.0]:
        a_I = 1.0 + 2.5 * I_val
        print(f"  I = {I_val:.2f}: a(I) = {a_I:.3f} -> X* = {1.0 / a_I:.3f}")

    return phase_df


def run_part2_network_comparison(phase_df=None):
    # Part 2: compare ER (p=0.03) and BA (m=3) networks near the tipping boundary
    print("\n--- Part 2: Network structure comparison (ER vs BA) ---")

    # TODO: pick (X0_crit, I0_crit) near the tipping boundary from Part 1 so you see
    # stochastic divergence between runs (note sparse networks can tip lower than K_200)
    X0_crit = 0.25
    I0_crit = 0.50
    n_trials = 50
    T = 150

    print(f"Running {n_trials} trials on ER and BA at (X0={X0_crit}, I0={I0_crit})...")
    er_X, er_I, ba_X, ba_I, er_summary, ba_summary = collect_topology_comparison_trials(
        X0_frac=X0_crit,
        I0=I0_crit,
        n_trials=n_trials,
        T=T,
        n_nodes=200,
        p=0.03,  # gives <k> ~ 6 for N=200
        m=3,     # gives <k> ~ 6 for BA
        seed_base=100,
        a0=1.0,
        beta_I=2.5,
        b=1.0,
        g_I=0.1,
        strategy_choice_func="imitate",
    )

    out_path = os.path.join(script_dir, "plots", "figure2_topology_comparison.png")
    plot_topology_comparison(er_X, er_I, ba_X, ba_I, out_path=out_path)
    print("saved figure 2 to", out_path)

    # TODO: compute and report the comparison metrics you want (eg success rate, settling time)
    er_finals = np.array([x[-1] for x in er_X])
    ba_finals = np.array([x[-1] for x in ba_X])
    er_success = np.mean(er_finals > 0.5) * 100
    ba_success = np.mean(ba_finals > 0.5) * 100
    er_mean_adoption = np.mean(er_finals)
    ba_mean_adoption = np.mean(ba_finals)

    def compute_settling_time(x_series, threshold=0.02, window=10):
        # first step where the curve stays within `threshold` of its final value
        final_val = x_series[-1]
        for t in range(len(x_series) - window):
            if np.all(np.abs(x_series[t:] - final_val) < threshold):
                return t
        return len(x_series)

    er_settle = [compute_settling_time(x) for x in er_X]
    ba_settle = [compute_settling_time(x) for x in ba_X]

    print(f"  ER success = {er_success:.1f}%, median settle = {np.median(er_settle):.1f} steps, mean adoption = {er_mean_adoption:.2f}")
    print(f"  BA success = {ba_success:.1f}%, median settle = {np.median(ba_settle):.1f} steps, mean adoption = {ba_mean_adoption:.2f}")

    return er_X, er_I, ba_X, ba_I


def run_part3_policy_evaluation():
    # Part 3: design and compare two competing policies against an unforced baseline
    print("\n--- Part 3: Policy intervention design ---")

    # TODO: make sure (X0_subcrit, I0_subcrit) sits just below tipping so the
    # unforced baseline stays locked in low adoption
    X0_subcrit = 0.10
    I0_subcrit = 0.30
    n_trials = 20
    T = 150
    seed_base = 200

    scenario = { 
        "a0": 1.0,
        "beta_I": 2.5,
        "b": 1.0,
        "g_I": 0.1,
        "I0": I0_subcrit,
        "network_type": "BA",
        "n_nodes": 200,
        "m": 3,
        "X0_frac": X0_subcrit,
        "init_method": "random",
    }

    print(f"Running {n_trials} seeds on BA at (X0={X0_subcrit}, I0={I0_subcrit})...")

    # 1. unforced baseline (no policy)
    baseline_X = []
    for i in range(n_trials):
        x, _, _ = run_timeseries_trial(
            T=T,
            scenario_kwargs=scenario,
            seed=seed_base + i,
            strategy_choice_func="imitate",
        )
        baseline_X.append(x)

    # 2. TODO: define policy_1 using one of the policy factories, eg:
    #   policy_1 = policy_subsidy_factory(start=0, end=30, delta_a0=0.60)
    #   policy_1 = policy_infrastructure_boost_factory(start=10, boost=0.30, once=True)
    policy_1 = policy_subsidy_factory(start=0, end=30, delta_a0=0.60)

    policy_1_X = []
    if policy_1 is not None:
        print("Running policy 1...")
        for i in range(n_trials):
            x, _, _ = run_timeseries_trial(
                T=T,
                scenario_kwargs=scenario,
                seed=seed_base + i,
                policy=policy_1,
                strategy_choice_func="imitate",
            )
            policy_1_X.append(x)
    else:
        print("TODO: define policy_1 in run_part3_policy_evaluation()")

    # 3. TODO: define a competing policy_2 (different timing, duration or mechanism), eg:
    #   policy_2 = policy_subsidy_factory(start=30, end=60, delta_a0=0.60)
    policy_2 = policy_subsidy_factory(start=0, end=15, delta_a0=0.60)

    policy_2_X = []
    if policy_2 is not None:
        print("Running policy 2...")
        for i in range(n_trials):
            x, _, _ = run_timeseries_trial(
                T=T,
                scenario_kwargs=scenario,
                seed=seed_base + i,
                policy=policy_2,
                strategy_choice_func="imitate",
            )
            policy_2_X.append(x)
    else:
        print("TODO: define policy_2 in run_part3_policy_evaluation()")

    # 4. plot figure 3 and print summary metrics
    if policy_1_X:
        out_path = os.path.join(script_dir, "plots", "figure3_policy_evaluation.png")
        plot_intervention_comparison(
            baseline_X=baseline_X,
            intervention_X=policy_1_X,
            policy_label="Policy 1 Intervention",
            timing_window=(0, 30),
            out_path=out_path,
            title="Figure 3: Policy Intervention vs. Unforced Baseline (BA Network)",
        )
        print("saved figure 3 to", out_path)

        b_finals = np.array([x[-1] for x in baseline_X])
        p1_finals = np.array([x[-1] for x in policy_1_X])
        print(f"  Baseline: mean final = {b_finals.mean():.3f}, success = {np.mean(b_finals > 0.5)*100:.0f}%")
        print(f"  Policy 1: mean final = {p1_finals.mean():.3f}, success = {np.mean(p1_finals > 0.5)*100:.0f}%")
        if policy_2_X:
            p2_finals = np.array([x[-1] for x in policy_2_X])
            print(f"  Policy 2: mean final = {p2_finals.mean():.3f}, success = {np.mean(p2_finals > 0.5)*100:.0f}%")
    else:
        print("Define policy_1 (and policy_2) to generate figure 3 and see policy metrics.")


def main():
    os.makedirs(os.path.join(script_dir, "plots"), exist_ok=True)
    print("Assignment 3 starter script (Model-Based Decision Making 2026)")

    phase_df = run_part1_baseline()
    run_part2_network_comparison(phase_df)
    run_part3_policy_evaluation()

    print("\nDone - figures saved in plots/")


if __name__ == "__main__":
    main()
