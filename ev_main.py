"""
Assignment 3 starter script - EV adoption, coordination and policy intervention.
Model-Based Decision Making (2026), University of Amsterdam.

All settings are in the block below: the first part is fixed by the assignment, the second part
holds the choices we are free to make (justify them in the report). Look for the # TODO comments
to adjust them. Run with: python ev_main.py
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
    subsidy_sweep_end_vs_delta_df,
)
from ev_plotting import (
    plot_infrastructure_policy,
    plot_intervention_comparison,
    plot_phase_X0_vs_I0,
    plot_phase_X0_vs_I0_networks,
    plot_subsidy_policy,
    plot_topology_comparison,
)


# ============================================================
# Settings
# ============================================================

# --- fixed by the assignment ---
N_NODES = 200             # number of agents N
T = 150                   # time steps per run
A0 = 1.0                  # base payoff of adopting an EV a0
B = 1.0                   # payoff of staying with the default (ICE) b
BETA_I = 2.5              # infrastructure feedback strength beta_I
G_I = 0.1                 # infrastructure growth rate g_I
STRATEGY = "imitate"      # strategy update rule
INIT_METHOD = "random"    # initial adopters are placed at random
ER_P = 0.03               # Erdos-Renyi edge probability (<k> ~ 6 for N = 200)
BA_M = 3                  # Barabasi-Albert edges per new node (<k> ~ 6)

# --- free choices ---
# part 1, baseline tipping landscape on the complete network (plus ER and BA for comparison)
N_GRID = 30               # (X0, I0) grid of N_GRID x N_GRID cells
N_SEEDS_PART1 = 50      # seeds per cell on ER and BA (the complete network needs only 1)

# part 2, (X0, I0) near the tipping boundary from part 1 so you see stochastic divergence between runs 
X0_CRIT = 0.25
I0_CRIT = 0.50
N_TRIALS_PART2 = 50
SEED_BASE_PART2 = 100

# part 3, network and sub-critical starting point (X0, I0) where the unforced baseline stays
# locked in low adoption; used by the subsidy grid search and every figure 3
NETWORK_PART3 = "BA"      
X0_PART3 = 0.125
I0_PART3 = 0.125
N_SEEDS_PART3 = 50        # runs per policy and per grid search cell (same seeds, so a grid cell reproduces part 3)
SEED_BASE_PART3 = 200

# policy 1, subsidy of size SUBSIDY_DELTA_A0 from t = 0 to SUBSIDY_END
SUBSIDY_END = 2
SUBSIDY_DELTA_A0 = 2.75
SUBSIDY_END_VALUES = np.arange(0, 11, 1)              # grid search end times
SUBSIDY_DELTA_A0_VALUES = np.linspace(0.0, 5.0, 21)   # grid search subsidy sizes
MIN_VALUES = {"X_final": 0.5, "success_rate": 0.5}    # value a subsidy must reach to count as successful

# policy 2, one-time infrastructure shock of size SHOCK_BOOST, run once for each time in SHOCK_TIMES
SHOCK_BOOST = 0.70
SHOCK_TIMES = [0, 5]

NETWORK_NAMES = {
    "complete": "Complete Network",
    "ER": f"Erdos-Renyi (p = {ER_P:g})",
    "BA": f"Barabasi-Albert (m = {BA_M})",
}


def make_scenario(network_type, **extra):
    # model parameters fixed by the assignment, plus the network and any extra settings (eg X0_frac, I0)
    scenario = {
        "a0": A0,
        "beta_I": BETA_I,
        "b": B,
        "g_I": G_I,
        "network_type": network_type,
        "n_nodes": N_NODES,
        "p": ER_P,
        "m": BA_M,
        "init_method": INIT_METHOD,
    }
    scenario.update(extra)
    return scenario


def run_part1_baseline():
    # Part 1: 2D parameter sweep on the complete network K_200 to map the tipping boundary
    print("\n--- Part 1: Baseline tipping landscape (2D sweep) ---")

    # adjust grid size (N_GRID) if you want a finer heatmap (15x15 is a good starting point)
    X0_values = np.linspace(0.0, 1.0, N_GRID)
    I0_values = np.linspace(0.0, 1.0, N_GRID)
    phase_dfs = {}  # complete, ER and BA heatmaps go together in one figure
    seeds_per_cell = {}  # seeds used per network, shown in the panel titles

    # network_type must be lowercase "complete": ev_core treats any unknown name as an ER graph
    for network_type in ["complete", "ER", "BA"]:
        # baseline params from the assignment pdf (complete graph K_200, degree-normalised payoffs)
        scenario_kwargs = make_scenario(network_type)

        n_seeds = N_SEEDS_PART1  # justify your number of seeds in the report

        # on the complete graph with deterministic imitation all nodes are equivalent, so every seed
        # gives the same result and one run per cell is enough; the sparse networks need n_seeds
        if network_type == "complete":
            n_seeds = 1
        seeds_per_cell[network_type] = n_seeds

        print(f"Sweeping {N_GRID}x{N_GRID} grid over (X0, I0) on {network_type} ({n_seeds} seeds per cell)...")
        phase_dfs[network_type] = phase_sweep_X0_vs_I0_df(
            X0_values=X0_values,
            I0_values=I0_values,
            scenario_kwargs=scenario_kwargs,
            T=T,
            n_seeds=n_seeds,
            strategy_choice_func=STRATEGY,
            max_workers=None,
            backend="process",
        )

    out_path = os.path.join(script_dir, "plots", f"figure1_phase_heatmap{N_GRID}_complete.png")
    plot_phase_X0_vs_I0(
        phase_dfs["complete"],
        out_path=out_path,
        title="Figure 1: Baseline Tipping Landscape ($X^*$ over $X_0, I_0$)\n1 Seed per Cell",
    )
    print("saved figure 1 to", out_path)

    # complete network on the top row, ER and BA below it, each panel titled with its seeds per cell
    out_path = os.path.join(script_dir, "plots", f"figure1_phase_heatmap{N_GRID}_Complete_ER_BA.png")
    panels = {}
    for net in ["complete", "ER", "BA"]:
        n = seeds_per_cell[net]
        panels[f"{NETWORK_NAMES[net]}\n{n} Seed{'' if n == 1 else 's'} per Cell"] = phase_dfs[net]
    plot_phase_X0_vs_I0_networks(
        panels,
        out_path=out_path,
        title="Figure 1: Tipping Landscape on Networks (Mean $X^*$ over $X_0, I_0$)",
    )
    print("saved figure 1 (complete, ER and BA) to", out_path)

    # part 3 network heatmap with the starting point of the policy runs marked
    out_path = os.path.join(script_dir, "plots", f"figure3_starting_point_{NETWORK_PART3}.png")
    plot_phase_X0_vs_I0(
        phase_dfs[NETWORK_PART3],
        out_path=out_path,
        title=f"Figure 3: Policy Starting Point ({NETWORK_PART3} Network)\n{N_SEEDS_PART1} Seeds per Cell",
        contour_label="Mean X* = 0.5",
        cbar_label="Mean Final Adoption Fraction $X^*$",
        point=(X0_PART3, I0_PART3, f"Part 3 start ($X_0$ = {X0_PART3:g}, $I_0$ = {I0_PART3:g})"),
    )
    print("saved figure 3 (starting point) to", out_path)

    # compare the empirical boundary in figure 1 against the analytic
    # threshold X*(I) = b / (a0 + beta_I * I) from the assignment description
    pivot = phase_dfs["complete"].pivot(index="I0", columns="X0", values="X_final")
    print("\nSample of final adoption X*(X0, I0) on the complete network:")
    print(pivot.iloc[::3, ::3].round(2))

    print("\nAnalytic mean-field threshold X*(I) = b / (a0 + beta_I * I):")
    for I_val in [0.0, 0.25, 0.50, 0.75, 1.0]:
        a_I = A0 + BETA_I * I_val
        print(f"  I = {I_val:.2f}: a(I) = {a_I:.3f} -> X* = {B / a_I:.3f}")

    return phase_dfs


def run_part2_network_comparison():
    # Part 2: compare ER (p=0.03) and BA (m=3) networks near the tipping boundary
    print("\n--- Part 2: Network structure comparison (ER vs BA) ---")

    # pick (X0_CRIT, I0_CRIT) near the tipping boundary from Part 1 so you see
    # stochastic divergence between runs (note sparse networks can tip lower than K_200)
    print(f"Running {N_TRIALS_PART2} trials on ER and BA at (X0={X0_CRIT}, I0={I0_CRIT})...")
    er_X, er_I, ba_X, ba_I, er_summary, ba_summary = collect_topology_comparison_trials(
        X0_frac=X0_CRIT,
        I0=I0_CRIT,
        n_trials=N_TRIALS_PART2,
        T=T,
        n_nodes=N_NODES,
        p=ER_P,  # gives <k> ~ 6 for N=200
        m=BA_M,  # gives <k> ~ 6 for BA
        seed_base=SEED_BASE_PART2,
        a0=A0,
        beta_I=BETA_I,
        b=B,
        g_I=G_I,
        strategy_choice_func=STRATEGY,
    )

    def compute_settling_time(x_series, threshold=0.02, window=10):
        # first step where the curve stays within `threshold` of its final value
        final_val = x_series[-1]
        for t in range(len(x_series) - window):
            if np.all(np.abs(x_series[t:] - final_val) < threshold):
                return t
        return len(x_series)

    # settle times are computed before plotting, figure 2 lists their mean +- std over all runs and over the
    # successful runs of each network
    er_settle = [compute_settling_time(x) for x in er_X]
    ba_settle = [compute_settling_time(x) for x in ba_X]

    out_path = os.path.join(script_dir, "plots", "figure2_topology_comparison.png")
    plot_topology_comparison(
        er_X, er_I, ba_X, ba_I,
        out_path=out_path,
        title=f"Figure 2: Network Structure Comparison (ER vs. BA near Tipping)\n{N_TRIALS_PART2} Seeds per Network",
        er_settle=er_settle,
        ba_settle=ba_settle,
    )
    print("saved figure 2 to", out_path)

    # TODO: compute and report the comparison metrics you want (eg success rate, settling time)
    er_finals = np.array([x[-1] for x in er_X])
    ba_finals = np.array([x[-1] for x in ba_X])
    er_success = np.mean(er_finals > 0.5) * 100
    ba_success = np.mean(ba_finals > 0.5) * 100
    er_mean_adoption = np.mean(er_finals)
    ba_mean_adoption = np.mean(ba_finals)

    print(f"  ER success = {er_success:.1f}%, median settle = {np.median(er_settle):.1f} steps, mean adoption = {er_mean_adoption:.2f}")
    print(f"  BA success = {ba_success:.1f}%, median settle = {np.median(ba_settle):.1f} steps, mean adoption = {ba_mean_adoption:.2f}")

    return er_X, er_I, ba_X, ba_I


def run_subsidy_grid_search():
    # Part 3 grid search over the subsidy (policy 1) end time and size delta_a0,
    # with the start time fixed at 0
    print("\n--- Part 3: Subsidy grid search (end time x delta_a0) ---")

    # same sub-critical scenario as run_part3_policy_evaluation
    scenario_kwargs = make_scenario(NETWORK_PART3, X0_frac=X0_PART3, I0=I0_PART3)

    print(f"Sweeping {len(SUBSIDY_END_VALUES)}x{len(SUBSIDY_DELTA_A0_VALUES)} grid over (end, delta_a0) "
          f"on {NETWORK_PART3} at (X0={X0_PART3}, I0={I0_PART3}) ({N_SEEDS_PART3} seeds per cell)...")
    sweep_df = subsidy_sweep_end_vs_delta_df(
        end_values=SUBSIDY_END_VALUES,
        delta_a0_values=SUBSIDY_DELTA_A0_VALUES,
        scenario_kwargs=scenario_kwargs,
        T=T,
        n_seeds=N_SEEDS_PART3,
        seed_base=SEED_BASE_PART3,
        strategy_choice_func=STRATEGY,
        max_workers=None,
        backend="process",
    )

    # (the heatmaps of these results are drawn in figure 3 (subsidy) by run_part3_policy_evaluation)
    pivot = sweep_df.pivot(index="delta_a0", columns="end", values="X_final")
    print("\nSample of mean final adoption X*(end, delta_a0):")
    print(pivot.iloc[::2, ::2].round(2))

    # cost of a subsidy = time spent subsidising (end - start, with start = 0) x subsidy size delta_a0
    sweep_df["cost"] = sweep_df["end"] * sweep_df["delta_a0"]

    # cost = 0 cells (end = 0 or delta_a0 = 0) have no subsidy, so they are the unforced baseline
    baseline = sweep_df[sweep_df["cost"] == 0]
    subsidised = sweep_df[sweep_df["cost"] > 0].copy()
    cols = ["end", "delta_a0", "cost", "X_final", "success_rate"]

    for metric, min_value in MIN_VALUES.items():
        # 1. cheapest subsidies that reach the minimum value
        reached = sweep_df[sweep_df[metric] >= min_value]
        cheapest = reached.sort_values(["cost", metric], ascending=[True, False]).head(5)
        print(f"\n5 cheapest subsidies with {metric} >= {min_value} (cost = duration x delta_a0):")
        print(cheapest[cols].round(3).to_string(index=False))

        # 2. highest return per cost, where return = increase in the metric compared to the baseline
        baseline_value = baseline[metric].mean()
        return_col = f"{metric}_return_per_cost"
        subsidised[return_col] = (subsidised[metric] - baseline_value) / subsidised["cost"]
        best = subsidised.sort_values([return_col, metric], ascending=[False, False]).head(5)
        print(f"\n5 subsidies with the highest {metric} return per cost (baseline {metric} = {baseline_value:.3f}):")
        print(best[cols + [return_col]].round(3).to_string(index=False))

        # keep the return per cost in sweep_df for figure 3 (subsidy) (NaN for cost = 0 cells, their return is undefined)
        sweep_df[return_col] = subsidised[return_col]

    # selected combination for policy 1: highest X_final return per cost
    selected = subsidised.sort_values(["X_final_return_per_cost", "X_final"], ascending=[False, False]).iloc[0]
    selected_end, selected_delta_a0 = int(selected["end"]), float(selected["delta_a0"])
    print(f"\nSuggestion for policy 1: end = {selected_end}, delta_a0 = {selected_delta_a0:g} (highest X_final return per cost)")
    print(f"Used for policy 1 (SUBSIDY_END, SUBSIDY_DELTA_A0): end = {SUBSIDY_END}, delta_a0 = {SUBSIDY_DELTA_A0:g}")

    return sweep_df, selected_end, selected_delta_a0


def run_part3_policy_evaluation(sweep_df=None):
    # Part 3: design and compare two competing policies against an unforced baseline
    # policy 1 is a subsidy from t = 0 to SUBSIDY_END of size SUBSIDY_DELTA_A0 (eg picked from the grid search),
    # policy 2 is a one-time infrastructure shock at different times
    # sweep_df: results of run_subsidy_grid_search, shown as heatmaps above the subsidy runs in figure 3 (subsidy)
    print("\n--- Part 3: Policy intervention design ---")

    # TODO: make sure (X0_PART3, I0_PART3) sits just below tipping so the
    # unforced baseline stays locked in low adoption
    # (same scenario and seeds as run_subsidy_grid_search)
    scenario = make_scenario(NETWORK_PART3, X0_frac=X0_PART3, I0=I0_PART3)
    network_label = f"{NETWORK_PART3} Network"

    print(f"Running {N_SEEDS_PART3} seeds on {NETWORK_PART3} at (X0={X0_PART3}, I0={I0_PART3})...")

    # 1. unforced baseline (no policy)
    baseline_X = []
    baseline_I = []  # infrastructure I(t), shown under the adoption in figure 3 (infrastructure)
    for i in range(N_SEEDS_PART3):
        x, I_trace, _ = run_timeseries_trial(
            T=T,
            scenario_kwargs=scenario,
            seed=SEED_BASE_PART3 + i,
            strategy_choice_func=STRATEGY,
        )
        baseline_X.append(x)
        baseline_I.append(I_trace)

    # 2. TODO: define policy_1 using one of the policy factories, eg:
    #   policy_1 = policy_subsidy_factory(start=0, end=30, delta_a0=0.60)
    #   policy_1 = policy_infrastructure_boost_factory(start=10, boost=0.30, once=True)
    policy_1 = policy_subsidy_factory(start=0, end=SUBSIDY_END, delta_a0=SUBSIDY_DELTA_A0)

    policy_1_X = []
    if policy_1 is not None:
        print("Running policy 1...")
        for i in range(N_SEEDS_PART3):
            x, _, _ = run_timeseries_trial(
                T=T,
                scenario_kwargs=scenario,
                seed=SEED_BASE_PART3 + i,
                policy=policy_1,
                strategy_choice_func=STRATEGY,
            )
            policy_1_X.append(x)
    else:
        print("TODO: define policy_1 in run_part3_policy_evaluation()")

    # 3. policy 2: one-time infrastructure shock of size SHOCK_BOOST, run once for each time in SHOCK_TIMES
    # TODO: choose the shock size and the times of the infrastructure shock
    policy_2_X = {}  # shock time -> list of X(t) traces
    policy_2_I = {}  # shock time -> list of I(t) traces
    for t_shock in SHOCK_TIMES:
        print(f"Running policy 2 (shock at t = {t_shock})...")
        policy_2 = policy_infrastructure_boost_factory(start=t_shock, boost=SHOCK_BOOST, once=True)
        policy_2_X[t_shock] = []
        policy_2_I[t_shock] = []
        for i in range(N_SEEDS_PART3):
            x, I_trace, _ = run_timeseries_trial(
                T=T,
                scenario_kwargs=scenario,
                seed=SEED_BASE_PART3 + i,
                policy=policy_2,
                strategy_choice_func=STRATEGY,
            )
            policy_2_X[t_shock].append(x)
            policy_2_I[t_shock].append(I_trace)

    # 4. figure 3 (infrastructure): policy 2, one column per shock time with adoption X(t) on top
    # and infrastructure I(t) underneath
    out_path = os.path.join(script_dir, "plots", "figure3_infrastructure_policy.png")
    plot_infrastructure_policy(
        baseline_X=baseline_X,
        baseline_I=baseline_I,
        shock_runs=policy_2_X,
        shock_I_runs=policy_2_I,
        boost=SHOCK_BOOST,
        out_path=out_path,
        title=f"Figure 3b: Infrastructure Shock vs. Unforced Baseline\n{network_label}, {N_SEEDS_PART3} Seeds",
    )
    print("saved figure 3 (infrastructure) to", out_path)

    # 5. figure 3 (subsidy): policy 1, grid search heatmaps on top and the chosen subsidy over time below
    # (without grid search results, only the plot over time is made)
    if sweep_df is not None:
        out_path = os.path.join(script_dir, "plots", "figure3_subsidy_policy.png")
        plot_subsidy_policy(
            sweep_df=sweep_df,
            baseline_X=baseline_X,
            subsidy_X=policy_1_X,
            subsidy_end=SUBSIDY_END,
            subsidy_delta_a0=SUBSIDY_DELTA_A0,
            T=T,
            out_path=out_path,
            title=f"Figure 3a: Subsidy Policy\n{network_label}, {N_SEEDS_PART3} Seeds per Cell and per Policy",
        )
    else:
        out_path = os.path.join(script_dir, "plots", "figure3_subsidy_policy_over_time.png")
        plot_intervention_comparison(
            baseline_X=baseline_X,
            intervention_X=policy_1_X,
            policy_label=f"Policy 1: Subsidy $\\Delta a_0$={SUBSIDY_DELTA_A0:g}",
            timing_window=(0, SUBSIDY_END),
            out_path=out_path,
            title=f"Figure 3a: Subsidy vs. Unforced Baseline\n{network_label}, {N_SEEDS_PART3} Seeds",
        )
    print("saved figure 3 (subsidy) to", out_path)

    # summary metrics
    b_finals = np.array([x[-1] for x in baseline_X])
    p1_finals = np.array([x[-1] for x in policy_1_X])
    print(f"  Baseline: mean final = {b_finals.mean():.3f}, success = {np.mean(b_finals > 0.5)*100:.0f}%")
    print(f"  Policy 1: mean final = {p1_finals.mean():.3f}, success = {np.mean(p1_finals > 0.5)*100:.0f}%")
    for t_shock, shock_X in policy_2_X.items():
        p2_finals = np.array([x[-1] for x in shock_X])
        print(f"  Policy 2 (shock at t = {t_shock}): mean final = {p2_finals.mean():.3f}, success = {np.mean(p2_finals > 0.5)*100:.0f}%")


def main():
    os.makedirs(os.path.join(script_dir, "plots"), exist_ok=True)
    print("Assignment 3 starter script (Model-Based Decision Making 2026)")

    run_part1_baseline()
    run_part2_network_comparison()
    # grid search first, so figure 3 (subsidy) in part 3 can show its heatmaps above the chosen subsidy
    sweep_df, _, _ = run_subsidy_grid_search()
    run_part3_policy_evaluation(sweep_df)

    print("\nDone - figures saved in plots/")


if __name__ == "__main__":
    main()
