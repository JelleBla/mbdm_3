# EV Stag Hunt Model - Assignment 3

Codebase for Assignment 3, which models electric vehicle (EV) adoption as a Stag Hunt coordination game on a network. Driving an EV only pays off when enough neighbours drive one too and there is enough charging infrastructure, which itself grows with adoption, so a population can get stuck with almost no EVs (a coordination trap). The code maps which starting levels of adoption and infrastructure tip the population towards EVs (Part 1), compares how network structure changes this (Part 2), and tests whether a temporary subsidy or infrastructure boost can push a stuck population over the tipping point (Part 3).

## Quick start

1. Install dependencies (if you arent using the course venv - note `mesa<3`):
   ```bash
   pip install -r requirements.txt
   ```
2. Run the main script from this folder:
   ```bash
   python ev_main.py
   ```
3. Figures are saved into `plots/`. Every multi-panel figure is also saved one panel per file (eg `figure2_topology_comparison_2a.png`). The figures are saved individually, but also in multi-panel plots used in the report

## Files in this folder

- `ev_main.py` - main script for Parts 1, 2 and 3. All parameters are set at the top of the file.
- `ev_core.py` - the Mesa + NetworkX model (`EVAgent`, `EVStagHuntModel`, degree-normalised Stag Hunt payoffs, synchronous imitation/logit updates, `set_initial_adopters`, and the `(X0, I0)` sweep).
- `ev_experiments.py` - experiment runners and policy factories (`phase_sweep_X0_vs_I0_df`, `collect_topology_comparison_trials`, `run_timeseries_trial`, `subsidy_sweep_end_vs_delta_df`, `policy_subsidy_factory`, `policy_infrastructure_boost_factory`).
- `ev_plotting.py` - plotting functions for Figures 1-3 (`plot_phase_X0_vs_I0_networks`, `plot_phase_X0_vs_I0`, `plot_topology_comparison`, `plot_subsidy_policy`, `plot_infrastructure_policy`, `plot_intervention_comparison`).

## Model summary (`ev_core.py`)

- **Strategies:** each node holds one agent playing `"C"` (EV) or `"D"` (ICE).
- **Degree-normalised payoffs:**
  - `a(I) = a0 + beta_I * I` (EV coordination payoff when meeting another EV)
  - `b` (ICE status-quo payoff, default `1.0`)
  - Each agent's round payoff is divided by its degree `k_i`, so `pi(D) = b` and `pi(C) = x_i * a(I)` where `x_i` is the local fraction of EV neighbours.
- **Strategy update:** synchronous imitation (`strategy_choice_func="imitate"`) copies the highest-payoff neighbour (including self). A softmax rule (`"logit"` with temperature `tau`) is also included if you want to explore noisy choice.
- **Infrastructure feedback:** global `I(t)` in `[0, 1]` updates each step via `I(t+1) = clip(I(t) + g_I * (X(t) - I(t)), 0, 1)`.
- **Networks:** `"complete"` (all-to-all, Part 1), `"random"` (Erdos-Renyi with `p`), and `"BA"` (Barabasi-Albert with `m`). Any other name (eg `"ER"`) also gives Erdos-Renyi, so `"complete"` must be lowercase.

## Main functions to call

- **Part 1 (Tipping heatmap):**
  - `phase_sweep_X0_vs_I0_df(X0_values, I0_values, scenario_kwargs, T=150, n_seeds=10, ...)`
  - `plot_phase_X0_vs_I0_networks(phase_dfs, out_path=...)` - Figure 1: complete, ER and BA heatmaps (panels 1a-1c)
  - `plot_phase_X0_vs_I0(phase_df, out_path=..., point=...)` - one heatmap, eg with the Part 3 starting point marked
- **Part 2 (ER vs BA):**
  - `collect_topology_comparison_trials(X0_frac, I0, n_trials=15, T=150, n_nodes=200, p=0.03, m=3, ...)`
  - `plot_topology_comparison(er_X, er_I, ba_X, ba_I, out_path=..., er_settle=..., ba_settle=...)` - Figure 2 (panels 2a-2b), with the mean ± std settle time
- **Part 3 (Policies):**
  - `policy_subsidy_factory(start, end, delta_a0=0.3, delta_beta_I=0.0)`
  - `policy_infrastructure_boost_factory(start, boost=0.2, once=True)`
  - `run_timeseries_trial(T=200, scenario_kwargs=..., seed=..., policy=...)` -> `(X_trace, I_trace, df)`
  - `subsidy_sweep_end_vs_delta_df(end_values, delta_a0_values, scenario_kwargs, T=150, n_seeds=10, ...)` - grid search over subsidy end time and size
  - `plot_subsidy_policy(sweep_df, baseline_X, subsidy_X, subsidy_end, subsidy_delta_a0, out_path=...)` - Figure 3, subsidy (panels 3a-3c)
  - `plot_infrastructure_policy(baseline_X, baseline_I, shock_runs, shock_I_runs, boost, out_path=...)` - Figure 3, infrastructure shock (panels 3d-3g)
  - `plot_intervention_comparison(baseline_X, intervention_X, policy_label=..., timing_window=..., out_path=...)`

## Other helpers in this folder

`ev_core.py`, `ev_experiments.py` and `ev_plotting.py` also contain some older ratio-sweep, fanchart, spaghetti and density helpers (`ratio_sweep_df`, `phase_sweep_df`, `collect_intervention_trials`, `plot_fanchart`, `plot_spaghetti`, `plot_density`). You dont need these for the main Assignment 3 tasks, but they are kept here for compatibility and extra exploration.
