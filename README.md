# EV Stag Hunt Model - Assignment 3

Codebase for Assignment 3 (EV adoption, coordination traps and policy intervention).

## Quick start

1. Install dependencies (if you arent using the course venv - note `mesa<3`):
   ```bash
   pip install "mesa<3" networkx numpy pandas matplotlib
   ```
2. Run the starter script from this folder:
   ```bash
   cd "Code/Assignment 3"
   python example_solution.py
   ```
3. Figures are saved into `plots/`.

## Files in this folder

- `example_solution.py` - starter script for Parts 1, 2 and 3. Look for `# TODO` comments to set your parameters, compute metrics, and define your two policies.
- `ev_core.py` - the Mesa + NetworkX model (`EVAgent`, `EVStagHuntModel`, degree-normalised Stag Hunt payoffs, synchronous imitation/logit updates, `set_initial_adopters`, and the `(X0, I0)` sweep).
- `ev_experiments.py` - experiment runners and policy factories (`phase_sweep_X0_vs_I0_df`, `collect_topology_comparison_trials`, `run_timeseries_trial`, `policy_subsidy_factory`, `policy_infrastructure_boost_factory`).
- `ev_plotting.py` - plotting functions for Figures 1-3 (`plot_phase_X0_vs_I0`, `plot_topology_comparison`, `plot_intervention_comparison`).

## Model summary (`ev_core.py`)

- **Strategies:** each node holds one agent playing `"C"` (EV) or `"D"` (ICE).
- **Degree-normalised payoffs:**
  - `a(I) = a0 + beta_I * I` (EV coordination payoff when meeting another EV)
  - `b` (ICE status-quo payoff, default `1.0`)
  - Each agent's round payoff is divided by its degree `k_i`, so `pi(D) = b` and `pi(C) = x_i * a(I)` where `x_i` is the local fraction of EV neighbours.
- **Strategy update:** synchronous imitation (`strategy_choice_func="imitate"`) copies the highest-payoff neighbour (including self). A softmax rule (`"logit"` with temperature `tau`) is also included if you want to explore noisy choice.
- **Infrastructure feedback:** global `I(t)` in `[0, 1]` updates each step via `I(t+1) = clip(I(t) + g_I * (X(t) - I(t)), 0, 1)`.
- **Networks:** `"complete"` (all-to-all, Part 1), `"random"` (Erdos-Renyi with `p`), and `"BA"` (Barabasi-Albert with `m`).

## Main functions youll call

- **Part 1 (Tipping heatmap):**
  - `phase_sweep_X0_vs_I0_df(X0_values, I0_values, scenario_kwargs, T=150, n_seeds=10, ...)`
  - `plot_phase_X0_vs_I0(phase_df, out_path=...)`
- **Part 2 (ER vs BA):**
  - `collect_topology_comparison_trials(X0_frac, I0, n_trials=20, T=150, n_nodes=200, p=0.03, m=3, ...)`
  - `plot_topology_comparison(er_X, er_I, ba_X, ba_I, out_path=...)`
- **Part 3 (Policies):**
  - `policy_subsidy_factory(start, end, delta_a0=0.3, delta_beta_I=0.0)`
  - `policy_infrastructure_boost_factory(start, boost=0.2, once=True)`
  - `run_timeseries_trial(T=150, scenario_kwargs=..., seed=..., policy=...)` -> `(X_trace, I_trace, df)`
  - `plot_intervention_comparison(baseline_X, intervention_X, policy_label=..., timing_window=..., out_path=...)`

## Other helpers in this folder

`ev_core.py`, `ev_experiments.py` and `ev_plotting.py` also contain some older ratio-sweep, fanchart, spaghetti and density helpers (`ratio_sweep_df`, `phase_sweep_df`, `collect_intervention_trials`, `plot_fanchart`, `plot_spaghetti`, `plot_density`). You dont need these for the main Assignment 3 tasks, but they are kept here for compatibility and extra exploration.
