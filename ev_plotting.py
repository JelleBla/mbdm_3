"""
Plotting helpers for Assignment 3.

The first three functions generate Figures 1, 2 and 3 for the main assignment:
  - plot_phase_X0_vs_I0
  - plot_topology_comparison
  - plot_intervention_comparison

The remaining functions at the bottom are older/extra plotters kept for
compatibility with ev_experiments.py.
"""

from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.font_manager import weight_dict
from matplotlib.text import Text
from matplotlib.transforms import offset_copy

# tick labels get no explicit size anywhere below, so set them here (matplotlib's default of 10 is
# small next to the 15 pt axis labels); this also covers the colorbar ticks
plt.rcParams.update({"xtick.labelsize": 13, "ytick.labelsize": 13})


def _default_plot_path(filename: str) -> str:
    plots_dir = os.path.join(os.getcwd(), "plots")
    os.makedirs(plots_dir, exist_ok=True)
    return os.path.join(plots_dir, filename)


def _prepare_out_path(out_path: Optional[str], default_filename: str) -> str:
    # make sure the output folder exists even if the caller passed a custom path
    if out_path is None:
        return _default_plot_path(default_filename)
    folder = os.path.dirname(out_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    return out_path


def _thicken_text(fig, stroke_per_pt: float = 0.03):
    # makes all non-bold text slightly thicker for readability; matplotlib's default font has no weight
    # between normal and bold, so every glyph gets a thin outline in its own colour instead
    # stroke_per_pt: outline width per point of font size (0.03 gives 0.45 pt on 15 pt text); bold text is
    # skipped so the titles do not get heavier
    for text in fig.findobj(Text):
        weight = text.get_weight()
        weight = weight_dict.get(weight, 400) if isinstance(weight, str) else weight
        if weight >= 600 or not text.get_text():
            continue
        stroke = patheffects.withStroke(linewidth=stroke_per_pt * text.get_fontsize(), foreground=text.get_color())
        text.set_path_effects([stroke])


def _save(fig, out_path: str, dpi: int = 160, **savefig_kwargs):
    # thickens the text, then saves and closes the figure (every plot below saves through here)
    _thicken_text(fig)
    fig.savefig(out_path, dpi=dpi, **savefig_kwargs)
    plt.close(fig)


def _legend_below(ax, ncol: int = 1, fontsize: int = 13, offset_pts: float = 34):
    # legend centred under the axes, so it never covers the runs in a time series plot
    # offset_pts: gap in points between the bottom of the axes and the top of the legend, 34 clears the
    # tick labels and the x label; use a small value for a panel whose tick labels and x label are hidden
    # constrained_layout makes room for it
    below = offset_copy(ax.transAxes, fig=ax.figure, y=-offset_pts, units="points")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=below,
              ncol=ncol, fontsize=fontsize, frameon=False)


# ============================================================
# Assignment 3 main figures (Figures 1, 2 and 3)
# ============================================================

def _centred_extent(xs: np.ndarray, ys: np.ndarray) -> list:
    # imshow extent that centres every cell on its grid value: the image reaches half a grid step
    # beyond the first and last value (with extent=[first, last] the cells shift and their edges
    # end up at uneven positions)
    dx = (xs[-1] - xs[0]) / max(len(xs) - 1, 1) / 2
    dy = (ys[-1] - ys[0]) / max(len(ys) - 1, 1) / 2
    return [xs[0] - dx, xs[-1] + dx, ys[0] - dy, ys[-1] + dy]


def _draw_phase_heatmap(ax, phase_df: pd.DataFrame, contour_label: str):
    # draws the 2D heatmap of final adoption X* over (X0, I0) on ax, expects columns ['X0', 'I0', 'X_final']
    pivot = phase_df.pivot(index="I0", columns="X0", values="X_final").sort_index().sort_index(axis=1)
    I0s = pivot.index.to_numpy()
    X0s = pivot.columns.to_numpy()
    Z = pivot.to_numpy()

    im = ax.imshow(
        Z,
        origin="lower",
        extent=_centred_extent(X0s, I0s),
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        cmap="viridis",
    )

    # draw red contour at X* = 0.5 (only if the grid actually crosses 0.5)
    if Z.min() < 0.5 < Z.max():
        X_grid, I_grid = np.meshgrid(X0s, I0s)
        cs = ax.contour(X_grid, I_grid, Z, levels=[0.5], colors="red", linewidths=2.0)
        ax.clabel(cs, inline=True, fontsize=13, fmt={0.5: contour_label})

    ax.set_xlabel("Initial Adoption Fraction $X_0$", fontsize=15)
    ax.set_ylabel("Initial Infrastructure $I_0$", fontsize=15)
    ax.grid(True, alpha=0.15, linestyle=":")
    return im


def plot_phase_X0_vs_I0(
    phase_df: pd.DataFrame,
    out_path: Optional[str] = None,
    title: str = "Figure 1: Baseline Tipping Landscape ($X^*$ over $X_0, I_0$)",
    contour_label: str = "Tipping Boundary (X*=0.5)",
    cbar_label: str = "Final Adoption Fraction $X^*$",
    point: Optional[tuple[float, float, str]] = None,
) -> str:
    # 2D heatmap of final adoption X* over (X0, I0), expects columns ['X0', 'I0', 'X_final']
    # point: optional (X0, I0, label) marked with a dot, eg the starting point of the part 3 policy runs
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    im = _draw_phase_heatmap(ax, phase_df, contour_label=contour_label)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label, fontsize=14)
    if point is not None:
        ax.plot(point[0], point[1], marker="o", markersize=10, color="red",
                markeredgecolor="white", linestyle="none", label=point[2])
        ax.legend(loc="upper right", fontsize=12)
    ax.set_title(title, fontsize=16, fontweight="bold")

    out_path = _prepare_out_path(out_path, "figure1_phase_heatmap.png")
    _save(fig, out_path)
    return out_path


def plot_phase_X0_vs_I0_networks(
    phase_dfs: dict,
    out_path: Optional[str] = None,
    title: str = "Tipping Landscape on Networks (Mean $X^*$ over $X_0, I_0$)",
) -> str:
    # figure 1 heatmaps for several networks (eg ER and BA), phase_dfs maps panel title -> phase_df
    # with 3 networks the first one is centred on the top row and the other two sit below it,
    # otherwise all panels are side by side in one row
    # the 0.5 contour is the mean over seeds here, not a sharp tipping boundary as on the complete network
    n = len(phase_dfs)
    if n == 3:
        # 4-column grid so the top panel can be centred with the same width as the bottom two
        fig, ax_dict = plt.subplot_mosaic(
            [[".", "0", "0", "."], ["1", "1", "2", "2"]],
            figsize=(13, 10.5),
            constrained_layout=True,
        )
        axes = [ax_dict[k] for k in "012"]
        no_ylabel = [axes[2]]  # bottom-right panel, its y axis is the same as the one to its left
    else:
        fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 5.5), sharey=True, constrained_layout=True, squeeze=False)
        axes = list(axes[0])
        no_ylabel = axes[1:]

    for ax, (label, phase_df) in zip(axes, phase_dfs.items()):
        im = _draw_phase_heatmap(ax, phase_df, contour_label="Mean X* = 0.5")
        ax.set_title(label, fontsize=15, fontweight="bold")
    for ax in no_ylabel:
        ax.set_ylabel("")

    cbar = fig.colorbar(im, ax=axes)
    cbar.set_label("Mean Final Adoption Fraction $X^*$", fontsize=14)
    fig.suptitle(title, fontsize=16, fontweight="bold")

    out_path = _prepare_out_path(out_path, "figure1_phase_heatmap_networks.png")
    _save(fig, out_path)
    return out_path


def plot_topology_comparison(
    er_X: list[np.ndarray],
    er_I: list[np.ndarray],
    ba_X: list[np.ndarray],
    ba_I: list[np.ndarray],
    out_path: Optional[str] = None,
    title: str = "Figure 2: Network Structure Comparison (ER vs. BA near Tipping)",
    er_settle: Optional[list] = None,
    ba_settle: Optional[list] = None,
) -> str:
    # side-by-side time series of X(t) and mean I(t) for ER vs BA runs
    # er_settle / ba_settle: optional settle time (in steps) of every run, in the same order as er_X / ba_X;
    # the mean +- std over all runs and over the successful runs only are listed in the legend
    # (mean rather than median: settle times are small integers, so the median and IQR are too coarse to
    # tell the networks apart)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True, constrained_layout=True)
    t = np.arange(len(er_X[0]))

    configs = [
        ("Erdos-Renyi (Random, low clustering)", er_X, er_I, axes[0], "steelblue", er_settle),
        ("Barabasi-Albert (Scale-free, hubs)", ba_X, ba_I, axes[1], "darkorange", ba_settle),
    ]

    for label, x_list, i_list, ax, color, settle in configs:
        x_mat = np.vstack(x_list)
        i_mat = np.vstack(i_list)
        x_mean = x_mat.mean(axis=0)
        x_std = x_mat.std(axis=0)
        success = x_mat[:, -1] > 0.5  # successful run = final adoption > 0.5

        # individual runs in the background, then mean + std band on top
        for X in x_list:
            ax.plot(t, X, color=color, alpha=0.25, linewidth=1.0)

        ax.plot(t, x_mean, color=color, linewidth=2.5, label=f"Mean $X(t)$ (Final: {x_mean[-1]:.2f})")
        ax.fill_between(
            t,
            np.clip(x_mean - x_std, 0, 1),
            np.clip(x_mean + x_std, 0, 1),
            color=color,
            alpha=0.2,
            label=r"$\pm 1$ Std Dev",
        )
        ax.plot(t, i_mat.mean(axis=0), color="forestgreen", linestyle="--", linewidth=2.0, label="Mean Infrastructure $I(t)$")
        if settle is not None:
            # text-only legend entries (empty handle), no line in the plot
            settle = np.asarray(settle, dtype=float)
            ax.plot([], [], linestyle="none",
                    label=f"Settle Time, All Runs: {settle.mean():.1f} ± {settle.std():.1f} steps")
            if success.any():  # left out when no run succeeded
                ax.plot([], [], linestyle="none",
                        label=f"Settle Time, Successful Runs: {settle[success].mean():.1f} ± {settle[success].std():.1f} steps")

        success_rate = success.mean() * 100
        ax.set_title(f"{label}\nSuccess Rate (Final Adoption > 0.5): {success_rate:.0f}%", fontsize=14, fontweight="bold")
        ax.set_xlabel("Time Step $t$", fontsize=14)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.25, linestyle=":")
        # one column: with the settle time entries two columns are wider than the panel
        _legend_below(ax, ncol=1 if settle is not None else 2, fontsize=12)

    axes[0].set_ylabel("Adoption Fraction $X(t)$", fontsize=14)
    fig.suptitle(title, fontsize=16, fontweight="bold")

    out_path = _prepare_out_path(out_path, "figure2_topology_comparison.png")
    _save(fig, out_path)
    return out_path


def _draw_intervention(
    ax,
    baseline_X: list[np.ndarray],
    intervention_X: list[np.ndarray],
    policy_label: str,
    timing_window: Optional[tuple[int, int]] = None,
    shock_time: Optional[int] = None,
):
    # draws unforced baseline runs against a policy intervention ensemble on ax
    # (timing_window shades a policy window, shock_time marks a one-time intervention)
    # the caller adds the legend with _legend_below, once it knows whether the x label stays
    t = np.arange(len(baseline_X[0]))

    b_mat = np.vstack(baseline_X)
    i_mat = np.vstack(intervention_X)

    # success rate = share of runs with final adoption > 0.5 (same criterion as figure 2)
    b_success = np.mean(b_mat[:, -1] > 0.5) * 100
    i_success = np.mean(i_mat[:, -1] > 0.5) * 100

    for X in baseline_X:
        ax.plot(t, X, color="slategray", alpha=0.2, linewidth=1.0)
    ax.plot(t, b_mat.mean(axis=0), color="dimgray", linewidth=2.5, label=f"Baseline (Unforced, mean final={b_mat[:, -1].mean():.2f}, success={b_success:.0f}%)")

    for X in intervention_X:
        ax.plot(t, X, color="crimson", alpha=0.2, linewidth=1.0)
    ax.plot(t, i_mat.mean(axis=0), color="crimson", linewidth=2.5, label=f"{policy_label} (mean final={i_mat[:, -1].mean():.2f}, success={i_success:.0f}%)")

    if timing_window is not None:
        ax.axvspan(timing_window[0], timing_window[1], color="gold", alpha=0.2, label=f"Active Window [{timing_window[0]}, {timing_window[1]}]")
    if shock_time is not None:
        ax.axvline(shock_time, color="goldenrod", linestyle="--", linewidth=2.0, label=f"Shock at t = {shock_time}")

    ax.set_xlabel("Time Step $t$", fontsize=15)
    ax.set_ylabel("Adoption Fraction $X(t)$", fontsize=15)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25, linestyle=":")


def plot_intervention_comparison(
    baseline_X: list[np.ndarray],
    intervention_X: list[np.ndarray],
    policy_label: str = "Intervention",
    timing_window: Optional[tuple[int, int]] = None,
    out_path: Optional[str] = None,
    title: str = "Figure 3: Policy Intervention vs. Baseline",
) -> str:
    # compares unforced baseline runs against a policy intervention ensemble
    fig, ax = plt.subplots(figsize=(10, 6.5), constrained_layout=True)
    _draw_intervention(ax, baseline_X, intervention_X, policy_label, timing_window=timing_window)
    _legend_below(ax)
    ax.set_title(title, fontsize=16, fontweight="bold")

    out_path = _prepare_out_path(out_path, "figure3_policy_evaluation.png")
    _save(fig, out_path)
    return out_path


def _draw_infrastructure(
    ax,
    baseline_I: list[np.ndarray],
    intervention_I: list[np.ndarray],
    policy_label: str,
    shock_time: Optional[int] = None,
):
    # draws infrastructure I(t) of the unforced baseline runs against the policy runs on ax
    # (same colours as _draw_intervention, shock_time marks a one-time intervention)
    # the caller adds the legend with _legend_below
    t = np.arange(len(baseline_I[0]))

    b_mat = np.vstack(baseline_I)
    i_mat = np.vstack(intervention_I)

    for I in baseline_I:
        ax.plot(t, I, color="slategray", alpha=0.2, linewidth=1.0)
    ax.plot(t, b_mat.mean(axis=0), color="dimgray", linewidth=2.5, label=f"Baseline (Unforced, mean final I={b_mat[:, -1].mean():.2f})")

    for I in intervention_I:
        ax.plot(t, I, color="crimson", alpha=0.2, linewidth=1.0)
    ax.plot(t, i_mat.mean(axis=0), color="crimson", linewidth=2.5, label=f"{policy_label} (mean final I={i_mat[:, -1].mean():.2f})")

    if shock_time is not None:
        ax.axvline(shock_time, color="goldenrod", linestyle="--", linewidth=2.0, label=f"Shock at t = {shock_time}")

    ax.set_xlabel("Time Step $t$", fontsize=15)
    ax.set_ylabel("Infrastructure Level $I(t)$", fontsize=15)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25, linestyle=":")


def plot_infrastructure_policy(
    baseline_X: list[np.ndarray],
    baseline_I: list[np.ndarray],
    shock_runs: dict,
    shock_I_runs: dict,
    boost: float,
    out_path: Optional[str] = None,
    title: str = "Figure 3: Infrastructure Shock vs. Unforced Baseline",
) -> str:
    # one column per shock time, each comparing the shock runs against the unforced baseline:
    # adoption X(t) on top and infrastructure I(t) underneath
    # shock_runs and shock_I_runs map shock time -> list of X(t) and I(t) traces
    fig, axes = plt.subplots(2, len(shock_runs), figsize=(7.5 * len(shock_runs), 12), sharex=True, sharey=True,
                             squeeze=False, constrained_layout=True)
    for col, (t_shock, shock_X) in enumerate(shock_runs.items()):
        label = f"Shock $\\Delta I$={boost:g}"
        _draw_intervention(axes[0, col], baseline_X, shock_X, policy_label=label, shock_time=t_shock)
        _draw_infrastructure(axes[1, col], baseline_I, shock_I_runs[t_shock], policy_label=label, shock_time=t_shock)
        axes[0, col].set_title(f"Infrastructure Shock at t = {t_shock}", fontsize=15, fontweight="bold")
        axes[0, col].set_xlabel("")
        # the top row has no tick labels or x label (shared x axis), so its legend sits right under the axes
        _legend_below(axes[0, col], offset_pts=8)
        _legend_below(axes[1, col])
    for ax in axes[:, 1:].flat:
        ax.set_ylabel("")
    fig.suptitle(title, fontsize=16, fontweight="bold")

    out_path = _prepare_out_path(out_path, "figure3_infrastructure_policy.png")
    _save(fig, out_path)
    return out_path


def _draw_subsidy_heatmap(ax, sweep_df: pd.DataFrame, value_col: str):
    # same heatmap as figure 1, but over (end, delta_a0), expects columns ['end', 'delta_a0', value_col]
    # with value_col 'success_rate' or 'success_rate_return_per_cost'; returns (image, colorbar label)
    # colorbar label and contour label (None = no contour) for each value we can plot
    labels = {
        # colorbar labels on two lines, on one line they are as tall as the whole heatmap
        "success_rate": ("Success Rate\n(share of runs with $X^* > 0.5$)", "50% Success"),
        "success_rate_return_per_cost": ("Increase in Success Rate over\nBaseline per Unit Cost", None),
    }
    cbar_label, contour_label = labels[value_col]

    pivot = sweep_df.pivot(index="delta_a0", columns="end", values=value_col).sort_index().sort_index(axis=1)
    # cost = 0 cells (no subsidy) have no return per cost (NaN), show them as 0 instead of leaving them blank
    pivot = pivot.fillna(0.0)
    deltas = pivot.index.to_numpy()
    ends = pivot.columns.to_numpy()
    Z = pivot.to_numpy()

    # success rate uses the 0-1 scale of figure 1, return per cost goes up to its own maximum
    vmax = 1.0 if value_col == "success_rate" else float(np.nanmax(Z))

    im = ax.imshow(
        Z,
        origin="lower",
        extent=_centred_extent(ends, deltas),
        aspect="auto",
        vmin=0.0,
        vmax=vmax,
        cmap="viridis",
    )

    # draw red contour at 0.5 (only if the grid actually crosses 0.5)
    if contour_label is not None and Z.min() < 0.5 < Z.max():
        end_grid, delta_grid = np.meshgrid(ends, deltas)
        ax.contour(end_grid, delta_grid, Z, levels=[0.5], colors="red", linewidths=2.0)
        # label the contour in the legend instead of on the line, so the label cannot cover the chosen subsidy dot
        ax.plot([], [], color="red", linewidth=2.0, label=contour_label)

    ax.set_xticks(ends)  # a tick at every end time in the grid
    ax.set_xlabel("Subsidy End Time (start = 0)", fontsize=15)
    ax.set_ylabel(r"Subsidy Size $\Delta a_0$", fontsize=15)
    ax.grid(True, alpha=0.15, linestyle=":")
    return im, cbar_label


def plot_subsidy_policy(
    sweep_df: pd.DataFrame,
    baseline_X: list[np.ndarray],
    subsidy_X: list[np.ndarray],
    subsidy_end: int,
    subsidy_delta_a0: float,
    T: int = 150,
    out_path: Optional[str] = None,
    title: str = "Figure 3: Subsidy Policy",
) -> str:
    # top: success rate and its return per cost from the subsidy grid search, with the chosen subsidy marked
    # bottom: X(t) of the chosen subsidy against the unforced baseline
    # sweep_df needs columns ['end', 'delta_a0', 'success_rate', 'success_rate_return_per_cost']
    # T: number of steps per run, shown in the panel titles
    fig = plt.figure(figsize=(14, 11.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    heatmaps = [
        (fig.add_subplot(grid[0, 0]), "success_rate", f"Success Rate after {T} Steps"),
        (fig.add_subplot(grid[0, 1]), "success_rate_return_per_cost", f"Success Rate Return per Cost after {T} Steps"),
    ]
    for ax, value_col, panel_title in heatmaps:
        im, cbar_label = _draw_subsidy_heatmap(ax, sweep_df, value_col)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(cbar_label, fontsize=13)
        ax.plot(subsidy_end, subsidy_delta_a0, marker="o", markersize=10, color="red",
                markeredgecolor="white", linestyle="none", label="Subsidy shown below")
        ax.legend(loc="lower right", fontsize=12)
        ax.set_title(panel_title, fontsize=15, fontweight="bold")

    ax_time = fig.add_subplot(grid[1, :])
    _draw_intervention(ax_time, baseline_X, subsidy_X, policy_label=f"Subsidy $\\Delta a_0$={subsidy_delta_a0:g}",
                       timing_window=(0, subsidy_end))
    _legend_below(ax_time, ncol=2)
    ax_time.set_title("Chosen Subsidy vs. Unforced Baseline", fontsize=15, fontweight="bold")
    fig.suptitle(title, fontsize=17, fontweight="bold")

    out_path = _prepare_out_path(out_path, "figure3_subsidy_policy.png")
    _save(fig, out_path)
    return out_path


# ============================================================
# Extra / legacy DataFrame plotters (kept for compatibility)
# ============================================================

def plot_fanchart(traces_df: pd.DataFrame, out_path: Optional[str] = None) -> str:
    # quantile fan charts + final adoption histograms for baseline vs subsidy
    if traces_df.empty:
        raise ValueError("traces_df is empty")

    groups = ["baseline", "subsidy"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    for j, group in enumerate(groups):
        gdf = traces_df[traces_df["group"] == group]
        color = "steelblue" if group == "baseline" else "darkorange"

        q = gdf.groupby("time")["X"].quantile([0.10, 0.25, 0.75, 0.90]).unstack(level=1)
        mean = gdf.groupby("time")["X"].mean()
        t = mean.index.to_numpy()

        ax = axes[0, j]
        ax.fill_between(t, q[0.10], q[0.90], color=color, alpha=0.15, label="10-90%")
        ax.fill_between(t, q[0.25], q[0.75], color=color, alpha=0.30, label="25-75%")

        trial_ids = gdf["trial"].unique()
        rng = np.random.default_rng(123)
        sample = rng.choice(trial_ids, size=min(100, len(trial_ids)), replace=False)
        for tr in sample:
            tr_df = gdf[gdf["trial"] == tr]
            ax.plot(tr_df["time"], tr_df["X"], color=color, alpha=0.1, linewidth=0.8)

        ax.plot(t, mean, color=color, linewidth=2, label="mean")
        ax.set_title(f"{group.capitalize()} adoption")
        ax.set_xlabel("Time")
        ax.set_ylabel("X(t)")
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right")

        t_max = int(gdf["time"].max())
        final_vals = gdf[gdf["time"] == t_max].groupby("trial")["X"].mean().to_numpy()
        axes[1, j].hist(final_vals, bins=20, color=color, alpha=0.8)
        axes[1, j].set_title(f"{group.capitalize()} final X(T)")
        axes[1, j].set_xlabel("X(T)")
        axes[1, j].set_ylabel("Count")

    out_path = _prepare_out_path(out_path, "ev_intervention_fanchart.png")
    _save(fig, out_path, dpi=140)
    return out_path


def plot_spaghetti(traces_df: pd.DataFrame, *, max_traces: int = 100, alpha: float = 0.15, out_path: Optional[str] = None) -> str:
    groups = ["baseline", "subsidy"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    rng = np.random.default_rng(123)

    for j, group in enumerate(groups):
        gdf = traces_df[traces_df["group"] == group]
        color = "steelblue" if group == "baseline" else "darkorange"
        trial_ids = gdf["trial"].unique()
        sample = rng.choice(trial_ids, size=min(max_traces, len(trial_ids)), replace=False)
        ax = axes[j]
        for tr in sample:
            tr_df = gdf[gdf["trial"] == tr]
            ax.plot(tr_df["time"], tr_df["X"], color=color, alpha=alpha, linewidth=0.8)
        ax.set_title(f"{group.capitalize()} traces")
        ax.set_xlabel("Time")
        ax.set_ylabel("X(t)")
        ax.set_ylim(0, 1)

    out_path = _prepare_out_path(out_path, "ev_spaghetti.png")
    _save(fig, out_path, dpi=140)
    return out_path


def plot_density(traces_df: pd.DataFrame, *, x_bins: int = 50, time_bins: Optional[int] = None, out_path: Optional[str] = None) -> str:
    groups = ["baseline", "subsidy"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    for j, group in enumerate(groups):
        gdf = traces_df[traces_df["group"] == group]
        T = int(gdf["time"].max()) + 1
        bins_time = T if time_bins is None else time_bins
        hb = axes[j].hist2d(
            gdf["time"].to_numpy(),
            gdf["X"].to_numpy(),
            bins=[bins_time, x_bins],
            range=[[0, T - 1], [0.0, 1.0]],
            cmap="magma",
        )
        axes[j].set_title(f"{group.capitalize()} density: time vs X(t)")
        axes[j].set_xlabel("Time")
        axes[j].set_ylabel("X(t)")
        fig.colorbar(hb[3], ax=axes[j], label="count")

    out_path = _prepare_out_path(out_path, "ev_density.png")
    _save(fig, out_path, dpi=140)
    return out_path


def plot_ratio_sweep(sweep_df: pd.DataFrame, out_path: Optional[str] = None) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sweep_df["ratio"], sweep_df["X_mean"], color="C0", lw=2)
    ax.set_xlabel("a_I / b (ratio)")
    ax.set_ylabel("Final adoption X*")
    ax.set_title("X* vs ratio")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)

    out_path = _prepare_out_path(out_path, "ev_ratio_sweep.png")
    _save(fig, out_path, dpi=140, bbox_inches="tight")
    return out_path


def plot_phase_plot(phase_df: pd.DataFrame, out_path: Optional[str] = None) -> str:
    pivot = phase_df.pivot(index="ratio", columns="X0", values="X_final").sort_index().sort_index(axis=1)
    ratios = pivot.index.to_numpy()
    X0s = pivot.columns.to_numpy()

    plt.figure(figsize=(7, 4))
    im = plt.imshow(
        pivot.to_numpy(),
        origin="lower",
        extent=[X0s[0], X0s[-1], ratios[0], ratios[-1]],
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        cmap="plasma",
    )
    plt.colorbar(im, label="Final adopters X*")
    plt.xlabel("X0 (initial adoption)")
    plt.ylabel("a_I / b (initial payoff ratio)")
    plt.title("Network phase plot: X* over X0 and a_I/b")

    X_thresh = np.clip(1.0 / ratios, 0.0, 1.0)
    plt.plot(X_thresh, ratios, color="white", linestyle="--", linewidth=1.5, label="X = b / a_I (initial)")
    plt.legend(loc="upper right")

    out_path = _prepare_out_path(out_path, "ev_phase_plot.png")
    _save(plt.gcf(), out_path, dpi=140, bbox_inches="tight")
    return out_path
