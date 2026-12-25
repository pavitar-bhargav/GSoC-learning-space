"""Parameter sweep and cascade analysis using Mesa 4's ScenarioRunner."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mesa.experimental.scenarios import RunConfiguration, Scenario, run_scenarios

from .model import SupplyChainModel

DISRUPTION_PROBS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)


def run_disruption_sweep(
    probs: tuple[float, ...] = DISRUPTION_PROBS,
    replications: int = 5,
    steps: int = 80,
) -> pd.DataFrame:
    """Run seeded replications across disruption probabilities via ScenarioRunner."""
    scenarios = [
        Scenario(
            disruption_prob=prob,
            rng=100 * sid + rep,
            scenario_id=sid,
            replication_id=rep,
        )
        for sid, prob in enumerate(probs)
        for rep in range(replications)
    ]

    config = RunConfiguration(model_class=SupplyChainModel, until=steps)
    store = run_scenarios(scenarios, config, progress=False)

    rows = []
    for run_id, record in store.succeeded().items():
        df = store.retrieve_output(run_id)["model_metrics"]
        final = df.iloc[-1]
        rows.append(
            {
                "disruption_prob": record.scenario.disruption_prob,
                "replication": run_id.replication_id,
                "fill_rate": float(final["fill_rate"]),
                "cascade_events": float(final["cascade_events"]),
                "peak_stockouts": float(df["stockout_nodes"].max()),
                "mean_bullwhip": float(df["bullwhip_ratio"].mean()),
            }
        )

    return pd.DataFrame(rows)


def save_analysis_chart(
    sweep_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a 2x2 summary figure of sweep resilience and single-run cascades."""
    grouped = sweep_df.groupby("disruption_prob").agg(
        fill_mean=("fill_rate", "mean"),
        fill_std=("fill_rate", "std"),
        peak_mean=("peak_stockouts", "mean"),
        peak_std=("peak_stockouts", "std"),
    )
    probs = grouped.index.to_numpy() * 100

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "Multi-Tier Supply-Chain Disruption Cascade (Mesa 4)",
        fontsize=14,
        fontweight="bold",
    )

    # 1. Fill rate vs. disruption probability
    ax = axes[0, 0]
    fill_mean = grouped["fill_mean"].to_numpy() * 100
    fill_std = grouped["fill_std"].fillna(0.0).to_numpy() * 100
    ax.plot(probs, fill_mean, marker="o", color="#1f77b4", linewidth=2)
    ax.fill_between(
        probs,
        np.clip(fill_mean - fill_std, 0, 100),
        np.clip(fill_mean + fill_std, 0, 100),
        color="#1f77b4",
        alpha=0.2,
    )
    ax.set_title("Service Fill Rate vs. Disruption Risk")
    ax.set_xlabel("Disruption Probability (%)")
    ax.set_ylabel("Fill Rate (%)")
    ax.grid(True, alpha=0.3)

    # 2. Peak stockout nodes vs. disruption probability
    ax = axes[0, 1]
    p_mean = grouped["peak_mean"].to_numpy()
    p_std = grouped["peak_std"].fillna(0.0).to_numpy()
    ax.plot(probs, p_mean, marker="s", color="#d62728", linewidth=2)
    ax.fill_between(
        probs,
        np.maximum(0.0, p_mean - p_std),
        p_mean + p_std,
        color="#d62728",
        alpha=0.2,
    )
    ax.set_title("Peak Stockout Nodes vs. Disruption Risk")
    ax.set_xlabel("Disruption Probability (%)")
    ax.set_ylabel("Peak Stockout Nodes (of 15)")
    ax.grid(True, alpha=0.3)

    # 3. Single-run inventory and backlog trajectory
    ax = axes[1, 0]
    t = sample_df["time"]
    ax.plot(t, sample_df["total_inventory"], label="Total Inventory", color="#2ca02c")
    ax.plot(t, sample_df["total_backlog"], label="Total Backlog", color="#ff7f0e")
    ax.set_title("Inventory vs. Backlog (p=0.12, seed=42)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Units")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Upstream disruptions propagating into downstream stockouts
    ax = axes[1, 1]
    ax.step(
        t,
        sample_df["active_disruptions"],
        where="post",
        label="Disrupted Nodes (Tier 0–1)",
        color="#9467bd",
        linewidth=2,
    )
    ax.fill_between(
        t,
        sample_df["stockout_nodes"],
        step="post",
        label="Stockout Nodes (All Tiers)",
        color="#d62728",
        alpha=0.35,
    )
    ax.set_title("Shock Propagation Across Tiers (p=0.12, seed=42)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Nodes")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    sweep_df = run_disruption_sweep()
    summary = (
        sweep_df.groupby("disruption_prob")[
            ["fill_rate", "cascade_events", "peak_stockouts", "mean_bullwhip"]
        ]
        .mean()
        .round(3)
    )
    print("=== Disruption Sweep Summary (5 seeds per level, t=80) ===")
    print(summary.to_string())

    sample = SupplyChainModel(disruption_prob=0.12, rng=42)
    sample.run_for(80)
    sample_df = sample.data_recorder.get_table_dataframe("model_metrics")

    chart_path = Path(__file__).parent / "cascade_analysis.png"
    save_analysis_chart(sweep_df, sample_df, chart_path)
    print(f"\nSaved chart to: {chart_path}")


if __name__ == "__main__":
    main()
