"""Interactive SolaraViz dashboard for the supply-chain cascade model."""

from __future__ import annotations

import solara
from matplotlib.figure import Figure
from mesa.visualization import Slider, SolaraViz, SpaceRenderer
from mesa.visualization.components import AgentPortrayalStyle

from models.supply_chain_cascade.agents import SupplyNode, Tier
from models.supply_chain_cascade.model import SupplyChainModel

STATUS_COLORS = {
    "healthy": "#2ca02c",
    "strained": "#ff7f0e",
    "stockout": "#d62728",
    "disrupted": "#7f3c8d",
}

TIER_MARKERS = {
    Tier.SUPPLIER: ("s", 140),
    Tier.HUB: ("^", 120),
    Tier.RETAILER: ("o", 90),
}


def agent_portrayal(agent: SupplyNode) -> AgentPortrayalStyle:
    marker, size = TIER_MARKERS[agent.tier]
    return AgentPortrayalStyle(
        color=STATUS_COLORS[agent.stress_level],
        marker=marker,
        size=size,
    )


def status_panel(model: SupplyChainModel):
    return solara.Markdown(
        f"**Fill rate:** {model.fill_rate:.1%} &nbsp;|&nbsp; "
        f"**Disrupted:** {model.active_disruptions} &nbsp;|&nbsp; "
        f"**Stockouts:** {model.stockout_nodes} &nbsp;|&nbsp; "
        f"**Cascades:** {model.cascade_events} &nbsp;|&nbsp; "
        f"**Bullwhip:** {model.bullwhip_ratio:.2f}x\n\n"
        f"*Squares = Suppliers, Triangles = Hubs, Circles = Retailers. "
        f"Green = healthy, Orange = strained, Red = stockout, Purple = disrupted.*"
    )


def metrics_plot(model: SupplyChainModel):
    df = model.data_recorder.get_table_dataframe("model_metrics")
    fig = Figure(figsize=(5.5, 3.6))
    ax = fig.subplots()

    if not df.empty:
        ax.plot(df["time"], df["total_inventory"], label="Inventory", color="#2ca02c")
        ax.plot(df["time"], df["total_backlog"], label="Backlog", color="#d62728")
        ax.legend(loc="upper right")

    ax.set_title("Network Inventory vs. Backlog")
    ax.set_xlabel("Time")
    ax.set_ylabel("Units")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return solara.FigureMatplotlib(fig)


model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "disruption_prob": Slider(
        label="Disruption Probability",
        value=0.12,
        min=0.0,
        max=0.30,
        step=0.02,
    ),
    "disruption_duration": Slider(
        label="Disruption Duration",
        value=5.0,
        min=1.0,
        max=12.0,
        step=1.0,
    ),
    "base_lead_time": Slider(
        label="Base Lead Time",
        value=2.0,
        min=0.5,
        max=5.0,
        step=0.5,
    ),
    "panic_factor": Slider(
        label="Panic Safety-Stock Factor",
        value=0.45,
        min=0.0,
        max=1.0,
        step=0.05,
    ),
}


def build_page() -> SolaraViz:
    model = SupplyChainModel(disruption_prob=0.12, rng=42)
    renderer = (
        SpaceRenderer(model, backend="matplotlib")
        .setup_structure(
            node_kwargs={"node_size": 30, "node_color": "#cccccc"},
            edge_kwargs={"edge_color": "#999999", "alpha": 0.6, "arrows": True},
        )
        .setup_agents(agent_portrayal)
    )
    renderer.render()

    return SolaraViz(
        model,
        renderer,
        components=[metrics_plot, status_panel],
        model_params=model_params,
        name="Supply-Chain Disruption Cascade",
    )


page = build_page()
