"""Smoke and invariant tests for the supply-chain disruption cascade model."""

from __future__ import annotations

import pandas as pd
import pytest
from mesa.experimental.scenarios import RunConfiguration, Scenario, run_scenarios
from mesa.visualization import SpaceRenderer

from models.supply_chain_cascade import app
from models.supply_chain_cascade.model import SupplyChainModel


def test_seeded_determinism():
    """Identical seeds produce identical trajectories; different seeds diverge."""
    m1 = SupplyChainModel(disruption_prob=0.12, rng=42)
    m2 = SupplyChainModel(disruption_prob=0.12, rng=42)
    m3 = SupplyChainModel(disruption_prob=0.12, rng=99)

    m1.run_for(40)
    m2.run_for(40)
    m3.run_for(40)

    df1 = m1.data_recorder.get_table_dataframe("model_metrics")
    df2 = m2.data_recorder.get_table_dataframe("model_metrics")
    df3 = m3.data_recorder.get_table_dataframe("model_metrics")

    pd.testing.assert_frame_equal(df1, df2)
    assert m1.cascade_events == m2.cascade_events
    assert not df1.equals(df3)


def test_reactive_stress_signals_and_batching():
    """Computed stress_level updates reactively and counts one cascade per transition."""
    model = SupplyChainModel(disruption_prob=0.0, rng=42)
    supplier = model.suppliers[0]
    retailer = model.retailers[0]

    assert supplier.stress_level == "healthy"
    assert model.cascade_events == 0

    supplier.disrupt(duration=3.0)
    assert supplier.stress_level == "disrupted"
    assert model.cascade_events == 1

    # Exceeding retailer stock updates inventory and backlog inside batch()
    retailer.serve_demand(retailer.inventory + 20.0)
    assert retailer.inventory == 0.0
    assert retailer.backlog == pytest.approx(20.0)
    assert retailer.stress_level == "stockout"
    assert model.cascade_events == 2


def test_disruption_reroutes_orders_and_recovers():
    """Hubs reroute orders to healthy suppliers, and disrupted nodes recover on schedule."""
    model = SupplyChainModel(disruption_prob=0.0, rng=42)
    s0 = model.nodes_by_id["S0"]
    h0 = model.nodes_by_id["H0"]

    s0.disrupt(duration=4.0)
    h0.inventory = 10.0
    ordered = h0.place_order()

    assert ordered > 0.0
    assert h0.on_order == pytest.approx(ordered)
    assert s0.pending_orders == []

    model.run_for(5)
    assert s0.disrupted is False


def test_no_disruptions_preserves_invariants():
    """Without shocks, fill rate stays high and node quantities never go negative."""
    model = SupplyChainModel(disruption_prob=0.0, rng=7)
    model.run_for(50)

    assert model.active_disruptions == 0
    assert model.fill_rate >= 0.98
    for node in model.nodes_by_id.values():
        assert node.inventory >= 0.0
        assert node.on_order >= 0.0
        assert node.backlog >= 0.0


def test_scenario_runner_and_solara_components():
    """Model works end-to-end with ScenarioRunner and SolaraViz components."""
    scenarios = [
        Scenario(disruption_prob=0.0, rng=1, scenario_id=0, replication_id=0),
        Scenario(disruption_prob=0.15, rng=2, scenario_id=1, replication_id=0),
    ]
    cfg = RunConfiguration(model_class=SupplyChainModel, until=15)
    store = run_scenarios(scenarios, cfg, progress=False)

    assert len(store.succeeded()) == 2
    for run_id in store.succeeded():
        df = store.retrieve_output(run_id)["model_metrics"]
        assert len(df) == 16

    model = SupplyChainModel(disruption_prob=0.12, rng=42)
    renderer = (
        SpaceRenderer(model, backend="matplotlib")
        .setup_structure()
        .setup_agents(app.agent_portrayal)
    )
    renderer.render()
    model.run_for(10)
    renderer.render()
    assert app.status_panel(model) is not None
    assert app.metrics_plot(model) is not None
