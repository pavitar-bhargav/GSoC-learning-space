"""Multi-tier supply-chain disruption cascade model on Mesa 4."""

from __future__ import annotations

from collections import deque

import networkx as nx
import numpy as np
from mesa import Model
from mesa.discrete_space import Network
from mesa.experimental.data_collection import DataRecorder
from mesa.experimental.mesa_signals import ObservableSignals
from mesa.experimental.scenarios import Scenario
from mesa.time.events import Priority, Schedule

from .agents import SupplyNode, Tier


def build_supply_graph(
    n_suppliers: int = 3,
    n_hubs: int = 4,
    n_retailers: int = 8,
) -> tuple[nx.DiGraph, dict[str, tuple[float, float]]]:
    """Build a 3-tier supply DAG with dual-sourcing links and layered positions."""
    graph = nx.DiGraph()
    layout: dict[str, tuple[float, float]] = {}

    tiers = [
        (Tier.SUPPLIER, [f"S{i}" for i in range(n_suppliers)], 2.0),
        (Tier.HUB, [f"H{i}" for i in range(n_hubs)], 1.0),
        (Tier.RETAILER, [f"R{i}" for i in range(n_retailers)], 0.0),
    ]
    for tier, names, y in tiers:
        step_x = 1.0 / max(1, len(names) - 1)
        for i, name in enumerate(names):
            x = 0.5 if len(names) == 1 else i * step_x
            graph.add_node(name, tier=tier)
            layout[name] = (x, y)

    suppliers, hubs, retailers = tiers[0][1], tiers[1][1], tiers[2][1]

    # Each hub and retailer gets a primary and backup upstream partner
    for i, hub in enumerate(hubs):
        graph.add_edge(suppliers[i % n_suppliers], hub)
        if n_suppliers > 1:
            graph.add_edge(suppliers[(i + 1) % n_suppliers], hub)

    for i, retailer in enumerate(retailers):
        graph.add_edge(hubs[i % n_hubs], retailer)
        if n_hubs > 1:
            graph.add_edge(hubs[(i + 1) % n_hubs], retailer)

    return graph, layout


class SupplyChainModel(Model):
    """3-tier supply chain combining Network, events, mesa_signals, and DataRecorder."""

    def __init__(
        self,
        n_suppliers: int = 3,
        n_hubs: int = 4,
        n_retailers: int = 8,
        disruption_prob: float = 0.08,
        disruption_duration: float = 5.0,
        base_lead_time: float = 2.0,
        mean_demand: float = 10.0,
        demand_std: float = 2.0,
        panic_factor: float = 0.45,
        rng: int | np.random.Generator | None = None,
        scenario: Scenario | None = None,
    ) -> None:
        if scenario is not None:
            super().__init__(scenario=scenario)
            n_suppliers = getattr(scenario, "n_suppliers", n_suppliers)
            n_hubs = getattr(scenario, "n_hubs", n_hubs)
            n_retailers = getattr(scenario, "n_retailers", n_retailers)
            disruption_prob = getattr(scenario, "disruption_prob", disruption_prob)
            disruption_duration = getattr(
                scenario, "disruption_duration", disruption_duration
            )
            base_lead_time = getattr(scenario, "base_lead_time", base_lead_time)
            mean_demand = getattr(scenario, "mean_demand", mean_demand)
            demand_std = getattr(scenario, "demand_std", demand_std)
            panic_factor = getattr(scenario, "panic_factor", panic_factor)
        else:
            super().__init__(rng=rng)

        self.disruption_prob = disruption_prob
        self.disruption_duration = disruption_duration
        self.base_lead_time = base_lead_time
        self.mean_demand = mean_demand
        self.demand_std = demand_std
        self.panic_factor = panic_factor

        self.graph, self.layout = build_supply_graph(n_suppliers, n_hubs, n_retailers)
        self.grid = Network(self.graph, random=self.random, layout=self.layout)

        total_demand = n_retailers * mean_demand
        supplier_cap = (total_demand / max(1, n_suppliers)) * 1.25
        targets = {
            Tier.SUPPLIER: (supplier_cap * 2.5, supplier_cap),
            Tier.HUB: ((total_demand / max(1, n_hubs)) * (base_lead_time + 2.2), 0.0),
            Tier.RETAILER: (mean_demand * (base_lead_time + 1.8), 0.0),
        }

        self.nodes_by_id: dict[str, SupplyNode] = {}
        self.suppliers: list[SupplyNode] = []
        self.hubs: list[SupplyNode] = []
        self.retailers: list[SupplyNode] = []
        self.cascade_events = 0

        for cell in self.grid.all_cells:
            node_id = str(cell.coordinate)
            tier = self.graph.nodes[node_id]["tier"]
            target_stock, capacity = targets[tier]

            node = SupplyNode(self, cell, node_id, tier, target_stock, capacity)
            # Prime computed_property so it subscribes to its dependencies at t=0
            _ = node.stress_level
            node.observe(
                "stress_level", ObservableSignals.CHANGED, self._on_stress_change
            )

            self.nodes_by_id[node_id] = node
            if tier is Tier.SUPPLIER:
                self.suppliers.append(node)
            elif tier is Tier.HUB:
                self.hubs.append(node)
            else:
                self.retailers.append(node)

        self.upstream_map: dict[str, list[SupplyNode]] = {
            nid: [self.nodes_by_id[p] for p in self.graph.predecessors(nid)]
            for nid in self.nodes_by_id
        }

        self.total_demand = 0.0
        self.total_fulfilled = 0.0
        self.retail_orders_step = 0.0
        self.hub_orders_step = 0.0
        self._demand_window: deque[float] = deque(maxlen=25)
        self._hub_order_window: deque[float] = deque(maxlen=25)

        # Asynchronous shock checks run on the event clock between daily steps
        self.shock_generator = self.schedule_recurring(
            self._maybe_trigger_disruption,
            Schedule(interval=1.0, start=1.5),
            priority=Priority.HIGH,
        )

        # Attribute name matches ScenarioRunner's default data_recorder_attr_name
        self.data_recorder = DataRecorder(self)
        self.data_registry.track_model(
            self,
            "model_metrics",
            [
                "fill_rate",
                "active_disruptions",
                "stockout_nodes",
                "total_inventory",
                "total_backlog",
                "retail_orders_step",
                "hub_orders_step",
                "bullwhip_ratio",
                "cascade_events",
            ],
        ).record(self.data_recorder)

    def _on_stress_change(self, signal) -> None:
        old = signal.additional_kwargs.get("old")
        new = signal.owner.stress_level
        severe = ("stockout", "disrupted")
        if new in severe and old not in severe:
            self.cascade_events += 1

    def sample_lead_time(self) -> float:
        low = max(0.25, self.base_lead_time * 0.7)
        high = max(low + 0.1, self.base_lead_time * 1.3)
        return float(self.rng.uniform(low, high))

    def _maybe_trigger_disruption(self) -> None:
        if self.disruption_prob <= 0.0 or self.rng.random() >= self.disruption_prob:
            return
        candidates = [n for n in (*self.suppliers, *self.hubs) if not n.disrupted]
        if not candidates:
            return
        target = candidates[int(self.rng.integers(len(candidates)))]
        duration = float(
            self.rng.uniform(
                max(1.0, self.disruption_duration * 0.6),
                max(1.5, self.disruption_duration * 1.4),
            )
        )
        target.disrupt(duration)

    def step(self) -> None:
        for supplier in self.suppliers:
            supplier.produce()

        step_demand = 0.0
        step_fulfilled = 0.0
        for retailer in self.retailers:
            demand = float(max(0.0, self.rng.normal(self.mean_demand, self.demand_std)))
            retailer.serve_demand(demand)
            step_demand += retailer.step_demand
            step_fulfilled += retailer.step_fulfilled

        self.total_demand += step_demand
        self.total_fulfilled += step_fulfilled

        self.retail_orders_step = sum(r.place_order() for r in self.retailers)
        self.hub_orders_step = sum(h.place_order() for h in self.hubs)

        self._demand_window.append(step_demand)
        self._hub_order_window.append(self.hub_orders_step)

    @property
    def fill_rate(self) -> float:
        return (
            1.0
            if self.total_demand <= 0.0
            else self.total_fulfilled / self.total_demand
        )

    @property
    def active_disruptions(self) -> int:
        return sum(n.disrupted for n in self.nodes_by_id.values())

    @property
    def stockout_nodes(self) -> int:
        return sum(n.stress_level == "stockout" for n in self.nodes_by_id.values())

    @property
    def total_inventory(self) -> float:
        return sum(n.inventory for n in self.nodes_by_id.values())

    @property
    def total_backlog(self) -> float:
        return sum(n.backlog for n in self.nodes_by_id.values())

    @property
    def bullwhip_ratio(self) -> float:
        """Rolling order variance amplification from retailers to regional hubs."""
        if len(self._demand_window) < 3:
            return 1.0
        demand_var = float(np.var(self._demand_window))
        if demand_var < 1e-6:
            return 1.0
        return float(np.var(self._hub_order_window)) / demand_var


if __name__ == "__main__":
    model = SupplyChainModel(disruption_prob=0.12, rng=42)
    model.run_for(80)
    df = model.data_recorder.get_table_dataframe("model_metrics")
    print("=== Supply-Chain Disruption Cascade (seed=42, t=80) ===")
    print(df.iloc[::10].to_string())
    print(
        f"\nFill rate: {model.fill_rate:.1%} | "
        f"Cascade events: {model.cascade_events} | "
        f"Bullwhip: {model.bullwhip_ratio:.2f}x"
    )
