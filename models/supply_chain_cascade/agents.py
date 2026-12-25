"""Supply-chain node agents on a Mesa 4 Network using reactive signals."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from mesa.discrete_space import CellAgent
from mesa.experimental.mesa_signals import HasEmitters, Observable, computed_property

if TYPE_CHECKING:
    from mesa.discrete_space import Cell

    from .model import SupplyChainModel

EPS = 1e-9


class Tier(StrEnum):
    SUPPLIER = "supplier"
    HUB = "hub"
    RETAILER = "retailer"


class SupplyNode(CellAgent, HasEmitters):
    """A single supplier, regional hub, or retailer in the supply network."""

    inventory = Observable(fallback_value=0.0)
    on_order = Observable(fallback_value=0.0)
    backlog = Observable(fallback_value=0.0)
    disrupted = Observable(fallback_value=False)
    last_order = Observable(fallback_value=0.0)

    def __init__(
        self,
        model: SupplyChainModel,
        cell: Cell,
        node_id: str,
        tier: Tier,
        target_stock: float,
        capacity: float,
    ) -> None:
        super().__init__(model)
        self.cell = cell
        self.node_id = node_id
        self.tier = tier
        self.target_stock = target_stock
        self.capacity = capacity

        self.inventory = target_stock
        self.on_order = 0.0
        self.backlog = 0.0
        self.disrupted = False
        self.last_order = 0.0

        self.pending_orders: list[tuple[SupplyNode, float]] = []
        self.step_demand = 0.0
        self.step_fulfilled = 0.0

    @computed_property
    def inventory_position(self) -> float:
        """Net stock: on-hand plus open upstream orders minus backlog."""
        return self.inventory + self.on_order - self.backlog

    @computed_property
    def stress_level(self) -> str:
        """Live health state updated automatically when observables change."""
        if self.disrupted:
            return "disrupted"
        if self.backlog > EPS or self.inventory <= EPS:
            return "stockout"
        if self.inventory < 0.35 * self.target_stock:
            return "strained"
        return "healthy"

    def produce(self) -> None:
        """Replenish raw stock up to capacity and clear waiting hub orders."""
        if self.disrupted:
            return
        self.inventory = min(self.inventory + self.capacity, self.target_stock * 1.5)
        self._ship_pending()

    def serve_demand(self, demand: float) -> None:
        """Fulfill daily retail demand and add any shortfall to backlog."""
        self.step_demand = demand
        self.step_fulfilled = min(self.inventory, demand)

        needed = demand + self.backlog
        shipped = min(self.inventory, needed)
        new_inv = self.inventory - shipped
        new_backlog = needed - shipped
        with self.batch():
            self.inventory = 0.0 if new_inv <= EPS else new_inv
            self.backlog = 0.0 if new_backlog <= EPS else new_backlog

    def place_order(self) -> float:
        """Order up to target stock, rerouting around disrupted suppliers."""
        upstream = self.model.upstream_map[self.node_id]
        if self.disrupted or not upstream:
            self.last_order = 0.0
            return 0.0

        healthy = [node for node in upstream if not node.disrupted]
        disrupted_share = 1.0 - len(healthy) / len(upstream)

        # Buyers inflate safety buffers when upstream partners go down
        order_up_to = self.target_stock * (
            1.0 + self.model.panic_factor * disrupted_share
        )
        qty = max(0.0, order_up_to - self.inventory_position)
        self.last_order = qty
        if qty <= EPS:
            return 0.0

        # Track open orders immediately to avoid double-ordering during outages
        self.on_order += qty
        targets = healthy or upstream
        share = qty / len(targets)
        for supplier in targets:
            supplier.accept_order(self, share)
        return qty

    def accept_order(self, buyer: SupplyNode, qty: float) -> None:
        """Fulfill immediately if stock allows; only unshipped remainder enters backlog."""
        self.pending_orders.append((buyer, qty))
        if self.disrupted or self.inventory <= EPS:
            self.backlog = sum(q for _, q in self.pending_orders)
        else:
            self._ship_pending()

    def _ship_pending(self) -> None:
        """Dispatch available stock to queued buyers with stochastic transit time."""
        if self.disrupted or not self.pending_orders or self.inventory <= EPS:
            return

        available = self.inventory
        dispatches: list[tuple[SupplyNode, float]] = []
        still_waiting: list[tuple[SupplyNode, float]] = []

        for buyer, qty in self.pending_orders:
            if available <= EPS:
                still_waiting.append((buyer, qty))
                continue
            sent = min(available, qty)
            available -= sent
            dispatches.append((buyer, sent))
            if qty - sent > EPS:
                still_waiting.append((buyer, qty - sent))

        self.pending_orders = still_waiting
        new_backlog = sum(q for _, q in still_waiting)

        with self.batch():
            self.inventory = 0.0 if available <= EPS else available
            self.backlog = 0.0 if new_backlog <= EPS else new_backlog

        for buyer, sent in dispatches:
            self.model.schedule_event(
                buyer.receive_shipment,
                after=self.model.sample_lead_time(),
                function_args=[sent],
            )

    def receive_shipment(self, qty: float) -> None:
        """Arrival callback scheduled on the model's event clock."""
        rem_order = self.on_order - qty
        with self.batch():
            self.on_order = 0.0 if rem_order <= EPS else rem_order
            self.inventory += qty
        self._ship_pending()

    def disrupt(self, duration: float) -> None:
        """Take the node offline and schedule automatic recovery."""
        if self.disrupted:
            return
        self.disrupted = True
        self.model.schedule_event(self.recover, after=duration)

    def recover(self) -> None:
        """Bring the node back online and resume shipping queued orders."""
        self.disrupted = False
        self._ship_pending()
