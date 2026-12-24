"""Grid-based Boltzmann wealth exchange model built with Mesa 4."""

from mesa import Model
from mesa.datacollection import DataCollector
from mesa.discrete_space import CellAgent, OrthogonalMooreGrid
from mesa.experimental.scenarios import Scenario


class WealthScenario(Scenario):
    """Input parameters for a single wealth simulation run."""

    n: int = 50
    width: int = 10
    height: int = 10
    initial_wealth: int = 1


class MoneyAgent(CellAgent):
    """Agent that moves to a neighboring cell and gives 1 unit to a cellmate."""

    def __init__(self, model: Model, cell, initial_wealth: int = 1) -> None:
        super().__init__(model)
        self.cell = cell
        self.wealth = initial_wealth

    def move(self) -> None:
        """Move to a random cell in the current neighborhood."""
        self.cell = self.cell.neighborhood.select_random_cell()

    def give_money(self) -> None:
        """Transfer 1 unit of wealth to another random agent in the same cell."""
        cellmates = [agent for agent in self.cell.agents if agent is not self]
        if not cellmates:
            return

        recipient = self.random.choice(cellmates)
        recipient.wealth += 1
        self.wealth -= 1

    def step(self) -> None:
        """Move once, then give money if the agent still has wealth."""
        self.move()
        if self.wealth > 0:
            self.give_money()


class WealthModel(Model):
    """Wealth exchange model tracking inequality metrics over time."""

    def __init__(
        self,
        scenario: WealthScenario | type[WealthScenario] = WealthScenario,
        rng=None,
    ) -> None:
        super().__init__(rng=rng, scenario=scenario)
        scenario = self.scenario

        if scenario.n <= 0:
            raise ValueError("n must be positive")
        if scenario.initial_wealth < 0:
            raise ValueError("initial_wealth cannot be negative")

        self.num_agents = scenario.n
        self.grid = OrthogonalMooreGrid(
            (scenario.width, scenario.height),
            random=self.random,
        )

        self.datacollector = DataCollector(
            model_reporters={
                "Gini": "gini",
                "ZeroWealth": "zero_wealth_count",
                "MaxWealth": "max_wealth",
            },
            agent_reporters={"Wealth": "wealth"},
        )

        start_cells = self.random.choices(
            self.grid.all_cells.cells,
            k=self.num_agents,
        )
        MoneyAgent.create_agents(
            self,
            self.num_agents,
            start_cells,
            initial_wealth=scenario.initial_wealth,
        )
        self.datacollector.collect(self)

    def step(self) -> None:
        """Advance all agents in random order and record model metrics."""
        self.agents.shuffle_do("step")
        self.datacollector.collect(self)

    @property
    def gini(self) -> float:
        """Calculate the Gini coefficient (0 = equal, approaches 1 as inequality grows)."""
        wealths = sorted(agent.wealth for agent in self.agents)
        total = sum(wealths)
        if not wealths or total == 0:
            return 0.0

        n = len(wealths)
        weighted_sum = sum(w * (n - i) for i, w in enumerate(wealths))
        return 1 + (1 / n) - 2 * (weighted_sum / (n * total))

    @property
    def zero_wealth_count(self) -> int:
        """Count how many agents currently have zero wealth."""
        return sum(1 for agent in self.agents if agent.wealth == 0)

    @property
    def max_wealth(self) -> int:
        """Return the highest wealth held by any single agent."""
        return max((agent.wealth for agent in self.agents), default=0)


def run_simulation(
    steps: int = 100,
    initial_wealth: int = 1,
    seed: int | None = None,
) -> None:
    """Run the wealth model and print snapshots every 20 steps."""
    scenario = WealthScenario(
        n=50,
        width=10,
        height=10,
        initial_wealth=initial_wealth,
        rng=seed,
    )
    model = WealthModel(scenario=scenario)

    for _ in range(steps):
        model.step()

    results = model.datacollector.get_model_vars_dataframe()
    expected_total = scenario.n * scenario.initial_wealth
    actual_total = sum(agent.wealth for agent in model.agents)

    print(f"=== initial_wealth={initial_wealth}, seed={seed} ({steps} steps) ===")
    print(results.iloc[::20].to_string())
    print(f"Wealth conservation check: {actual_total} / {expected_total}\n")


if __name__ == "__main__":
    run_simulation(steps=100, initial_wealth=1, seed=42)
    run_simulation(steps=100, initial_wealth=3, seed=42)