"""Grid-based Predator-Prey (Wolf-Sheep-Grass) model built with Mesa 4."""

from pathlib import Path

from mesa import Model
from mesa.datacollection import DataCollector
from mesa.discrete_space import Cell, CellAgent, FixedAgent, OrthogonalVonNeumannGrid
from mesa.experimental.scenarios import Scenario


class PredatorPreyScenario(Scenario):
    """Input parameters for the predator-prey ecosystem simulation."""

    width: int = 20
    height: int = 20
    initial_sheep: int = 100
    initial_wolves: int = 50
    sheep_reproduce: float = 0.04
    wolf_reproduce: float = 0.05
    sheep_gain_from_food: float = 4.0
    wolf_gain_from_food: float = 20.0
    grass_regrowth_time: int = 30


class Animal(CellAgent):
    """Base class for mobile animals that spend energy, feed, and reproduce."""

    def __init__(
        self,
        model: Model,
        cell: Cell,
        energy: float,
        p_reproduce: float,
        energy_from_food: float,
    ) -> None:
        super().__init__(model)
        self.cell = cell
        self.energy = energy
        self.p_reproduce = p_reproduce
        self.energy_from_food = energy_from_food

    def move(self) -> None:
        """Move to a random neighboring cell."""
        self.cell = self.cell.neighborhood.select_random_cell()

    def feed(self) -> None:
        """Define how the animal gains energy in subclasses."""
        raise NotImplementedError("Subclasses must implement feed()")

    def spawn_offspring(self) -> None:
        """Split energy in half and place an offspring on the same cell."""
        self.energy /= 2
        self.__class__(
            self.model,
            self.cell,
            energy=self.energy,
            p_reproduce=self.p_reproduce,
            energy_from_food=self.energy_from_food,
        )

    def step(self) -> None:
        """Move, spend energy, try to feed, then either starve or reproduce."""
        self.move()
        self.energy -= 1
        self.feed()

        if self.energy < 0:
            self.remove()
        elif self.random.random() < self.p_reproduce:
            self.spawn_offspring()


class Sheep(Animal):
    """Prey agent that eats fully grown grass patches."""

    def feed(self) -> None:
        grass = next(
            (agent for agent in self.cell.agents if isinstance(agent, GrassPatch)),
            None,
        )
        if grass is not None and grass.fully_grown:
            self.energy += self.energy_from_food
            grass.get_eaten()


class Wolf(Animal):
    """Predator agent that hunts sheep on the same cell."""

    def feed(self) -> None:
        sheep_here = [agent for agent in self.cell.agents if isinstance(agent, Sheep)]
        if sheep_here:
            prey = self.random.choice(sheep_here)
            self.energy += self.energy_from_food
            prey.remove()


class GrassPatch(FixedAgent):
    """Stationary grass patch that regrows via Mesa's event scheduler."""

    def __init__(
        self,
        model: Model,
        cell: Cell,
        countdown: int,
        regrowth_time: int,
    ) -> None:
        super().__init__(model)
        self.cell = cell
        self.regrowth_time = regrowth_time
        self.fully_grown = countdown == 0
        self._regrow_event = None

        if not self.fully_grown:
            self._regrow_event = self.model.schedule_event(
                self.regrow, after=countdown
            )

    def regrow(self) -> None:
        """Mark the grass patch as fully grown again."""
        self.fully_grown = True
        self._regrow_event = None

    def get_eaten(self) -> None:
        """Consume the grass and schedule its regrowth safely."""
        if not self.fully_grown:
            return
        if self._regrow_event is not None:
            self._regrow_event.cancel()

        self.fully_grown = False
        self._regrow_event = self.model.schedule_event(
            self.regrow, after=self.regrowth_time
        )


class PredatorPreyModel(Model):
    """Wolf-Sheep-Grass model using event-scheduled regrowth on a torus grid."""

    def __init__(
        self,
        scenario: PredatorPreyScenario | type[PredatorPreyScenario] = PredatorPreyScenario,
        rng=None,
    ) -> None:
        super().__init__(rng=rng, scenario=scenario)
        scenario = self.scenario

        if scenario.width <= 0 or scenario.height <= 0:
            raise ValueError("Grid width and height must be positive")
        if scenario.initial_sheep < 0 or scenario.initial_wolves < 0:
            raise ValueError("Initial animal counts cannot be negative")
        if scenario.grass_regrowth_time <= 0:
            raise ValueError("grass_regrowth_time must be positive")
        if scenario.sheep_gain_from_food <= 0 or scenario.wolf_gain_from_food <= 0:
            raise ValueError("Food energy gains must be positive")
        if not (0.0 <= scenario.sheep_reproduce <= 1.0) or not (
            0.0 <= scenario.wolf_reproduce <= 1.0
        ):
            raise ValueError("Reproduction probabilities must be between 0 and 1")

        self.grid = OrthogonalVonNeumannGrid(
            (scenario.width, scenario.height),
            torus=True,
            random=self.random,
        )

        self.datacollector = DataCollector(
            model_reporters={
                "Sheep": lambda m: len(m.agents_by_type[Sheep]),
                "Wolves": lambda m: len(m.agents_by_type[Wolf]),
                "Grass": lambda m: len(
                    m.agents_by_type[GrassPatch].select(lambda g: g.fully_grown)
                ),
            }
        )

        all_cells = self.grid.all_cells.cells

        if scenario.initial_sheep > 0:
            Sheep.create_agents(
                self,
                scenario.initial_sheep,
                self.random.choices(all_cells, k=scenario.initial_sheep),
                energy=[
                    self.random.uniform(0, 2 * scenario.sheep_gain_from_food)
                    for _ in range(scenario.initial_sheep)
                ],
                p_reproduce=scenario.sheep_reproduce,
                energy_from_food=scenario.sheep_gain_from_food,
            )

        if scenario.initial_wolves > 0:
            Wolf.create_agents(
                self,
                scenario.initial_wolves,
                self.random.choices(all_cells, k=scenario.initial_wolves),
                energy=[
                    self.random.uniform(0, 2 * scenario.wolf_gain_from_food)
                    for _ in range(scenario.initial_wolves)
                ],
                p_reproduce=scenario.wolf_reproduce,
                energy_from_food=scenario.wolf_gain_from_food,
            )

        for cell in self.grid:
            fully_grown = self.random.choice([True, False])
            countdown = (
                0
                if fully_grown
                else self.random.randrange(1, scenario.grass_regrowth_time + 1)
            )
            GrassPatch(self, cell, countdown, scenario.grass_regrowth_time)

        self.datacollector.collect(self)

    def step(self) -> None:
        """Activate all sheep, then all wolves, and collect counts."""
        self.agents_by_type[Sheep].shuffle_do("step")
        self.agents_by_type[Wolf].shuffle_do("step")
        self.datacollector.collect(self)


def save_population_plot(
    results,
    output_path: Path,
    seed: int | None = None,
) -> None:
    """Save a line chart of Sheep, Wolves, and grown Grass over time."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(results.index, results["Sheep"], label="Sheep", linewidth=2)
    ax.plot(results.index, results["Wolves"], label="Wolves", linewidth=2)
    ax.plot(
        results.index,
        results["Grass"],
        label="Grown Grass Patches",
        linestyle="--",
        alpha=0.8,
    )
    title = "Predator-Prey Population Dynamics"
    if seed is not None:
        title += f" (seed={seed})"
    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_simulation(steps: int = 150, seed: int = 42) -> None:
    """Run the simulation via Mesa's event clock, print snapshots, and save a plot."""
    model = PredatorPreyModel(rng=seed)
    model.run_until(steps)

    results = model.datacollector.get_model_vars_dataframe()
    print(f"=== Predator-Prey Simulation (seed={seed}, steps={steps}) ===")
    print(results.iloc[::25].to_string())

    plot_path = Path(__file__).parent / "population_curve.png"
    save_population_plot(results, plot_path, seed=seed)
    print(f"\nSaved chart to: {plot_path}")


if __name__ == "__main__":
    run_simulation(steps=150, seed=42)