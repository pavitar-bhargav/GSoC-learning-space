# Predator-Prey Model

## What this model does and why I chose it
After building the Boltzmann Wealth model, I wanted a richer simulation with three agent types (Sheep, Wolf, and GrassPatch) and a real chart output. So, I built a Wolf–Sheep–Grass ecosystem model, it helps me to practice Mesa 4's event scheduler (schedule_event and run_until) alongside FixedAgent and agents_by_type.It also gave me a way to generate and inspect a real population curve.

## Mesa 4 features used
1. Scenario with rng support (PredatorPreyModel(rng=42)) and input validation.
2. OrthogonalVonNeumannGrid (torus=True) with CellAgent (Sheep, Wolf) and FixedAgent (GrassPatch).
3. agents_by_type[...].shuffle_do("step") for staged random activation and agent.remove() for starvation/predation.
4. schedule_event(), model.run_until(150), and DataCollector for event-driven grass regrowth and population tracking.

## What I learned (and observed)
Building this model taught me how Mesa 4 combines regular stepping with discrete-event scheduling via run_until(). On the modeling side, with seed=42 and the default starting counts (100 sheep, 50 wolves, 185 grown grass patches), the ecosystem collapsed instead of oscillating. Wolves quickly over-hunted the sheep—by step 25, sheep fell to 5 while wolves peaked at 56. Sheep went extinct by step 75, wolves starved to 0 by step 100.

![Predator-Prey Population Dynamics](population_curve.png)

## What was hard, what surprised me, and what I would do differently
I expected wolf and sheep numbers to bounce up and down in steady waves, so seeing total extinction by step 100 surprised me. While reviewing the code, I realized an empty feed() method on the base Animal class would silently do nothing if a subclass forgot to override it, so changing it to raise NotImplementedError made the base class safer.The trickiest part to wrap my head around was event priority (step() running before regrow() at the same timestamp). Next time, I'd sweep across different wolf counts and try Mesa 4's DataRecorder.

## How to run
```bash
python models/predator_prey/model.py
