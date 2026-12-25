## What this model does and why I chose it
After building two grid based models (boltzmann_wealth and predator_prey), I wanted my third model to move off 2D grids and test Mesa 4's newer tools together.
So, I built a 3-tier supply chain with 3 suppliers, 4 hubs, and 8 retailers where each buyer has a primary and backup partner. When a supplier or hub goes offline, orders reroute and safety buffers rise, making it a clean way to study cascading stockouts while learning Mesa 4's experimental stack.

## Mesa 5 features used
1. Network + CellAgent to model the 3-tier supplier → hub → retailer graph and layered coordinates.
2. schedule_event() / schedule_recurring() so shipments arrive after stochastic lead times and outages end automatically.
3. Observable, @computed_property, and batch() so stress_level updates cleanly without intermediate noise.
4. DataRecorder and run_scenarios() to collect model metrics across 6 disruption levels × 5 seeds without DataCollector.
5. SolaraViz + SpaceRenderer to inspect how shocks spread across tiers as sliders change.

## What I learned (and observed)

![Supply-Chain Disruption Cascade Analysis](cascade_analysis.png)

This model taught me how to combine Mesa 4's event clock, reactive signals, DataRecorder, and ScenarioRunner in one deterministic simulation. Running 5 seeds per level from disruption_prob=0.00 to 0.25 over 80 steps showed how quickly dual-sourcing breaks under overlapping outages: fill rate dropped from 100.0% to 91.7%, peak stockouts climbed from 1.0 to 11.6 out of 15 nodes, and the bullwhip ratio grew from 1.00x to 22.62x.

## What was hard, what surprised me, and what I would do differently
SO, when i was inspecting the first sweep outputs I caught three real bugs in my own logic that I wouldn't have spotted from unit tests alone. First, I originally tracked in_transit only after a supplier shipped, so during an outage buyers forgot about queued orders and kept reordering the same shortage every step—blowing the bullwhip ratio up to 111,480x until I switched to tracking on_order at order time. Second, adding to self.backlog before checking on-hand stock caused stress_level to briefly flash "stockout" on every normal order (1,499 fake cascade events in 80 steps), and tiny 1e-15 float leftovers triggered false stockouts until I clamped values below 1e-9. On the Mesa 4 side, I was surprised that run_scenarios() passes a scenario= object while SolaraViz passes keyword arguments directly, so supporting both in __init__ kept one model class working everywhere. Next time, I'd add per-node tracking with track_agents() and save larger sweeps to DiskStore.

## How to run
```bash
# Single seeded run
python -m models.supply_chain_cascade.model

# 30-run ScenarioRunner sweep and chart generation
python -m models.supply_chain_cascade.run_scenarios

# Interactive SolaraViz dashboard
PYTHONPATH=. solara run models/supply_chain_cascade/app.py

# Tests
python -m pytest models/supply_chain_cascade/test_model.py -v
