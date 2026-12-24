## What this model does and why I chose it
I started with the classic Boltzmann wealth model so I could learn how Mesa 4 models are structured from scratch.I wrote a simplified version that compares starting everyone with 1 coin versus 3 coins over 100 steps.I picked it because it connects directly to distributions and data collection, which makes it easy to verify mathematically.

## Mesa 4 features used
1. Scenario to hold parameters (n, width, height, initial_wealth) and the random seed (rng).
2. OrthogonalMooreGrid and CellAgent for grid movement via cell.neighborhood.select_random_cell().
3. create_agents() and shuffle_do("step") for spawning agents and activating them in random order.
4. DataCollector to record model-level metrics (Gini, ZeroWealth, MaxWealth) and agent-level wealth at every step.

## What I learned (and observed)
Building and running this model helped me see how Mesa 4 wires grids, agents, random seeds, and data collection together. Even though every trade is random and fair, inequality shoots up quickly. With seed=42 over 100 steps, starting at initial_wealth=1 pushed the Gini coefficient from 0.0 up to a peak of 0.7232 (ending at 0.6344) with 23 out of 50 agents broke.On the modeling side, running a paired seed=42 test showed that higher starting wealth (3 vs 1) noticeably reduces the number of agents hitting zero wealth (12 vs 23 at step 100) and lowers the final Gini (0.5765 vs 0.6344).

## What was hard, what surprised me, and what I would do differently
Well, what surprised me most was how small a working Mesa 4 model actually is once you understand CellAgent and Scenario. I was  by how fast nearly half the agents went broke (22 out of 50 agents already had 0 wealth by step 20 when starting with 1 coin) and how much the Gini fluctuated up and down rather than smoothly climbing.

## How to run
```bash
python models/boltzmann_wealth/model.py
