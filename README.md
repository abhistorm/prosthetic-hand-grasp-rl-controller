# Prosthetic Hand Grasp RL Controller

A reinforcement-learning controller, written from scratch in NumPy, that
learns to grasp simulated objects with a five-finger prosthetic hand:
choosing a grasp strategy (power grasp, precision pinch, tripod, lateral,
enveloping) and adapting grip force step by step so the object neither
slips out nor gets crushed.

> **Honest disclaimer:** this is a synthetic, physics-lite simulation built
> for learning and portfolio purposes. The hand model, object distributions,
> friction/slip/crush dynamics and sensor noise are invented and simplified.
> It is **not** a real prosthetic controller, has never touched hardware,
> and its numbers say nothing about performance on a physical hand.

## Why this problem is interesting

One fixed grip force cannot fit all objects. Squeeze hard enough to hold a
heavy, slippery bottle and you crush a wine glass; squeeze gently enough
for the glass and the bottle slides out. The controller must infer what it
is holding from noisy estimates, pick a grasp whose contact pattern suits
the object's shape and size, and react to measured slip during the lift.

## Simulation

- **Objects** (`src/objects.py`): six categories — fragile glass, soft
  fruit, slippery bottle, heavy tool, rigid box, small part — each a
  distribution over mass (0.03–1.8 kg), friction coefficient, crush
  threshold, size, shape and compliance.
- **Hand** (`src/hand.py`): five grasp strategies with different contact
  counts (2–5 fingers), force concentration (a pinch concentrates force
  ~3.5x more than an enveloping grasp, so it crushes fragile objects far
  more easily), size fit and shape match. Required holding force follows
  `F_req = m*g*load / (mu * contacts * contact_quality)`.
- **Episode** (`src/environment.py`): 10 control steps (close → lift →
  hold). Actual force tracks the commanded target with an actuator rate
  limit. Too little force during lift/hold causes slip, which degrades
  contact quality further; accumulated slip drops the object. Peak local
  force above the crush threshold accumulates damage until the object is
  crushed. Random tug disturbances transiently raise the load. Switching
  strategy mid-grasp is allowed but penalised and briefly weakens the hold.
- **Observations**: the controller never sees true parameters — only noisy
  estimates of mass, friction and crush threshold, plus shape, size, phase,
  a noisy slip measurement and its own current force/strategy.

## Method

- **Agent** (`src/agent.py`): linear function-approximation Q-learning,
  `Q(s,a) = phi(s) . W[:,a]`, over 40 actions (5 strategies x 8 target-force
  levels). Features include normalised estimates, one-hot bins, and physical
  ratios (current force vs estimated required force, vs estimated crush
  limit). Training uses semi-gradient Q(lambda) with Watkins eligibility
  traces, epsilon-greedy exploration with exponential decay, 30,000 episodes.
- **Domain randomisation**: the main agent trains on the full wide object
  distributions with full sensor noise and disturbances. An ablation agent
  trains on narrow, near-nominal objects with low noise, to test whether
  randomisation helps on the wide held-out set.
- **Baselines** (`src/baselines.py`): fixed-force power grasp at 9 N for
  every object; a random strategy/force per episode; and a stronger
  open-loop physics heuristic that sets force from the estimated
  mass/friction with a safety factor and a crush cap (same noisy estimates
  as the RL agent, but no strategy choice and no slip feedback).
- **Evaluation** (`src/evaluation.py`): 600 held-out objects (100 per
  category, seed 999, never trained on), paired environment seeds across
  policies. A separate 240-object validation set tracks the learning curve.

## Results (held-out, 600 objects)

Exact numbers from `results/results.json`, produced by
`scripts/run_experiment.py` (seeded, reproducible):

| Controller | Success | Drop | Crush | Fragile crush* | Significant slip | Mean energy | Mean peak force |
|---|---|---|---|---|---|---|---|
| **RL + domain randomisation** | **0.9867** | 0.0117 | 0.0017 | 0.0050 | 0.0400 | 76.8 | 9.03 N |
| RL, no randomisation (ablation) | 0.9833 | 0.0133 | 0.0033 | 0.0100 | 0.1083 | 69.4 | 8.47 N |
| Physics heuristic (open loop) | 0.9683 | 0.0317 | 0.0000 | 0.0000 | 0.0967 | 49.1 | 5.26 N |
| Fixed force 9 N (power grasp) | 0.8167 | 0.0350 | 0.1483 | 0.4450 | 0.0733 | 78.3 | 9.00 N |
| Random strategy + force | 0.4500 | 0.3900 | 0.1600 | 0.3950 | 0.4317 | 31.5 | 6.97 N |

\* Crush rate restricted to the fragile-glass and soft-fruit categories
(200 objects).

Reading the table honestly:

- The RL controller has the highest success rate, mainly because it reacts
  to slip: its significant-slip rate (4.0%) is well below the heuristic's
  (9.7%) and the no-randomisation ablation's (10.8%), and it drops the
  fewest objects.
- Domain randomisation helps modestly on this setup: +0.34 points of
  success over the ablation and much less slip, at the cost of more energy.
  The ablation still does well because its narrow training ranges overlap
  the test distribution.
- The physics heuristic is a strong baseline: it never crushes anything
  and uses ~36% less energy than RL, but drops more objects (no feedback).
  RL buys its extra success with force margin, i.e. energy.
- Fixed 9 N force crushes 44.5% of fragile objects. The sweep below shows
  no single fixed force does well: best fixed force (7 N) reaches 88.3%
  success, still ~10 points below RL.

Success by category (RL + domain randomisation): fragile glass 0.99,
soft fruit 1.00, slippery bottle 1.00, heavy tool 0.94, rigid box 0.99,
small part 1.00. Heavy tools are the hardest category for every controller.

![Learning curve](docs/images/learning_curve.png)
![Success by category](docs/images/success_by_category.png)
![Force traces](docs/images/force_traces.png)
![Slip vs crush tradeoff](docs/images/slip_crush_tradeoff.png)

The force traces show the learned behaviour: a gentle enveloping grasp for
the fragile glass, a firm enveloping grasp for the heavy slippery bottle,
and a power grasp for the heavy tool — each staying between the (hidden)
required force and the (hidden) crush-safe limit.

## How to run

```bash
pip install -r requirements.txt   # numpy, matplotlib only
python3 scripts/run_experiment.py # trains both agents, evaluates, ~3-4 min
python3 -m unittest discover -s tests -v   # 42 tests
```

`run_experiment.py` rewrites `results/results.json` and the four figures in
`docs/images/` from the actual run. Use `--episodes` for a shorter run.

## Project layout

```
src/objects.py      object categories and sampling (domain randomisation)
src/hand.py         grasp strategies, contact/force physics
src/environment.py  episode simulation: slip, crush, disturbances, rewards
src/agent.py        feature encoder + linear Q(lambda) agent + training
src/baselines.py    fixed-force, random and physics-heuristic controllers
src/evaluation.py   paired held-out evaluation and metrics
src/plotting.py     figures from experiment data
scripts/run_experiment.py
tests/              42 unit tests (unittest)
results/results.json
docs/images/        learning curve, per-category bars, force traces, tradeoff
```

## Limitations

- The physics is invented and heavily simplified: no real finger kinematics,
  no contact geometry, no object rotation, scalar slip/damage variables.
- Object categories and parameter ranges are hand-chosen; the near-perfect
  success rates reflect a learnable simulation, not real-world difficulty.
- Linear Q-function approximation with hand-designed features; no neural
  network, no image/tactile sensing, no sim-to-real transfer of any kind.
- Energy is a proxy (force x contacts x time), not measured actuator work.
- A single training seed; small differences (e.g. the randomisation
  ablation gap) should be read as indicative, not statistically established.

## License

MIT — see [LICENSE](LICENSE).
