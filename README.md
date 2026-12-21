# mapelites

> **Quality-Diversity search — illuminate the space, don't just optimize it.**
> Ordinary optimization returns one best solution. MAP-Elites returns a whole
> **archive**: the highest-fitness solution found in *every* cell of a behavior
> space, so you get a diverse map of high-performing solutions instead of a
> single point. Validated on a known domain — it wins on coverage *and* quality
> where the usual methods win only one. numpy, deterministic.

```python
import numpy as np
from mapelites import Archive, map_elites

arch = Archive(bounds=[(-1, 1), (-1, 1)], bins=10)     # 2-D behavior grid
res = map_elites(
    evaluate=lambda g: (-float(np.sum(g[2:]**2)), g[:2]),   # (fitness, descriptor)
    init_solution=lambda rng: rng.uniform(-1, 1, 6),
    mutate=lambda g, rng: np.clip(g + 0.1*rng.standard_normal(6), -1, 1),
    archive=arch, iterations=5000, rng=np.random.default_rng(0))

res.coverage        # fraction of behavior cells filled
arch.elites()       # the diverse, high-fitness solutions
arch.best()         # ...and still the single best if you want it
```

## Why quality-diversity

A single optimum tells you *one* way to do well and nothing about the rest of the
space. Quality-Diversity keeps the best solution per **behavior** — a low-dim
descriptor of *what* a solution does — so you end up with a portfolio of diverse,
high-performing options and a picture of the achievable tradeoffs. Those diverse
solutions are also the stepping stones that let search escape local optima.

The loop is: pick a random elite, mutate it, evaluate to get `(fitness,
descriptor)`, and keep it if it beats its cell's incumbent. The archive is
elitist, so coverage and total quality only ever rise.

## What the honest study shows

`mapelites demo` — a sphere domain where the first two genes *are* the behavior,
so every cell has the same reachable optimum (fitness 0). That cleanly separates
**coverage** (fill the space) from **quality** (reach fitness 0 *within* a cell):

| method | coverage | mean fitness | what you get |
|---|---|---|---|
| **MAP-Elites** | **1.00** | **−0.008** | **diversity *and* quality** |
| random search | 1.00 | −0.238 | diversity, no quality |
| hill-climber | 0.01 | −0.000 | quality, one cell |

MAP-Elites is the only one that gets both — it fills every cell *and* optimizes
inside each to near the optimum. Random search covers the space but leaves the
quality genes random; a hill-climber nails the fitness but collapses to a single
behavior. And the archive is **elitist**: its coverage and QD-score are monotone
non-decreasing over the whole run.

## Install

```bash
pip install -e .        # needs numpy
mapelites demo
```

## API

| Symbol | Purpose |
|---|---|
| `Archive(bounds, bins)` | Grid over behavior space; `.add(genome, fitness, descriptor)`, `.coverage()`, `.qd_score(offset)`, `.elites()`, `.best()`. |
| `map_elites(evaluate, init_solution, mutate, archive, iterations, ...) -> QDResult` | The QD loop; `.coverage`, `.mean_fitness`, `.coverage_curve`, `.qd_curve`. |
| `random_search`, `hill_climb` | The baselines the demo contrasts against. |
| `AntiArchive()` | Record validated-null / regressed cells to skip re-exploring them. |
| `validate.run_scenarios()` | The full honest study + control pass/fail. |

You provide `evaluate(genome) -> (fitness, descriptor)`, `init_solution(rng) ->
genome`, and `mutate(genome, rng) -> genome`. Genomes are numpy arrays.

## Guarantees (each mapped to a test)

- **The archive is elitist** — a worse solution never replaces an incumbent; a
  better one does (`ArchiveTests`).
- **MAP-Elites fills the space and optimizes within cells** — coverage > 0.85,
  mean fitness near the per-cell optimum (`QDLoop`, `Scenarios`).
- **It beats random on quality and the optimizer on coverage** (`Scenarios`).
- **Coverage and QD-score are monotone; the run is deterministic** (`QDLoop`).

## Limitations

- **You must define a good behavior descriptor.** The archive is only as
  meaningful as the axes you chose — a bad descriptor illuminates the wrong thing.
- **Grid archives suffer the curse of dimensionality.** This is a simple binned
  archive; for high-dimensional behavior spaces you'd want CVT-MAP-Elites
  (Voronoi cells) — not implemented here.
- **Mutation-driven search** — quality inside a cell is only as good as your
  `mutate` operator; a weak mutation explores slowly.
- **Validated on a smooth synthetic domain.** Real domains have deceptive fitness
  and correlated behavior/quality; treat the demo numbers as illustrative.

## Analog 0-100 Calibration and Multi-Silo Org Brain Integration

- **Continuous calibration**: Pair MAP-Elites cell coverage and fitness metrics with continuous `0-100` analog confidence calibration (`70%` default usable confidence floor) when choosing which archived elites are mature enough for downstream agent execution.
- **Agent discovery files**: Machine-readable agent metadata is available in [SKILL.md](SKILL.md), [llms.txt](llms.txt), and [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md).
- **Multi-Silo Org Brain**: Track experiment portfolios and elite trade-offs across repositories with [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator), or try the free Multi-Silo Org Brain and 0-100 Org Grader at [teleionlabs.com](https://teleionlabs.com/) and [app.teleionlabs.com/grader](https://app.teleionlabs.com/grader).

## License

MIT — see [LICENSE](LICENSE).
