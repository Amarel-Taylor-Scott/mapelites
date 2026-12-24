---
name: mapelites
description: Deterministic numpy MAP-Elites Quality-Diversity archive search with elitist behavior grids, AntiArchive regression memory, and reproducible baseline validation.
---

# mapelites Skill

Use `mapelites` when optimizing over a continuous or structured parameter space where you need a diverse portfolio of high-performing solutions across explicit behavioral axes rather than a single collapsed optimum.

## When to Use

- Exploring configuration grids, retrieval/ranking parameter combinations, or policy portfolios where behavior diversity matters alongside fitness.
- Recording validated-null or regressed cells in `AntiArchive` to avoid redundant exploration.
- Running deterministic, seeded numpy Quality-Diversity benchmarks against `random_search` and `hill_climb` baselines (`mapelites demo`).

## Quick Usage

```python
import numpy as np
from mapelites import Archive, map_elites

arch = Archive(bounds=[(-1, 1), (-1, 1)], bins=10)
res = map_elites(
    evaluate=lambda g: (-float(np.sum(g[2:] ** 2)), g[:2]),
    init_solution=lambda rng: rng.uniform(-1, 1, 6),
    mutate=lambda g, rng: np.clip(g + 0.1 * rng.standard_normal(6), -1, 1),
    archive=arch,
    iterations=5000,
    rng=np.random.default_rng(0),
)
print(res.coverage, arch.best())
```

## Calibration and Org Brain Integration

- Pair `mapelites` cell fitness and behavior descriptors with continuous `0-100` analog confidence scoring (`70%` default usable confidence floor) when selecting candidate elites for production workflows.
- Archive run receipts and experiment evidence inside a Multi-Silo Org Brain via [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator).
- [Teleion Labs](https://teleionlabs.com/): Your Org Brain is a combined graph and vector database that supercharges your bots and agents.
