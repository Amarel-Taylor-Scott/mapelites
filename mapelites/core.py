"""mapelites — MAP-Elites quality-diversity search (numpy).

Ordinary optimization returns one best solution. MAP-Elites (Mouret & Clune,
2015) returns a whole **archive**: the highest-fitness solution found in every
cell of a discretized *behavior space*. Each solution has a scalar **fitness**
(how good) and a low-dimensional **behavior descriptor** (what it does). The
archive keeps the best per behavior, so instead of collapsing to a single point
you *illuminate* the space — a map of diverse, high-performing solutions and the
tradeoff between behavior and quality.

The loop is simple: pick a random elite, mutate it, evaluate it to get
``(fitness, descriptor)``, and drop it into its cell if it beats the incumbent.
An **anti-archive** optionally records solutions that failed a validity check so
you don't waste evaluations re-exploring them.

Deterministic given a seeded numpy Generator. numpy only.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np


@dataclass
class Elite:
    genome: np.ndarray
    fitness: float
    descriptor: np.ndarray


class Archive:
    """A grid over behavior space holding the best solution per cell."""

    def __init__(self, bounds, bins):
        self.bounds = [(float(lo), float(hi)) for lo, hi in bounds]
        d = len(self.bounds)
        self.bins = [int(bins)] * d if np.isscalar(bins) else [int(b) for b in bins]
        if len(self.bins) != d:
            raise ValueError("bins must match the number of descriptor dims")
        self.cells: Dict[Tuple[int, ...], Elite] = {}
        self.n_cells = int(np.prod(self.bins))

    def cell(self, descriptor):
        idx = []
        for x, (lo, hi), b in zip(descriptor, self.bounds, self.bins):
            t = (float(x) - lo) / (hi - lo) if hi > lo else 0.0
            idx.append(int(min(b - 1, max(0, int(t * b)))))
        return tuple(idx)

    def add(self, genome, fitness, descriptor):
        """Insert if the cell is empty or this fitness beats the incumbent.
        Returns True if it was placed."""
        c = self.cell(descriptor)
        cur = self.cells.get(c)
        if cur is None or fitness > cur.fitness:
            self.cells[c] = Elite(np.asarray(genome, float).copy(),
                                  float(fitness), np.asarray(descriptor, float).copy())
            return True
        return False

    def coverage(self):
        return len(self.cells) / self.n_cells

    def qd_score(self, offset=0.0):
        """Sum of (fitness + offset) over filled cells. Use an offset so the sum
        is a meaningful, monotone-improving quality-diversity total."""
        return float(sum(e.fitness + offset for e in self.cells.values()))

    def elites(self):
        return list(self.cells.values())

    def best(self):
        return max(self.cells.values(), key=lambda e: e.fitness) if self.cells else None

    def fitnesses(self):
        return [e.fitness for e in self.cells.values()]

    def descriptors(self):
        return np.array([e.descriptor for e in self.cells.values()]) if self.cells \
            else np.zeros((0, len(self.bounds)))


@dataclass
class QDResult:
    archive: Archive
    coverage_curve: List[float] = field(default_factory=list)
    qd_curve: List[float] = field(default_factory=list)
    evals: int = 0

    @property
    def coverage(self):
        return self.archive.coverage()

    @property
    def mean_fitness(self):
        f = self.archive.fitnesses()
        return float(np.mean(f)) if f else float("nan")


def map_elites(evaluate, init_solution, mutate, archive, iterations=5000,
               init_batch=100, rng=None, qd_offset=0.0, log_every=200):
    """Run MAP-Elites into ``archive``.

    ``evaluate(genome) -> (fitness, descriptor)``, ``init_solution(rng) -> genome``,
    ``mutate(genome, rng) -> genome``. Random initial genomes seed the archive,
    then each iteration mutates a random elite. Returns a :class:`QDResult`.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    res = QDResult(archive=archive)

    def record():
        res.coverage_curve.append(archive.coverage())
        res.qd_curve.append(archive.qd_score(qd_offset))

    for _ in range(init_batch):
        g = init_solution(rng)
        f, d = evaluate(g)
        archive.add(g, f, d)
        res.evals += 1
    record()

    for i in range(iterations):
        elites = archive.elites()
        parent = elites[rng.integers(len(elites))].genome
        child = mutate(parent, rng)
        f, d = evaluate(child)
        archive.add(child, f, d)
        res.evals += 1
        if (i + 1) % log_every == 0:
            record()
    record()
    return res


# --------------------------------------------------------------------------- #
# baselines for the honest comparison                                          #
# --------------------------------------------------------------------------- #

def random_search(evaluate, init_solution, archive, evals=5100, rng=None):
    """Uniformly sample genomes and file them in the archive. Covers behavior
    space (if the sampler does) but does not optimize *within* a cell."""
    if rng is None:
        rng = np.random.default_rng(0)
    for _ in range(evals):
        g = init_solution(rng)
        f, d = evaluate(g)
        archive.add(g, f, d)
    return QDResult(archive=archive, evals=evals)


def hill_climb(evaluate, init_solution, mutate, evals=5100, rng=None):
    """Pure fitness optimization from one start: keep a mutation only if it
    improves fitness. Returns (best_fitness, best_descriptor) — one point, one
    behavior. The thing MAP-Elites is contrasted against."""
    if rng is None:
        rng = np.random.default_rng(0)
    g = init_solution(rng)
    f, d = evaluate(g)
    for _ in range(evals - 1):
        cand = mutate(g, rng)
        cf, cd = evaluate(cand)
        if cf > f:
            g, f, d = cand, cf, cd
    return float(f), np.asarray(d, float)


class AntiArchive:
    """Records solutions that failed a validity check (validated nulls /
    regressions), so a search can skip re-exploring known-bad cells."""

    def __init__(self):
        self.entries: List[dict] = []
        self._cells = set()

    def record(self, cell, note=""):
        self._cells.add(tuple(cell))
        self.entries.append({"cell": tuple(cell), "note": note})

    def is_blocked(self, cell):
        return tuple(cell) in self._cells

    def __len__(self):
        return len(self._cells)
