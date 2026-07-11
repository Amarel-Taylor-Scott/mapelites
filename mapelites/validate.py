"""Honest validation on a domain with known structure (numpy).

Genome ``x`` in ``[-1,1]^6``; the behavior descriptor is ``(x[0], x[1])`` and the
fitness is ``-sum(x[2:]^2)`` — so *every* behavior cell has the same reachable
optimum (fitness 0, at ``x[2:] = 0``). That separates the two things a
quality-diversity method must do:

* **coverage** — fill the behavior space (which random sampling also does, since
  ``x[0:2]`` is free), and
* **quality** — reach fitness ~0 *within* each cell (which random sampling does
  NOT, because it leaves ``x[2:]`` random).

MAP-Elites should get **both**; random search gets coverage without quality; a
pure hill-climber gets quality in a **single** cell. And the archive is elitist,
so coverage and QD-score only ever rise.
"""

import numpy as np

from .core import Archive, hill_climb, map_elites, random_search

D = 6
BOUNDS = [(-1.0, 1.0), (-1.0, 1.0)]
BINS = 10


def init_solution(rng):
    return rng.uniform(-1.0, 1.0, size=D)


def mutate(g, rng):
    return np.clip(g + 0.1 * rng.standard_normal(D), -1.0, 1.0)


def evaluate(g):
    fitness = -float(np.sum(g[2:] ** 2))
    descriptor = g[:2]
    return fitness, descriptor


def run_map_elites(seed=0, iterations=5000):
    rng = np.random.default_rng(seed)
    arch = Archive(BOUNDS, BINS)
    return map_elites(evaluate, init_solution, mutate, arch,
                      iterations=iterations, init_batch=100, rng=rng,
                      qd_offset=D)   # offset so qd_score is >= 0 and monotone


def run_random(seed=0, evals=5100):
    rng = np.random.default_rng(seed)
    return random_search(evaluate, init_solution, Archive(BOUNDS, BINS),
                         evals=evals, rng=rng)


def run_scenarios(seed=0):
    me = run_map_elites(seed)
    rs = run_random(seed)
    hc_fit, hc_desc = hill_climb(evaluate, init_solution, mutate, evals=5100,
                                 rng=np.random.default_rng(seed))
    hc_cells = 1  # a single solution occupies exactly one behavior cell

    # monotonicity of the elitist archive
    cov_mono = all(b >= a - 1e-12 for a, b in zip(me.coverage_curve, me.coverage_curve[1:]))
    qd_mono = all(b >= a - 1e-9 for a, b in zip(me.qd_curve, me.qd_curve[1:]))

    report = {
        "map_elites": {"coverage": me.coverage, "mean_fitness": me.mean_fitness,
                       "n_cells": me.archive.n_cells},
        "random": {"coverage": rs.coverage, "mean_fitness": rs.mean_fitness},
        "hill_climb": {"fitness": hc_fit, "cells_covered": hc_cells},
        "monotone": {"coverage": cov_mono, "qd_score": qd_mono},
    }
    report["controls"] = {
        "map_elites_high_coverage": me.coverage > 0.85,
        "map_elites_high_quality": me.mean_fitness > -0.05,
        "beats_random_on_quality": me.mean_fitness > rs.mean_fitness + 0.15,
        "covers_far_more_than_optimizer": me.coverage > 20 * (hc_cells / me.archive.n_cells),
        "archive_is_monotone": cov_mono and qd_mono,
    }
    report["all_pass"] = all(report["controls"].values())
    return report
