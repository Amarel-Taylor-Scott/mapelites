"""mapelites — MAP-Elites quality-diversity search (numpy).

    >>> import numpy as np
    >>> from mapelites import Archive, map_elites
    >>> arch = Archive(bounds=[(-1, 1), (-1, 1)], bins=8)
    >>> ev = lambda g: (-float(np.sum(g[2:]**2)), g[:2])   # (fitness, descriptor)
    >>> ini = lambda rng: rng.uniform(-1, 1, 6)
    >>> mut = lambda g, rng: np.clip(g + 0.1*rng.standard_normal(6), -1, 1)
    >>> res = map_elites(ev, ini, mut, arch, iterations=2000,
    ...                  rng=np.random.default_rng(0))
    >>> res.coverage > 0.8
    True
"""

from .core import (
    AntiArchive,
    Archive,
    Elite,
    QDResult,
    hill_climb,
    map_elites,
    random_search,
)
from . import validate

__version__ = "0.1.0"

__all__ = [
    "Archive", "Elite", "QDResult", "map_elites",
    "random_search", "hill_climb", "AntiArchive",
    "validate", "__version__",
]
