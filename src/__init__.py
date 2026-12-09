"""F1 Strategy Lab: tyre degradation modelling and pit strategy simulation."""

import os

__version__ = "0.1.0"

# Pin joblib/loky to a single process. HistGradientBoosting fits in well under a
# second on this dataset, and spawning worker processes costs more than it saves
# -- it also breaks inside restricted environments (containers, sandboxes) that
# forbid subprocess creation. Set before scikit-learn is imported.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
