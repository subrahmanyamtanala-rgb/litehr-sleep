"""Dataset loaders. Each returns a list of nights: {"id", "x", "y", "dataset"}.

Datasets are NOT redistributed. Obtain them from the original providers:
  MESA      - NSRR (https://sleepdata.org/datasets/mesa), data-use agreement required
  DREAMT    - PhysioNet credentialed access (doi:10.13026/3f7y-2d80)
  Walch     - PhysioNet open access "sleep-accel" (doi:10.13026/hmhs-py35)
  BIDSleep  - PhysioNet open access "bidsleep-dataset" (doi:10.13026/rees-1092)
"""
from .cache import load_cached, save_cached  # noqa: F401
