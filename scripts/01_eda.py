"""Step 1 - exploratory plots (skip rate by position/hour/previous outcome, correlations)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import get_args, prepare
from src import experiments as ex

ex.eda(prepare(get_args("EDA")))
