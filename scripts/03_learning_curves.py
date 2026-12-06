"""Step 3 - parametric vs nonparametric performance gap as training size grows (RQ 1)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import get_args, prepare
from src import experiments as ex

ex.learning_curves(prepare(get_args("Learning curves"), need_best=True))
