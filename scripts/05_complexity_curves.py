"""Step 5 - train vs validation error vs tree depth / k for kNN."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import get_args, prepare
from src import experiments as ex

ex.complexity_curves(prepare(get_args("Complexity curves")))
