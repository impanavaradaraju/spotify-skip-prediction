"""Step 2 - baselines + LogReg/LDA/kNN/Tree on audio/context/history/all. Saves best models."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import get_args, prepare
from src import experiments as ex

ex.run_main(prepare(get_args("Main experiment")))
