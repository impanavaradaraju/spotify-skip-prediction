#Step 6 - where does the best model beat the previous-track baseline? (needs step 02)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import get_args, prepare
from src import experiments as ex

ex.baseline_analysis(prepare(get_args("Baseline analysis"), need_best=True))