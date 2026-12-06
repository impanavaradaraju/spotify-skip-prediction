"""Step 4 - PCA on audio features before LogReg and kNN (RQ 2)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import get_args, prepare
from src import experiments as ex

ex.pca_experiment(prepare(get_args("PCA"), need_best=True))
