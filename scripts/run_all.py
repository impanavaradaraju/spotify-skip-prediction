#Run every step in order. Usage: python scripts/run_all.py [--fast] [--data path.csv]
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
steps = ["01_eda.py", "02_main_experiment.py", "03_learning_curves.py",
         "04_pca_experiment.py", "05_complexity_curves.py", "06_baseline_analysis.py"]
for s in steps:
    print(f"\n########## {s} ##########", flush=True)
    r = subprocess.run([sys.executable, str(here / s)] + sys.argv[1:])
    if r.returncode != 0:
        sys.exit(f"{s} failed")
print("\nAll done. See results/<fast|full>/{figures,tables}")
