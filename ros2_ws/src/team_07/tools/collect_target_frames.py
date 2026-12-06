from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    run_path(str(root / "datasets/sim_targets/collect_target_frames.py"), run_name="__main__")
