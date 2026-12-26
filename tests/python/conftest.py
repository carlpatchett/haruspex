import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for rel in ("shared/python", "services/hydrator", "services/trainer", "services/predictor"):
    p = str(REPO_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)
