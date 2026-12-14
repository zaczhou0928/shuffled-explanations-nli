"""Print the learning rate with the best SNLI-dev accuracy among the tuning runs."""
import json
from pathlib import Path

runs = [json.loads(p.read_text()) for p in (Path(__file__).resolve().parent.parent / "results" / "tune").glob("*/metrics.json")]
best = max(runs, key=lambda r: r["acc"]["snli_dev"])
print(best["lr"])
