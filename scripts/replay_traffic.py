"""Replay REAL survey respondents through the API to exercise logging and monitoring.

    python scripts/replay_traffic.py --fresh --n 1500                  # mixed traffic → stable
    python scripts/replay_traffic.py --fresh --country Kenya --n 1500  # one market → drift

The second scenario mimics deploying the model for a single-country client: the input mix
differs from the 4-country training data and the monitor flags it.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from fastapi.testclient import TestClient

from finclusion.data import CATEGORICAL, NUMERIC, load


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--country", default=None)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    log = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
    if a.fresh:
        log.unlink(missing_ok=True)
    from finclusion.api import app
    df = load()
    if a.country:
        df = df[df.country == a.country]
    df = df.sample(min(a.n, len(df)), random_state=1)
    client = TestClient(app)
    for rec in df[NUMERIC + CATEGORICAL].to_dict(orient="records"):
        client.post("/predict", json=rec).raise_for_status()
    print(f"replayed {len(df)} real respondents → {log}")


if __name__ == "__main__":
    main()
