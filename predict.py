"""
EOT detection inference -- required deliverable.

Usage:
    python predict.py --data_dir <folder> --out predictions.csv [--model model.pkl]

The folder must have the same schema as training:
    <folder>/labels.csv
    <folder>/audio/*.wav

Output: CSV with columns  turn_id, pause_index, p_eot

CAUSALITY
---------
Only pause_start is passed to extract_features; pause_end is NEVER used
for feature computation.  It is read from labels.csv only so that completed
prior pauses can carry their duration into the *next* pause's context -- which
is causal (those pauses are already finished).
"""

import argparse
import csv
import os
import pickle
import sys
from collections import OrderedDict

import numpy as np
import soundfile as sf

from features import extract_features


def load_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def main():
    ap = argparse.ArgumentParser(
        description="Predict p_eot for every annotated pause in a data folder."
    )
    ap.add_argument("--data_dir", required=True,
                    help="Folder containing labels.csv and audio/")
    ap.add_argument("--out",      default="predictions.csv",
                    help="Output CSV path (turn_id, pause_index, p_eot)")
    ap.add_argument("--model",    default="model.pkl",
                    help="Path to saved model.pkl from train_model.py")
    args = ap.parse_args()

    # --- Load model ---
    if not os.path.exists(args.model):
        sys.exit(f"Model not found: {args.model}  -- run train_model.py first.")
    with open(args.model, "rb") as f:
        artifact = pickle.load(f)
    model      = artifact["model"]
    iso_cal    = artifact.get("iso_cal", None)   # None for old-format artifacts
    feat_names = artifact["feat_names"]

    # --- Load labels ---
    labels_path = os.path.join(args.data_dir, "labels.csv")
    if not os.path.exists(labels_path):
        sys.exit(f"labels.csv not found in {args.data_dir}")
    rows = list(csv.DictReader(open(labels_path, encoding="utf-8")))

    # Group by turn, preserving order
    turns = OrderedDict()
    for r in rows:
        turns.setdefault(r["turn_id"], []).append(r)

    wav_cache   = {}
    predictions = []

    for turn_id, turn_rows in turns.items():
        turn_rows    = sorted(turn_rows, key=lambda r: int(r["pause_index"]))
        prior_pauses = []

        for r in turn_rows:
            path = os.path.join(args.data_dir, r["audio_file"])
            if path not in wav_cache:
                wav_cache[path] = load_wav(path)
            wav, sr = wav_cache[path]

            # ---------------------------------------------------------------
            # CAUSALITY: extract_features only receives pause_start
            # pause_end is NOT passed in for feature computation
            # ---------------------------------------------------------------
            pause_start = float(r["pause_start"])
            feats = extract_features(wav, sr, pause_start, prior_pauses=prior_pauses)
            feats["pause_index"] = float(r["pause_index"])

            x_row = np.array([[feats.get(k, 0.0) for k in feat_names]],
                             dtype=np.float32)
            raw_prob = float(model.predict_proba(x_row)[0, 1])
            # Apply group-aware isotonic calibration if available
            p_eot = float(iso_cal.transform([raw_prob])[0]) if iso_cal else raw_prob

            predictions.append({
                "turn_id":     r["turn_id"],
                "pause_index": r["pause_index"],
                "p_eot":       f"{p_eot:.4f}",
            })

            # Accumulate prior pauses for the NEXT pause in this turn.
            # Using pause_end here is causal: this pause is now in the past.
            prior_pauses.append({
                "pause_start": float(r["pause_start"]),
                "pause_end":   float(r["pause_end"]),
            })

    # --- Write output ---
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["turn_id", "pause_index", "p_eot"])
        w.writeheader()
        w.writerows(predictions)

    print(f"Wrote {len(predictions)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
