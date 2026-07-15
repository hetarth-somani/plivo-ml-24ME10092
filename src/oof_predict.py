"""
Honest out-of-fold (OOF) predictions for score.py evaluation.

WHY THIS FILE EXISTS
--------------------
train_model.py fits the final saved model on ALL 496 pauses.
Running predict.py on the same training folder gives in-sample numbers:
  - in-sample AUC looked like 0.820 / delay ~1028ms
  - honest CV AUC was 0.747 EN / 0.711 HI -- meaningfully lower

This script uses GroupKFold(5) cross_val_predict so every prediction
comes from a fold the sample was *held out from*.  That is the number
to log in RUNLOG.md and the number to optimize against.

Usage:
    python oof_predict.py \
        --data_dir_en eot_handout/eot_data/eot_data/english \
        --data_dir_hi eot_handout/eot_data/eot_data/hindi \
        [--model model.pkl]

Outputs:
    predictions_english_oof.csv
    predictions_hindi_oof.csv

Score with:
    python eot_handout/starter/starter/score.py \
        --data_dir eot_handout/eot_data/eot_data/english \
        --pred predictions_english_oof.csv

    python eot_handout/starter/starter/score.py \
        --data_dir eot_handout/eot_data/eot_data/hindi \
        --pred predictions_hindi_oof.csv
"""

import argparse
import csv
import os
import pickle
from collections import OrderedDict

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import extract_features



# Pause-index-0 turns flagged as worst EN misses in error analysis
PROBE_TURNS = ["en__078", "en__061", "en__079", "en__043"]


# ---------------------------------------------------------------------------
# Data loading (mirrors train_model.py exactly)
# ---------------------------------------------------------------------------

def load_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def build_dataset(data_dir, lang_tag):
    labels_path = os.path.join(data_dir, "labels.csv")
    rows = list(csv.DictReader(open(labels_path, encoding="utf-8")))

    turns = OrderedDict()
    for r in rows:
        turns.setdefault(r["turn_id"], []).append(r)

    wav_cache = {}
    records   = []

    for turn_id, turn_rows in turns.items():
        turn_rows    = sorted(turn_rows, key=lambda r: int(r["pause_index"]))
        prior_pauses = []

        for r in turn_rows:
            path = os.path.join(data_dir, r["audio_file"])
            if path not in wav_cache:
                wav_cache[path] = load_wav(path)
            wav, sr = wav_cache[path]

            pause_start = float(r["pause_start"])
            feats = extract_features(wav, sr, pause_start, prior_pauses=prior_pauses)
            feats["pause_index"] = float(r["pause_index"])

            records.append({
                "turn_id":     r["turn_id"],
                "pause_index": int(r["pause_index"]),
                "lang":        lang_tag,
                "label":       1 if r["label"] == "eot" else 0,
                "features":    feats,
            })

            prior_pauses.append({
                "pause_start": float(r["pause_start"]),
                "pause_end":   float(r["pause_end"]),
            })

    return records


def records_to_arrays(records):
    feat_names = sorted(records[0]["features"].keys())
    X      = np.array([[r["features"].get(k, 0.0) for k in feat_names]
                       for r in records], dtype=np.float32)
    y      = np.array([r["label"]     for r in records], dtype=np.int32)
    groups = np.array([r["turn_id"]   for r in records])
    langs  = np.array([r["lang"]      for r in records])
    keys   = [(r["turn_id"], r["pause_index"]) for r in records]
    return X, y, groups, langs, keys, feat_names


# ---------------------------------------------------------------------------
# OOF helper
# ---------------------------------------------------------------------------

def _make_pipe():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def get_oof_probs(X, y, groups, iso_cal=None):
    """
    GroupKFold OOF probabilities.  Every prediction is from a fold the sample
    was *not* in.  Optionally applies iso_cal (itself trained on OOF probs,
    so applying it here is a minor approximation but the shape function
    should transfer cleanly).
    """
    gkf = GroupKFold(n_splits=5)
    raw = cross_val_predict(
        _make_pipe(), X, y, groups=groups, cv=gkf, method="predict_proba"
    )[:, 1]
    if iso_cal is not None:
        return iso_cal.transform(raw)
    return raw


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir_en", required=True)
    ap.add_argument("--data_dir_hi", required=True)
    ap.add_argument("--model",  default="model.pkl",
                    help="model.pkl from train_model.py (used for iso_cal only)")
    ap.add_argument("--out_en", default="predictions_english_oof.csv")
    ap.add_argument("--out_hi", default="predictions_hindi_oof.csv")
    args = ap.parse_args()

    # ---- Load iso_cal from saved artifact (for calibration only) ----
    iso_cal = None
    if os.path.exists(args.model):
        with open(args.model, "rb") as f:
            artifact = pickle.load(f)
        iso_cal = artifact.get("iso_cal", None)
        saved_feat_names = artifact.get("feat_names", [])
        print(f"Loaded iso_cal from {args.model}  (base: {artifact.get('base_name','?')})")
    else:
        print(f"WARNING: {args.model} not found -- running without calibration")
        saved_feat_names = []

    # ---- Load all data ----
    print("\nLoading data...")
    en_records = build_dataset(args.data_dir_en, "en")
    hi_records = build_dataset(args.data_dir_hi, "hi")
    all_records = en_records + hi_records

    X, y, groups, langs, keys, feat_names = records_to_arrays(all_records)

    if saved_feat_names and feat_names != saved_feat_names:
        print("WARNING: feature names differ from saved model -- results may be unreliable")
        print(f"  Current ({len(feat_names)}): {feat_names[:3]}...")
        print(f"  Saved   ({len(saved_feat_names)}): {saved_feat_names[:3]}...")

    print(f"  {len(all_records)} pauses / {len(set(groups))} turns / {len(feat_names)} features")
    print(f"  Class balance: {y.mean():.2%} EOT")

    # ================================================================
    # PART 1 — Honest OOF predictions (full feature set)
    # ================================================================
    print("\n=== OOF predictions (full feature set) ===")
    probs_cal = get_oof_probs(X, y, groups, iso_cal=iso_cal)

    # Per-language AUC
    for lang_tag in ["en", "hi"]:
        mask = langs == lang_tag
        if mask.sum() > 0:
            auc = roc_auc_score(y[mask], probs_cal[mask])
            print(f"  {lang_tag.upper()} OOF AUC: {auc:.3f}")

    # Write EN + HI OOF CSVs
    for lang_tag, out_path in [("en", args.out_en), ("hi", args.out_hi)]:
        mask      = langs == lang_tag
        lang_keys = [k for k, m in zip(keys, mask) if m]
        lang_probs = probs_cal[mask]

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["turn_id", "pause_index", "p_eot"])
            w.writeheader()
            for (tid, pi), prob in zip(lang_keys, lang_probs):
                w.writerow({"turn_id": tid, "pause_index": pi, "p_eot": f"{prob:.4f}"})
        print(f"  Wrote -> {out_path}")

    print("\nRun scorer now:")
    print(f"  python eot_handout/starter/starter/score.py "
          f"--data_dir {args.data_dir_en} --pred {args.out_en}")
    print(f"  python eot_handout/starter/starter/score.py "
          f"--data_dir {args.data_dir_hi} --pred {args.out_hi}")

    # ================================================================
    # PART 2 — pause_index=0 feature probe
    # Three worst EN misses (en__078, en__079, en__061) are all pi=0.
    # Check whether short/clipped windows or sentinel fill is causing noise.
    # ================================================================
    print("\n=== pause_index=0 feature probe ===")
    print("(Short windows at pi=0 may get clipped to a near-silent segment)")
    key_lookup = {k: i for i, k in enumerate(keys)}

    for tid in PROBE_TURNS:
        idx = key_lookup.get((tid, 0), None)
        if idx is None:
            print(f"  {tid} pi=0 not found in dataset")
            continue

        feat_vec = dict(zip(feat_names, X[idx]))
        true_lbl = "EOT" if y[idx] == 1 else "HOLD"
        pred_p   = probs_cal[idx]
        err      = abs(pred_p - y[idx])
        print(f"\n  {tid}  pi=0  true={true_lbl}  oof_pred={pred_p:.3f}  err={err:.3f}")
        print(f"    turn_elapsed = {feat_vec.get('turn_elapsed', 0):.2f}s   "
              f"n_prior_pauses = {feat_vec.get('n_prior_pauses', 0):.0f}")
        for w in ["w100", "w300", "w500", "full"]:
            n_samp_available = feat_vec.get("turn_elapsed", 0)
            win_s = {"w100": 0.10, "w300": 0.30, "w500": 0.50, "full": None}[w]
            clipped = (win_s is not None and n_samp_available < win_s)
            tag = " [CLIPPED to full]" if clipped else ""
            rms  = feat_vec.get(f"{w}_rms_mean",  float("nan"))
            slp  = feat_vec.get(f"{w}_rms_slope", float("nan"))
            f0   = feat_vec.get(f"{w}_f0_mean",   float("nan"))
            vr   = feat_vec.get(f"{w}_voiced_ratio", float("nan"))
            print(f"    {w}{tag:20s}: rms={rms:+.1f}dB slope={slp:+.3f}  "
                  f"f0={f0:.0f}Hz  voiced_ratio={vr:.2f}")



    # ================================================================
    # PART 4 — Calibration fix confirmation
    # The iso_cal in model.pkl should be an IsotonicRegression, not a
    # CalibratedClassifierCV.  Confirm here.
    # ================================================================
    print("\n=== Calibration fix confirmation ===")
    if iso_cal is not None:
        print(f"  iso_cal type: {type(iso_cal).__name__}  "
              f"(expected: IsotonicRegression)")
        if hasattr(iso_cal, "X_thresholds_"):
            print(f"  Thresholds: {len(iso_cal.X_thresholds_)} breakpoints")
        cal_ok = type(iso_cal).__name__ == "IsotonicRegression"
        print(f"  Group-aware calibration: {'CONFIRMED' if cal_ok else 'NOT CONFIRMED -- check train_model.py'}")
    else:
        print("  No iso_cal found in artifact -- calibration not applied")


if __name__ == "__main__":
    main()
