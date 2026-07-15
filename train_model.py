"""
EOT detection training pipeline.

Usage:
    python train_model.py \
        --data_dir_en eot_handout/eot_data/eot_data/english \
        --data_dir_hi eot_handout/eot_data/eot_data/hindi \
        --model_out   model.pkl

=== KEY CORRECTNESS FIXES ===
  #1  Feature extraction imports from features.py, which has the causality guard.
  #2  Cross-validation uses GroupKFold(n_splits=5) by turn_id.
      Pauses from the same turn are ALWAYS in the same fold.
      Final model is refit on ALL data; CV is only for estimating generalization.
  #6  CalibratedClassifierCV (isotonic) is applied after refitting.

Trains on POOLED English+Hindi data.
Language is kept in a metadata column for reporting only -- NOT fed to the model.
"""

import argparse
import csv
import os
import pickle
from collections import OrderedDict

import numpy as np
import soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import extract_features


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def build_dataset(data_dir, lang_tag):
    """Load labels + extract features for one language folder."""
    labels_path = os.path.join(data_dir, "labels.csv")
    rows = list(csv.DictReader(open(labels_path, encoding="utf-8")))

    # Group by turn, preserving per-turn order
    turns = OrderedDict()
    for r in rows:
        turns.setdefault(r["turn_id"], []).append(r)

    wav_cache = {}
    records   = []

    for turn_id, turn_rows in turns.items():
        turn_rows = sorted(turn_rows, key=lambda r: int(r["pause_index"]))
        prior_pauses = []  # accumulate completed pauses within this turn

        for r in turn_rows:
            path = os.path.join(data_dir, r["audio_file"])
            if path not in wav_cache:
                wav_cache[path] = load_wav(path)
            wav, sr = wav_cache[path]

            pause_start = float(r["pause_start"])
            # NOTE: pause_end is NOT passed to extract_features (causality #1)
            feats = extract_features(wav, sr, pause_start, prior_pauses=prior_pauses)
            feats["pause_index"] = float(r["pause_index"])

            records.append({
                "turn_id":     r["turn_id"],
                "pause_index": int(r["pause_index"]),
                "lang":        lang_tag,
                "label":       1 if r["label"] == "eot" else 0,
                "features":    feats,
            })

            # This pause is now in the past -- safe to store its pause_end
            # for subsequent pauses in the same turn (causal by definition)
            prior_pauses.append({
                "pause_start": float(r["pause_start"]),
                "pause_end":   float(r["pause_end"]),
            })

    return records


def records_to_arrays(records):
    """Convert records to numpy arrays. Feature order is deterministic (sorted keys)."""
    feat_names = sorted(records[0]["features"].keys())
    X      = np.array([[r["features"].get(k, 0.0) for k in feat_names]
                       for r in records], dtype=np.float32)
    y      = np.array([r["label"]     for r in records], dtype=np.int32)
    groups = np.array([r["turn_id"]   for r in records])
    langs  = np.array([r["lang"]      for r in records])
    keys   = [(r["turn_id"], r["pause_index"]) for r in records]
    return X, y, groups, langs, keys, feat_names


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir_en", required=True,
                    help="Path to English data folder (must contain labels.csv and audio/)")
    ap.add_argument("--data_dir_hi", required=True,
                    help="Path to Hindi data folder")
    ap.add_argument("--model_out",  default="model.pkl",
                    help="Where to save the trained model artifact")
    args = ap.parse_args()

    # --- Load data ---
    print("Loading English data...")
    en_records = build_dataset(args.data_dir_en, lang_tag="en")
    print(f"  {len(en_records)} pauses")

    print("Loading Hindi data...")
    hi_records = build_dataset(args.data_dir_hi, lang_tag="hi")
    print(f"  {len(hi_records)} pauses")

    all_records = en_records + hi_records
    print(f"Total: {len(all_records)} pauses across "
          f"{len(set(r['turn_id'] for r in all_records))} turns")

    X, y, groups, langs, keys, feat_names = records_to_arrays(all_records)
    print(f"Features: {len(feat_names)}")
    print(f"Class balance: {y.mean():.2%} EOT  |  "
          f"EN pauses: {(langs=='en').sum()}  HI pauses: {(langs=='hi').sum()}")

    # ---- #2 GroupKFold by turn_id (NO turn-level leakage) ----
    gkf = GroupKFold(n_splits=5)

    # ---- Baseline: LogisticRegression ----
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    lr_scores = cross_val_score(lr_pipe, X, y, groups=groups,
                                cv=gkf, scoring="roc_auc")
    print(f"\nLogisticRegression  CV AUC: {lr_scores.mean():.3f} +/- {lr_scores.std():.3f}")

    # ---- Primary: HistGradientBoostingClassifier ----
    hgb = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=8,
        l2_regularization=0.1,
        random_state=42,
    )
    hgb_scores = cross_val_score(hgb, X, y, groups=groups,
                                 cv=gkf, scoring="roc_auc")
    print(f"HistGBM             CV AUC: {hgb_scores.mean():.3f} +/- {hgb_scores.std():.3f}")

    # --- Choose best base; refit on ALL data ---
    if hgb_scores.mean() >= lr_scores.mean():
        base_name = "HistGBM"
        base      = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=4,
            min_samples_leaf=8, l2_regularization=0.1, random_state=42,
        )
    else:
        base_name = "LogisticRegression"
        base      = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
    print(f"\nSelected: {base_name}")

    # ---- #6 Group-aware isotonic calibration ----
    # IMPORTANT: cv=5 (plain integer) uses StratifiedKFold which splits by row,
    # not by turn — pauses from the same turn can bleed across calibration folds.
    # Fix: use cross_val_predict with an explicit GroupKFold to get OOF probability
    # estimates, then fit IsotonicRegression on those.  This is the only correct
    # way to do group-aware isotonic calibration with sklearn.
    gkf_cal = GroupKFold(n_splits=5)
    oof_probs = cross_val_predict(
        base, X, y, groups=groups, cv=gkf_cal, method="predict_proba"
    )[:, 1]                         # out-of-fold probabilities, group-safe

    iso_cal = IsotonicRegression(out_of_bounds="clip")
    iso_cal.fit(oof_probs, y)       # shape OOF probs -> calibrated probs

    # Refit base on ALL data (calibrator already learned shape from OOF)
    base.fit(X, y)
    print("Calibration applied (isotonic, GroupKFold OOF).")

    # --- Save ---
    # The artifact carries: base model + isotonic calibrator + feature names.
    # predict.py applies base.predict_proba then iso_cal.transform.
    artifact = {
        "model":      base,
        "iso_cal":    iso_cal,
        "feat_names": feat_names,
        "base_name":  base_name,
    }
    with open(args.model_out, "wb") as f:
        pickle.dump(artifact, f)
    print(f"Model saved -> {args.model_out}")

    # --- Step 3: LR coefficient inspection (top 10 by |coef| magnitude) ---
    # Reveals dead-weight features; candidates to drop if variance is a problem.
    try:
        lr_clf  = base.steps[-1][1] if hasattr(base, "steps") else base
        scaler  = base.steps[0][1]  if hasattr(base, "steps") else None
        if hasattr(lr_clf, "coef_"):
            coef = lr_clf.coef_[0]  # shape (n_features,)
            # Standardized coefficients: multiply by feature std so they're comparable
            if scaler is not None and hasattr(scaler, "scale_"):
                std_coef = coef * scaler.scale_
            else:
                std_coef = coef
            top10 = sorted(zip(feat_names, std_coef), key=lambda x: -abs(x[1]))[:10]
            print("\nTop 10 LR coefficients (standardized, by |magnitude|):")
            for name, c in top10:
                direction = "+EOT" if c > 0 else "-EOT"
                bar = "|" * int(abs(c) * 20)
                print(f"  {direction}  {name:<40s} {c:+.4f}  {bar}")
    except Exception as e:
        print(f"  (coef inspection skipped: {e})")



    # --- Per-language CV breakdown (for RUNLOG) ---
    print("\nPer-language CV AUC breakdown:")
    for lang_tag, mask in [("EN", langs == "en"), ("HI", langs == "hi")]:
        if mask.sum() == 0:
            continue
        scores = cross_val_score(
            Pipeline([("sc", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
            X[mask], y[mask], groups=groups[mask], cv=GroupKFold(n_splits=5),
            scoring="roc_auc",
        )
        print(f"  {lang_tag}: {scores.mean():.3f} +/- {scores.std():.3f}")

    # --- Step 4: EN error analysis — worst misses ---
    print("\nEN worst-miss error analysis (top 8 highest |p_eot_raw - true_label|):")
    en_mask   = langs == "en"
    en_X      = X[en_mask]
    en_y      = y[en_mask]
    en_groups = groups[en_mask]
    en_keys   = [k for k, m in zip(keys, en_mask) if m]
    en_langs_raw = langs[en_mask]

    # Use OOF predictions to avoid evaluating on training data
    en_oof = cross_val_predict(
        Pipeline([("sc", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        en_X, en_y, groups=en_groups, cv=GroupKFold(n_splits=5), method="predict_proba"
    )[:, 1]
    en_errors = np.abs(en_oof - en_y)
    worst_idx = np.argsort(-en_errors)[:8]
    print(f"  {'turn_id':<12} {'pi':>3}  {'true':>5}  {'pred':>5}  {'err':>5}")
    print(f"  {'-'*12} {'---':>3}  {'-----':>5}  {'-----':>5}  {'-----':>5}")
    for i in worst_idx:
        tid, pi = en_keys[i]
        print(f"  {tid:<12} {pi:>3}  {en_y[i]:>5}  {en_oof[i]:>5.2f}  {en_errors[i]:>5.2f}")


if __name__ == "__main__":
    main()
