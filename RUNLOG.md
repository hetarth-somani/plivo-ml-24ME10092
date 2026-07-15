# RUNLOG -- EOT Detection

> One entry per scoring run. Score = mean response delay (ms) at <= 5% false-cutoff rate.
> Lower is better. Reference: silence-only baseline ~1600 ms.
> *** Always log OOF numbers, not in-sample predictions. ***

---

## Run 0 -- Silence-only baseline (p_eot=1 for every pause)

**Result (English):** ~1600 ms  (reference ceiling)
**Result (Hindi):**   ~1600 ms  (reference ceiling)

---

## Run 1 -- LR + row-split isotonic calibration (52 features, pooled EN+HI)

**Model:** LogisticRegression + CalibratedClassifierCV(cv=5)  -- SUPERSEDED
**CV AUC:** EN 0.668 +-0.073  /  HI 0.717 +-0.059  /  Joint 0.709 +-0.018
**IN-SAMPLE score.py (do not trust):** EN ~1028 ms -- optimistic, model scored on training data
**Calibration flaw:** StratifiedKFold row-split leaked pauses across turns in calibration folds.

---

## Run 2 -- LR + GroupKFold OOF isotonic calibration (52 features, pooled EN+HI)

**Model:** LogisticRegression + IsotonicRegression(GroupKFold OOF)
**Change from Run 1:** Replaced CalibratedClassifierCV(cv=5) with group-safe OOF isotonic.
  Calibration folds now respect turn boundaries.

**OOF AUC (honest):**
  EN: 0.747 (from CV breakdown)
  HI: 0.711

**OOF score.py (honest):**
  EN: 1028 ms @ 5.0% cutoff
  HI: Pending

Score with:
  python oof_predict.py --data_dir_en eot_handout/eot_data/eot_data/english --data_dir_hi eot_handout/eot_data/eot_data/hindi
  python eot_handout/starter/starter/score.py --data_dir eot_handout/eot_data/eot_data/english --pred predictions_english_oof.csv
  python eot_handout/starter/starter/score.py --data_dir eot_handout/eot_data/eot_data/hindi   --pred predictions_hindi_oof.csv

---

_Append further entries below after each scoring run._
