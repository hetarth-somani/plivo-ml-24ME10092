# MASTER PROMPT — End-of-Turn (EOT) Detection Hackathon

You are my coding agent for a **120-minute hackathon**. Work fast, pragmatic, and CLI-first. Don't over-engineer — a working, well-calibrated model beats a fancy broken one. After every meaningful change, run the scorer and log the result. Time is the scarcest resource; don't ask me clarifying questions, make a reasonable call and note the assumption in RUNLOG.md.

---

## 1. Problem Statement (verbatim intent)

Build a model that predicts, for every annotated pause inside a user's speech turn, `p_eot` — the probability that the turn is actually over (vs. the user just pausing and continuing).

**Data**: `eot_data/english/` and `eot_data/hindi/`, each with:
- `audio/*.wav` — 16kHz mono, one user turn per file
- `labels.csv` — columns: `turn_id, audio_file, pause_index, pause_start, pause_end, label` (`label` ∈ {`hold`, `eot`})

**Hard causality rule**: for a pause, features may ONLY use audio from `time 0` to that pause's `pause_start`. Never audio after `pause_start` (not even up to `pause_end`). This will be checked by reading your feature-extraction code. Treat this as a correctness bug, not a style nitpick — build in an explicit guard (see §6).

**Scoring**: `python score.py --data_dir eot_data/<lang> --pred predictions.csv` simulates a live agent using your `p_eot` scores and reports **mean response delay (ms) at ≤5% false-cutoff rate**. Lower delay is better. Reference: silence-only baseline ≈ **1600 ms**. Final grading uses a hidden, mostly-Hindi test set + this run log + a 5-min discussion.

**Rules**: CPU only, no GPU training. Allowed libs only: `numpy, scipy, scikit-learn, pandas, librosa, PyTorch`. NOT allowed: any pretrained model/weights (Whisper, wav2vec, Silero, webrtcvad, HF models, ASR/TTS APIs), no external datasets.

**Deliverables (all 5 required)**:
1. `SUMMARY.html` — detailed writeup (solution, results, graphs, what human vs. agent did, why it beats the baseline)
2. `predict.py` — `python predict.py --data_dir <folder> --out predictions.csv`, works on an unseen folder with the same schema; output columns `turn_id,pause_index,p_eot`
3. `predictions.csv` for **both** english and hindi folders
4. `RUNLOG.md` — after every scoring run: the score + 1–2 lines on what changed and why
5. `NOTES.md` — max 10 sentences: what signal the model uses, where it fails, what you'd do with one more day

---

## 2. Decisions Already Made (do not re-litigate these — build on them)

- **Feature families to use**: prosodic pitch (F0) dynamics + energy/RMS dynamics + turn/pause timing context.
- **Feature families to explicitly AVOID**: spectral/MFCC-style features (spectral centroid, rolloff, MFCCs, spectral flatness, etc.). Keep everything time-domain / pitch / energy / timing. This is a deliberate scope cut, not an oversight — don't add MFCCs "just in case."
- **Language strategy**: train **one joint model** on pooled English + Hindi data. Use only **language-agnostic** acoustic features — no ASR, no text, no phoneme/lexical features, no explicit language-ID feature. This is because the hidden test set is mostly Hindi and unseen; the model must generalize on turn-taking acoustics alone, not language-specific cues.
- **Modeling approach**: primary model is **classical ML on hand-engineered per-pause features + scikit-learn**, not a from-scratch deep net. Reasoning to log in NOTES.md: with a small real-audio dataset and a 2-hour budget, engineered prosody/energy/timing features + a calibrated `HistGradientBoostingClassifier` (with `LogisticRegression` as an interpretable baseline) will be more robust and faster to iterate than training a PyTorch RNN/CNN from scratch with no pretrained weights. A small PyTorch sequence model is allowed as a **stretch goal only**, after the classical pipeline is scored and logged — never let it block core deliverables.

---

## 3. Feature Engineering Spec (all strictly causal: audio ∈ [0, pause_start) only)

For each pause, extract features from **trailing windows before `pause_start`** (e.g., last 100ms, 300ms, 500ms, and "whole turn so far") plus turn-context features:

**Energy / RMS dynamics**
- RMS energy trend/slope over the trailing window(s) (is energy decaying, flat, or was it already low?)
- Mean/std/min RMS in each trailing window
- Time since energy last exceeded a voiced-activity threshold

**Pitch (F0) dynamics** — use `librosa.pyin` or autocorrelation-based F0 (no pretrained models)
- F0 slope/trend over the trailing window before the pause (rising = often a question/continuation cue, falling/flat = often completion — let the model learn this, just compute the raw slope/level features)
- Mean, std, final value, and range of F0 in each trailing window
- Voiced-frame ratio in the trailing window (proxy for voicing/energy without full spectral analysis)

**Turn / pause context (timing, language-agnostic, cheap and often very informative)**
- Elapsed turn duration so far (`pause_start` itself)
- Pause index (which pause number this is within the turn)
- Number of previous pauses in this turn and their durations (mean/std) — causal, since these are prior pauses in the same turn, not future info
- Fraction of turn elapsed if turn length were estimated causally (careful: don't use total wav duration if that leaks future info — only use elapsed-so-far stats)
- Speaking-rate proxy: count of RMS "activity bursts" per second over the turn so far

Build this as a **single, auditable function**, e.g. `extract_features(wav, sr, pause_start) -> dict`, that only ever slices `wav[:int(pause_start*sr)]`. No other function should touch the raw audio array.

---

## 4. Modeling & Training Plan

1. Load both language folders, build one pooled feature table (rows = pauses, columns = features above, label = hold/eot), keep a `language` column only for reporting/analysis — **not** as a model input feature.
2. Split by `turn_id` (GroupKFold or GroupShuffleSplit), never by row — pauses from the same turn must stay together to avoid leakage.
3. Train:
   - Baseline: `LogisticRegression` (with scaling) — fast sanity check.
   - Primary: `HistGradientBoostingClassifier` (or `GradientBoostingClassifier`) tuned via a small grid/random search within CV.
4. Calibrate probabilities (`CalibratedClassifierCV`, isotonic or sigmoid) — `score.py`'s delay-at-5%-cutoff metric depends on well-ordered, well-calibrated `p_eot`, not just accuracy.
5. Only after this is scored and logged: optionally try a small PyTorch model (e.g., 1–2 layer GRU/1D-CNN over the same causal frame-level features) purely as a comparison. Log both results; ship whichever scores better, but don't abandon the classical pipeline as your safety net.

---

## 5. Workflow / Time-boxing (120 min total, ~0–15 min already used on problem framing)

- **0–15 min**: unzip data, inspect `labels.csv` (class balance, pause-duration distribution, turn lengths), sanity-listen to a few clips, confirm sample rates.
- **15–45 min**: build the causal feature-extraction pipeline; generate the pooled feature table for both languages.
- **45–70 min**: train baseline + primary model, run `score.py` on both languages, write the first `RUNLOG.md` entry.
- **70–90 min**: iterate — add/drop features based on feature importances and error analysis (false cutoffs vs. missed cutoffs), recalibrate, rerun `score.py` after every change, log each run.
- **90–105 min** *(only if ahead of schedule)*: try the stretch PyTorch model, compare, log.
- **105–115 min**: finalize `predict.py` CLI, generate final `predictions.csv` for both languages, re-verify causality by re-reading the feature function.
- **115–120 min**: generate `SUMMARY.html`, finalize `NOTES.md` and `RUNLOG.md`.

---

## 6. Causality Self-Check (must be literally true in code, not just in prose)

- The feature function must take `pause_start` and internally do something equivalent to `wav[:int(pause_start * sr)]` before any computation — no parameter or code path should have access to `pause_end` or later audio.
- Add an explicit assertion or comment block in `predict.py`/feature code demonstrating this slice, so it's auditable at a glance.
- Never use `pause_end` for anything except computing training labels/durations of **past** pauses within the same turn (which is fine, since those are before the current `pause_start`).

---

## 7. Deliverable Checklist

- [ ] `SUMMARY.html` — solution, results, graphs, human-vs-agent breakdown, why it beats the ~1600ms silence-only baseline
- [ ] `predict.py` — CLI exactly as: `python predict.py --data_dir <folder> --out predictions.csv`
- [ ] `predictions.csv` for `eot_data/english` and `eot_data/hindi` (`turn_id,pause_index,p_eot`)
- [ ] `RUNLOG.md` — score + 1–2 lines per run, every run, no exceptions
- [ ] `NOTES.md` — ≤10 sentences: signal used, failure modes, next-day plan

---

## 8. Differentiation Note (why this matters for grading)

Grading is explicitly based on **what the human adds beyond default coding-agent output**, since graders already know the coding-agent-only baseline score. So: don't just accept the first working pipeline. Explicitly do (and note in `RUNLOG.md`/`NOTES.md`):
- Inspect feature importances from the GBM and prune/add features accordingly.
- Do error analysis: look at specific false-cutoff and missed-cutoff cases — is it short backchannel-like pauses, trailing-off pitch, language differences?
- Sanity-check pitch extraction quality on a few clips (F0 tracking can be noisy) before trusting pitch features.
- Re-run `score.py` after each real change and keep every entry in `RUNLOG.md`, even failed experiments — that log itself is graded.
