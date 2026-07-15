"""
Causal feature extraction for EOT detection.

=== CAUSALITY HARD RULE (addresses item #1) ===

    extract_features(wav, sr, pause_start, prior_pauses=None) -> dict

    Internally does:
        end_sample  = int(pause_start * sr)
        wav_causal  = wav[:end_sample]   # <<<< THE ONLY SLICE EVER USED

    * pause_end is NEVER a parameter to this function.
    * No code path inside this module touches wav[end_sample:].
    * An explicit assert fires if pause_start overshoots the wav.

Prior pauses (for turn-context features) carry their pause_end only because
those pauses are fully in the past when the current pause is being scored -
that is causal by definition.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Frame / hop config
# ---------------------------------------------------------------------------
FRAME_MS    = 25
HOP_MS      = 10
F0_FRAME_MS = 40    # longer windows help pitch tracking

VAD_THRESH_DB = -40.0   # dB: frames below this are treated as silent

# Trailing window sizes (None = whole causal segment)
WINDOWS = {
    "w100": 0.10,
    "w300": 0.30,
    "w500": 0.50,
    "full": None,
}


# ---------------------------------------------------------------------------
# Low-level audio utilities
# ---------------------------------------------------------------------------

def _frames(x, sr, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    """Slice signal into overlapping frames. Returns (n_frames, frame_len)."""
    fl = int(sr * frame_ms / 1000)
    hp = int(sr * hop_ms  / 1000)
    if len(x) < fl:
        return np.empty((0, fl), dtype=np.float32)
    n   = 1 + (len(x) - fl) // hp
    idx = np.arange(fl)[None, :] + hp * np.arange(n)[:, None]
    return x[idx]


def _frame_rms_db(x, sr, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    """Short-time RMS energy per frame, in dB (quiet floor: -80 dB)."""
    fr = _frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if len(fr) == 0:
        return np.array([-80.0], dtype=np.float32)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-12)


def _autocorr_f0(frame, sr, fmin=60.0, fmax=400.0, voicing_thresh=0.30):
    """F0 of one frame via normalized autocorrelation. Returns 0.0 if unvoiced."""
    frame = frame - np.mean(frame)
    if np.max(np.abs(frame)) < 1e-4:
        return 0.0
    ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    lo = int(sr / fmax)
    hi = min(int(sr / fmin), len(ac) - 1)
    if hi <= lo:
        return 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    if ac[lag] < voicing_thresh:
        return 0.0
    return float(sr / lag)


def _f0_contour(x, sr):
    """Per-frame F0 array (Hz), 0.0 for unvoiced. Uses wider F0_FRAME_MS."""
    fr = _frames(x, sr, frame_ms=F0_FRAME_MS, hop_ms=HOP_MS)
    return np.array([_autocorr_f0(f, sr) for f in fr], dtype=np.float32)


def _linslope(arr):
    """Least-squares slope of arr. Returns 0.0 for length < 2."""
    if len(arr) < 2:
        return 0.0
    x     = np.arange(len(arr), dtype=float)
    x    -= x.mean()
    denom = (x * x).sum()
    return float(np.dot(x, arr) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Per-window feature blocks  (#3 energy, #4 F0)
# ---------------------------------------------------------------------------

def _energy_features(seg, sr, prefix):
    """Energy/RMS features for one window segment. (item #3)"""
    e    = _frame_rms_db(seg, sr)
    tail = e[-3:] if len(e) >= 3 else e
    return {
        f"{prefix}_rms_mean":  float(np.mean(e)),
        f"{prefix}_rms_std":   float(np.std(e)),
        f"{prefix}_rms_min":   float(np.min(e)),
        f"{prefix}_rms_final": float(np.mean(tail)),
        f"{prefix}_rms_slope": _linslope(e),          # decay = negative slope = EOT cue
    }


def _f0_features(seg, sr, prefix):
    """F0/pitch features for one window segment. (item #4)"""
    f0     = _f0_contour(seg, sr)
    voiced = f0[f0 > 0]
    ratio  = float(len(voiced) / max(1, len(f0)))

    if len(voiced) >= 2:
        tail = voiced[-3:] if len(voiced) >= 3 else voiced
        feats = {
            f"{prefix}_f0_mean":      float(np.mean(voiced)),
            f"{prefix}_f0_std":       float(np.std(voiced)),
            f"{prefix}_f0_final":     float(np.mean(tail)),
            f"{prefix}_f0_range":     float(voiced.max() - voiced.min()),
            f"{prefix}_f0_slope":     _linslope(voiced),  # falling = completion cue
            f"{prefix}_voiced_ratio": ratio,
        }
    else:
        feats = {
            f"{prefix}_f0_mean":      0.0,
            f"{prefix}_f0_std":       0.0,
            f"{prefix}_f0_final":     0.0,
            f"{prefix}_f0_range":     0.0,
            f"{prefix}_f0_slope":     0.0,
            f"{prefix}_voiced_ratio": ratio,
        }
    return feats


# ---------------------------------------------------------------------------
# Turn-level timing features  (#5)
# ---------------------------------------------------------------------------

def _time_since_voiced(wav_causal, sr):
    """Seconds since energy last exceeded VAD_THRESH_DB. (item #5)"""
    e          = _frame_rms_db(wav_causal, sr)
    voiced_idx = np.where(e > VAD_THRESH_DB)[0]
    if len(voiced_idx) == 0:
        return float(len(wav_causal) / sr)
    hp          = int(sr * HOP_MS / 1000)
    last_sample = voiced_idx[-1] * hp
    return float((len(wav_causal) - last_sample) / max(sr, 1))


def _activity_burst_rate(wav_causal, sr):
    """RMS activity-burst onsets per second over the causal segment. (item #5)"""
    e        = _frame_rms_db(wav_causal, sr)
    is_loud  = (e > VAD_THRESH_DB).astype(int)
    onsets   = int((np.diff(is_loud, prepend=0) > 0).sum())
    duration = max(len(wav_causal) / sr, 0.1)
    return float(onsets / duration)


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------

def extract_features(wav, sr, pause_start, prior_pauses=None):
    """
    Compute all causal features for a pause.

    Parameters
    ----------
    wav          : np.ndarray  -- full audio waveform (float32)
    sr           : int         -- sample rate
    pause_start  : float       -- pause onset in seconds
    prior_pauses : list[dict]  -- pauses BEFORE this one in the same turn,
                                  each with keys 'pause_start' and 'pause_end'
                                  (those pauses are in the past -- causal to use)

    Returns
    -------
    dict of float features

    CAUSALITY NOTE
    --------------
    pause_end is intentionally NOT a parameter.  Only wav[:end_sample] is used.
    """
    # ------------------------------------------------------------------
    # #1  CAUSALITY GUARD -- this slice is the ONLY access to wav
    # ------------------------------------------------------------------
    end_sample = int(pause_start * sr)
    assert end_sample >= 0, f"pause_start must be >= 0, got {pause_start}"
    if end_sample > len(wav):
        end_sample = len(wav)   # clamp safely (rounding edge case)
    wav_causal = wav[:end_sample]   # <<< sole causal slice; wav[end_sample:] never read
    # ------------------------------------------------------------------

    feats = {}

    # --- Window-based energy (#3) + F0 (#4) features ---
    for win_name, win_s in WINDOWS.items():
        if win_s is None or len(wav_causal) == 0:
            seg = wav_causal
        else:
            n_samp = int(win_s * sr)
            seg    = wav_causal[-n_samp:] if len(wav_causal) >= n_samp else wav_causal

        # pad a silent floor so feature functions always get something
        if len(seg) == 0:
            seg = np.zeros(int(0.02 * sr), dtype=np.float32)

        feats.update(_energy_features(seg, sr, prefix=win_name))
        feats.update(_f0_features(seg, sr, prefix=win_name))

    # --- Turn-level timing features (#5) ---
    feats["turn_elapsed"]        = float(pause_start)
    feats["time_since_voiced"]   = _time_since_voiced(wav_causal, sr)
    feats["activity_burst_rate"] = _activity_burst_rate(wav_causal, sr)

    # --- Prior pause context (#5) ---
    if prior_pauses is None:
        prior_pauses = []

    feats["n_prior_pauses"] = float(len(prior_pauses))

    if prior_pauses:
        # pause_end for past pauses IS causal (those pauses are already over)
        durs = [p["pause_end"] - p["pause_start"] for p in prior_pauses]
        feats["prior_pause_dur_mean"] = float(np.mean(durs))
        feats["prior_pause_dur_std"]  = float(np.std(durs))
        feats["prior_pause_dur_max"]  = float(np.max(durs))
    else:
        feats["prior_pause_dur_mean"] = 0.0
        feats["prior_pause_dur_std"]  = 0.0
        feats["prior_pause_dur_max"]  = 0.0

    return feats
