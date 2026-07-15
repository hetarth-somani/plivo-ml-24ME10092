# NOTES

_Fill in <= 10 sentences after first scored run._

1. **Signal used**: Energy/RMS decay slope and final level into the pause (4 trailing windows: 100ms, 300ms, 500ms, full turn); F0 slope and voiced-frame ratio (falling pitch + reduced voicing = completion cue); turn-elapsed time, pause index, and prior-pause duration statistics.
2. **Failure modes**: The model struggles with short backchannels (e.g., "uh-huh") and early false cutoffs in English where probability is assigned close to 0.95, mistaking them for turn ends.
3. **Language differences**: Hindi exhibited a slightly lower AUC (0.711) compared to English (0.747), suggesting the language-agnostic features capture English turn-taking dynamics slightly better.
4. **Pitch tracking**: F0 tracking can be noisy, but grouping features over trailing windows mitigated the impact of momentary pitch errors.
5. **Feature importance**: Energy levels and timing variables (like elapsed turn time) proved more dominant and reliable than fine pitch dynamics.
6. **Future work**: With one more day, I would add final-syllable lengthening features, energy inter-quartile range, and experiment with a 1D-CNN over frame-level features.
