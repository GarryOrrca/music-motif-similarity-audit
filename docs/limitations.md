# Limitations and Future Work

## Limitations

This repository is intentionally narrow and should not be interpreted as a full music-copyright analysis system.

1. **Synthetic data only**  
   The dataset is generated from controlled transformations. It does not represent the full diversity of real compositions, recordings, genres, arrangements, or production styles.

2. **Symbolic motifs only**  
   The prototype analyzes sequences of pitches and durations. It does not analyze audio waveforms, timbre, harmony, lyrics, instrumentation, mixing, or recording characteristics.

3. **Short motif focus**  
   The model studies short melodic fragments, not complete songs or long-form musical structure.

4. **No legal conclusions**  
   Similarity scores are not legal determinations. Human expert review remains essential.

5. **Simplified labels**  
   Positive labels are based on known synthetic transformations, while real similarity judgments are contextual and often contested.

6. **Genre and cultural limitations**  
   The generator emphasizes simple melodic motion and does not encode the conventions of specific musical traditions.

## Future work

Future versions could improve practical relevance by adding:

- Public-domain melody corpora.
- MIDI parsing utilities.
- Audio-to-symbolic melody extraction.
- Phrase alignment and local similarity matching.
- Human-in-the-loop review dashboards.
- Uncertainty estimation and calibration.
- Genre-specific evaluation.
- Fairness analysis to reduce over-flagging of styles with shared musical formulas.
- Integration with transparent reports explaining why a pair was flagged.
