# Chapter 22: run records

Records in `firing/` (from `labs/ch22/firing_model.py`). They come from a clean clone of commit `06dce85` and equal the first run in every digit, timings aside. The first full run took 7 minutes 24 s with ten processes, the recorded one 9 minutes 38 s and its short run 1 minute 21 s. The checks were written before the first run. All pass on the short and the full run.

| Check | Demanded | Found | Result |
|---|---|---|---|
| M1 | probabilities of the three events add up to one on 2,000 random scenes, and the density of a single echo integrates to its probability | within 7.7e-14 and 8.1e-15 | pass |
| M2 | 400,000 played firings of each of 12 scenes agree with the enumeration, in the counts (chi-square) and the ranges of single echoes (Kolmogorov-Smirnov) | smallest p-values 0.052 and 0.052 | pass |
| M3 | two equal pulses give one maximum exactly up to a separation of 2 sigma, at the midpoint | no error in 1,000 separations, midpoint within 3e-15 m | pass |
| M4 | P(nothing) of one opaque element by hand | 0.300450 both | pass |
| D1 | the earlier echo is the nearer in pairs more than 10 cm apart | all but 6 of 8,494,704 | pass |
| D2 | pairs with the same range have the same intensity | all 189,860,073 | pass |

M1 shows only that the enumeration is complete. M2 uses separate code, which shares the signal and the definition of an echo with the enumeration.

Counts over 6,828 sweeps: 396,712,789 returns, 198,354,796 pairs, 63,837,207 of 262,195,200 firings empty (the number Chapter 11 found with its own reader), 3,197 firings with one point, 39 pairs between 0.1 mm and 25 cm apart, the closest 1.2 cm. One pair in 100,000 is closer than 0.23 m, one in 1,000 closer than 0.58 m.

Decided before the run: the event "no echo" is left out of the main model of Part F.

Corrected on the pages after the run:

- The pulse of 0.155 m was read from the smallest separation in every 20th sweep, 0.31 m. All sweeps have closer pairs, and the depth steps of Chapter 6 give 0.45 to 0.70 m. The lab still uses 0.155 m
- Independence of detections was called untestable on a walk. Neighbouring firings on one surface test it, and refute it (Section 22.9)
- Nothing was said to bound how often both points of a firing are removed. Bright flat surfaces bound it (Section 22.10)

The pages compute their own results, which are not in the records: the light shares at edges, the positions of merged echoes, the detection curve, the pairs of missed neighbours and the forecast of edges. Two rules were written before those runs. The independence test would refute independence at more than twice the expected number of pairs with p < 0.01, and did. A forecast that uses the brightness of the neighbours would count as useful if its misfit fell below the 0.12 to 0.14 of Chapter 6's model. It came to 0.11 to 0.12 against 0.11 without brightness, so brightness was not used.

## Added after an outside review

`detection/full.json`, from `labs/ch22/detection.py` (every 20th sweep, as on the pages): the returns nearer than 1 m come from the rig. They are 122,585 of 4,680,222 firings on smooth surfaces, and 83 to 89 % of those with intensities from 5 to 22. The curve of Section 22.5 with them has its threshold at 7.1 and its width at 0.40. Without them it has 10.2 and 0.28, and for the rig alone 8.4 and 0.24.

Neighbours missed together, expected number formed within channel and range band:

| Pairs | both missed | expected | ratio |
|---|---:|---:|---:|
| beyond 1 m (page) | 197 | 55.4 | 3.6 |
| 1 to 20 m | 142 | 40.0 | 3.5 |
| all | 306 | 80.2 | 3.8 |

The exact p-value (sum of hypergeometric counts) is below 1e-80 in each row. The earlier statement "more than twenty times" came from bins that mix channels and ranges.

`detection/close_pairs.json`, from `labs/ch22/close_pairs.py`: two merging pulses can leave two maxima at any small separation. Expected in the whole walk below 25 cm: 22, 15, 7 and 3 pairs for pulses of 0.45, 0.5, 0.6 and 0.7 m, against 39 found. It is an estimate of the size only.
