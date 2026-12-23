# Chapter 42: run records

`labs/ch42/ledger.py`, record `ledger.json`.

| Check | Demanded | Result | |
|---|---|---|---|
| K1 | every failure in a list kept by hand is found in the records | all found | pass |

- First version of the ledger: kept the last instance of a check and missed Chapter 9's P2. K1 found it
- Second version: missed checks stored as a bare true or false, among them S2 of Chapter 2. K1 could not find it, because the hand list lacked it as well
- The hands-on page counts both shapes. The lab counts the first and lists the second apart, so its totals are smaller
- 23 December: the hand list was completed. The first one named 26 failures of 18 chapters and lacked some that were on record then (F1 of Chapter 1, S2 and E3 of Chapter 2, B2 of Chapter 23). These and the failures of later records were added after a comparison with each record, and none was taken out. Failures that only a page reports, without a record, are not in the list: H1 and F2 of Chapter 23
- Seven of the listed failures stand in the records as a word, as one verdict per variant, or as numbers nobody had compared (Chapters 24, 37 and 39). K1 therefore also takes the verdicts that `docs/tools/results_table.py` reads one by one. `tests/test_ch42.py` fails if the hand list and the results page name different failures

Exercise 3 (window of 100 s in place of 10 s). The page first quoted a trial of 0.127 of a loss of 0.189, whose choice of sweeps was not stored. On 23 December four sets of 68 sweeps were scored with the page's code, and none gives both numbers: `inside[50::100]` 0.1283 of 0.1925, `[25::100]` 0.1228 of 0.1866, `[75::100]` 0.1298 of 0.1927, `[30::100]` 0.1316 of 0.1963. The exercise now quotes the first two

First worked question (slow or fast pose errors). The plan was written before any oracle map was made. A trial run on 68 other sweeps gave the same verdict as the run on the page. Predicted: "fast removed" gains less than 0.03, "slow removed" more than 0.08. Measured: 0.0044 and 0.195. Both held.

- The standard errors of the plan come from squares of 10 m. Chapters 13 and 40 found later that such squares are too small. With 40 m the pilot detects 0.089 in place of 0.053, and the verdict stays (added on 23 December, printed on the page)
- The kill rule reads "no refinement of many hours". It was applied only to refinements that reach 10 s, because the oracle says nothing about others. This narrowing was made after the result

Second worked question (roll of cam1). Predicted: a detectable difference above 0.25° for the lab's sample (0.22°, **failed**), and above 0.15° with every image (0.158° with the page's 340 instants; 0.147° with 675, **failed**). After a first run the estimate of the roll was changed from the lowest grid value to a fitted parabola. The lowest value gives 0.153° with 340 instants, above the limit like the parabola, and 0.170° with 675, where the two disagree. The limit of 0.15° therefore decides nothing here, and the page rests its verdict on camera and side of the walk being mixed. An earlier version gave 0.17° for the parabola with 675 instants, which was the value of the other estimate. Program `labs/ch42/more_instants.py`, records `more_instants/roll_340.json` and `more_instants/roll_675.json`. Chapter 9's P2 stays failed as written.
