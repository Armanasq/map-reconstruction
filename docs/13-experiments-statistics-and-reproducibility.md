# 13. Experiments, statistics and reproducibility

Chapter 12 produced a precision and a recall. On their own they say nothing about whether the next method is better. That needs one more number: how far the score moves when nothing about the method changes. This chapter measures it on Keble College 04, from two maps built the same way from different sweeps, and turns it into the smallest improvement the sequence can show.

## 13.1 Why neighbouring points are not independent samples

Precision at 5 cm is a share of map points, so the textbook error bar is the binomial one, $\sqrt{p(1-p)/n}$. For a map of ten million points it comes out at about one part in ten thousand, which would make almost any difference between two maps significant.

It is wrong, because the points are not separate draws. A wall that the map places 4 cm too far out puts every one of its thousand points on the same side of the threshold. A tree that moved in the wind between the survey and the walk does the same. The errors come in surfaces, and the number of independent pieces of evidence is closer to the number of surfaces than the number of points. Treating ten million correlated points as ten million coin tosses claims far more certainty than the data holds.

How far off is easy to measure. For map A in the lab below, 10,070,832 points with a precision of 0.824 at 5 cm, the binomial standard error is 0.00012. Resampling 10 m squares of ground instead of single points gives 0.0149, 124 times larger. Turned around, the map carries about as much information about its precision as 660 independent points would.

## 13.2 Spatial blocks and the block bootstrap

The bootstrap estimates an error bar by resampling the data and recomputing the statistic. To respect the correlation, the unit of resampling has to be large enough that two units are roughly independent. Here the unit is a square of the ground plane: all points, of both maps and of the survey, whose $x$ and $y$ fall in the same square go in or out together.

Each resample draws as many blocks as there are, with replacement, and recomputes precision as total hits over total points, weighted by how often each block was drawn. Recall is computed the same way over the survey points. Two thousand resamples give the spread.

Block size is a choice, and it is reported rather than hidden. If blocks are smaller than the correlation length, the error is underestimated, so it grows with block size until the blocks are large enough. Past that point it should level off, but with fewer blocks it also gets noisier. The lab uses 5, 10 and 20 m squares and reports all three.

The test for the code is the case where the answer is known. With one point per block, the bootstrap must give the binomial error; with blocks whose points all agree, it must give the binomial error of the number of blocks. Both are in `tests/test_ch13.py`.

## 13.3 The minimum detectable effect, computed before building anything

A comparison of two methods has a smallest true difference that it can reliably show. For a two-sided test at 5 % with 80 % power,

$$\text{MDE} = (z_{0.975} + z_{0.80})\,\sigma_\Delta = (1.96 + 0.84)\,\sigma_\Delta \approx 2.8\,\sigma_\Delta ,$$

where $\sigma_\Delta$ is the standard error of the difference between the two methods' scores. A true improvement of exactly one MDE is found four times out of five; a smaller one is found less often, and a finding of "no difference" says little about it.

The number belongs before the work. If a method is expected to raise precision at 5 cm by 0.005 and the MDE on the available data is three times that, building it and scoring it on this sequence cannot answer the question, whatever the outcome. The options are to find more data, change the measure, or not ask. Changing the method to get a larger number on the same data is not one of them.

On Keble College 04, with 10 m blocks, $\sigma_\Delta$ is 0.00059 for precision at 5 cm and 0.00056 for recall, so the MDE is 0.0017 and 0.0016. A few comparisons from Chapter 12 against that line:

| Change | effect on precision at 5 cm | against the MDE |
|---|---:|---|
| the whole map shifted 1 cm | −0.0006 | below it |
| the whole map shifted 2 cm | −0.0059 | 3.6 times above |
| 1 cm voxels replaced by 2 cm | −0.0116 | 7 times above |

So a centimetre of systematic error is invisible to this metric on this sequence, and two centimetres are not. That is the resolution the rest of the course works with.

One caveat about what this MDE covers. It comes from two maps that differ only in which sweeps they use, so it is the floor set by the data. Two different methods run on the same sweeps can differ in ways that vary more from block to block, and their $\sigma_\Delta$ has to be computed from their own paired bootstrap. Chapter 14 does that for its first comparison.

## 13.4 Paired comparisons of two maps

Two methods run on the same sweeps see the same walls, the same trees and the same people walking past. Much of what makes a block hard is shared, and it cancels in the difference. That is why $\sigma_\Delta$ above is computed by resampling the *same* blocks for both maps, not by combining their separate errors.

The lab builds the comparison where the true difference is zero. Map A uses every 20th sweep with an available pose; map B uses the sweeps 10 later, one second apart in time. Same method, same scene, disjoint data. Any difference between their scores is noise, and the bootstrap has to account for it.

Maps A and B have 10.07 and 10.05 million points. Precision at 5 cm is 0.8242 and 0.8235, recall 0.7149 and 0.7144. The differences, 0.0006 and 0.0004, are 1.10 and 0.78 standard errors of the paired difference. N1 passes.

Recall here is lower than Chapter 12's 0.805, which used every 10th sweep. A and B each use every 20th, and fewer sweeps cover less of the survey. Precision barely moves (0.824 against 0.823), since it is a property of the points that are there, not of how many there are.

<!-- generated:floor-table -->
| Map | points | precision at 5 cm | recall at 5 cm, within 15 m of the path |
|---|---:|---:|---:|
| A | 10,070,832 | 0.8242 | 0.7149 |
| B | 10,052,332 | 0.8235 | 0.7144 |
| A − B | | +0.0006 | +0.0004 |
| A − B in standard errors (10 m blocks) | | +1.10 | +0.78 |
<!-- /generated:floor-table -->

## 13.5 Tuning budgets, held-out data and multiple comparisons

A setting tuned on the sequence it is scored on looks better there than it is. Try ten voxel sizes, keep the best, and the best is partly the one whose noise happened to fall the right way. Two habits limit this.

The first is a budget, fixed before tuning: which settings, how many, and on which sequences. Chapter 10 split the data before any method existed. Keble College 02 to 05 are for development. Christ Church 02 and Radcliffe Observatory Quarter 01, two other sites, are held out and will be opened once, in Part I, with methods and settings frozen. A score on them is the only one in the course that no choice was fitted to.

The second is to pay for the number of comparisons. With $k$ comparisons and a family-wide error rate of 5 %, the Bonferroni rule tests each at $0.05/k$. For $k = 10$ the two-sided critical value rises from 1.96 to 2.81, and the MDE from $2.8\,\sigma_\Delta$ to $3.65\,\sigma_\Delta$. A study that compares many settings on one sequence needs larger effects to show anything.

## 13.6 Acceptance criteria written before the run

Every lab in this course has checks written before its code ran, a small run on real data first, and at least one answer known from somewhere else: a manual, a paper, a second reader, a hand calculation. When a check fails, the work on that line stops until a test finds the cause. The check is not loosened and the data is not filtered until it passes.

Several checks have failed so far and are left as failures, each with its cause:

| Chapter | Check | What happened |
|---|---|---|
| 9 | P2, camera roll | camera 1's roll is off by 0.30°; one rig rotation, a translation and the intrinsics were each tested and rejected as the cause |
| 10 | V2, camera rates | the cameras run at 19.8 Hz, not 20; frames were dropped, every interval a multiple of 50 ms |
| 11 | T2, sweep span | the sensor's revolution period varies from 96 to 102 ms, so a sweep is not always 100 ms |
| 12 | G1, known shift | the plane model mispredicts precision where the surface is not planar |

A failed check is a result. It records where the data or the model differs from what was assumed, and each of these changed something later.

## 13.7 Provenance

A number in a chapter is only useful if a reader can find what produced it. Every lab writes `run.json` next to its outputs, through `recon3d/runrec.py`:

- the git commit, and whether the working tree had uncommitted changes
- the configuration, with a hash of it
- the size and SHA-256 of every input file
- the machine: CPU, memory, GPUs and package versions
- start, end, peak memory and how the run ended

Before a chapter is published, its labs are run again from a fresh clone of the published commit, and the outputs are compared byte for byte with the ones the chapter was written from. The records of that run go in `results/`. A `"dirty": true` in a published record would mean the code that produced it is not the code in the repository, and it does not get published.

Charts and tables in the chapters are generated from these files by each chapter's `chart.py`, never typed in.

## The lab

`labs/ch13/floor.py` builds maps A and B as in Chapter 12 (duplicates removed, de-skewed, cropped to the survey's box, 1 cm voxels) and scores both at 5 cm. Precision uses every map point against the whole survey. Recall uses the survey points within 15 m of the path, where Chapter 12 showed the map can reach. One check was written before it ran:

- **N1** (calibration): with 10 m blocks, the difference between A and B is within 1.96 bootstrap standard errors, for precision and for recall. A and B differ only by chance, so a larger difference would mean the bootstrap underestimates

<!-- generated:block-table -->
| Blocks | number | SE precision, A | SE precision, A − B | MDE precision | SE recall, A | SE recall, A − B | MDE recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 m | 632 | 0.0090 | 0.0005 | 0.0014 | 0.01456 | 0.00046 | 0.00129 |
| 10 m | 204 | 0.0149 | 0.0006 | 0.0017 | 0.02134 | 0.00056 | 0.00156 |
| 20 m | 67 | 0.0224 | 0.0006 | 0.0017 | 0.03193 | 0.00055 | 0.00154 |
| points independent | | 0.0001 | 0.0002 | 0.0005 | 0.00006 | | |
<!-- /generated:block-table -->

<figure class="plate">
<!-- generated:fig13-1-chart -->
<svg class="chart" viewBox="0 0 640 300" role="img" aria-labelledby="f131t f131d">
<title id="f131t">Standard error of precision at 5 cm against block side, on a logarithmic scale</title>
<desc id="f131d">With 5 m blocks the standard error is 0.0090 for map A and 0.00052 for the difference A minus B. With 10 m blocks the standard error is 0.0149 for map A and 0.00059 for the difference A minus B. With 20 m blocks the standard error is 0.0224 for map A and 0.00062 for the difference A minus B. Treating points as independent gives 0.00012.</desc>
<line class="grid" x1="64" x2="450" y1="256.0" y2="256.0"/><text class="tick" x="58" y="260.0" text-anchor="end">0.0001</text>
<line class="grid" x1="64" x2="450" y1="176.7" y2="176.7"/><text class="tick" x="58" y="180.7" text-anchor="end">0.001</text>
<line class="grid" x1="64" x2="450" y1="97.3" y2="97.3"/><text class="tick" x="58" y="101.3" text-anchor="end">0.01</text>
<line class="grid" x1="64" x2="450" y1="18.0" y2="18.0"/><text class="tick" x="58" y="22.0" text-anchor="end">0.1</text>
<text class="tick" x="84.0" y="272" text-anchor="middle">5 m</text>
<text class="tick" x="199.3" y="272" text-anchor="middle">10 m</text>
<text class="tick" x="430.0" y="272" text-anchor="middle">20 m</text>
<text class="tick" x="257.0" y="294" text-anchor="middle">side of the square blocks</text>
<line class="ref" x1="64" x2="450" y1="249.7" y2="249.7"/>
<polyline class="line s1" points="84.0,100.8 199.3,83.7 430.0,69.5"/>
<circle class="dot s1" cx="84.0" cy="100.8" r="4"><title>map A, 5 m blocks: 0.0090</title></circle>
<circle class="dot s1" cx="199.3" cy="83.7" r="4"><title>map A, 10 m blocks: 0.0149</title></circle>
<circle class="dot s1" cx="430.0" cy="69.5" r="4"><title>map A, 20 m blocks: 0.0224</title></circle>
<polyline class="line s2" points="84.0,199.5 199.3,194.9 430.0,192.9"/>
<circle class="dot s2" cx="84.0" cy="199.5" r="4"><title>difference A − B, 5 m blocks: 0.0005</title></circle>
<circle class="dot s2" cx="199.3" cy="194.9" r="4"><title>difference A − B, 10 m blocks: 0.0006</title></circle>
<circle class="dot s2" cx="430.0" cy="192.9" r="4"><title>difference A − B, 20 m blocks: 0.0006</title></circle>
<line class="line s1" x1="458" x2="472" y1="69.5" y2="69.5"/><text class="lab" x="478" y="73.5">map A</text>
<line class="line s2" x1="458" x2="472" y1="192.9" y2="192.9"/><text class="lab" x="478" y="196.9">difference A − B</text>
<line class="ref" x1="458" x2="472" y1="249.7" y2="249.7"/><text class="lab" x="478" y="253.7">points independent</text>
<text class="tick" x="58" y="12" text-anchor="end">log scale</text>
</svg>
<!-- /generated:fig13-1-chart -->
<figcaption><b>Figure 13.1.</b> Bootstrap standard error of precision at 5 cm against the side of the blocks, for map A alone and for the paired difference between A and B. Dashed: the binomial error of A, which treats every point as independent. Logarithmic scale. Code: <code>labs/ch13/floor.py</code>, <code>chart.py</code>.</figcaption>
</figure>

Figure 13.1 shows two things the table holds in numbers.

The error of map A alone keeps growing with the block: 0.0090, 0.0149 and 0.0224 for 5, 10 and 20 m squares. Precision varies with what is in a block, walls or trees or gravel, at every scale the sequence has, so the error of a single map's score never settles. With 67 blocks of 20 m, the estimate is also getting noisy itself.

The error of the difference levels off: 0.00052, 0.00059 and 0.00062. Most of what makes a block hard is in both maps and cancels. What is left, which sweeps happened to see which wall, is correlated over less than about 10 m. The paired error is 25 times smaller than the error of either map, and 3.5 times larger than the binomial error of the difference, 0.00017. A paired comparison is what makes small effects measurable at all, and the binomial formula would still overstate its certainty three times over.

N1 is weaker evidence than it looks. It is one draw: a single pair of maps whose difference fell within the expected range. A bootstrap that underestimated by 30 % would pass it most of the time. A stronger test uses many disjoint pairs, every 20th sweep at ten offsets, and checks that the spread of their differences matches the bootstrap's. That is Exercise 5.

## Run it yourself

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch13.floor runs/ch13/floor --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch13.floor runs/ch13/floor
python labs/ch13/chart.py runs/ch13
```

The full run took 2 min 52 s on the course's compute server with 16 processes, with a peak of 8.1 GB. The records of the published run are in `results/ch13/`. The bootstrap is seeded, so its standard errors are reproducible to the last digit. Values to compare:

| File and key | Value |
|---|---|
| `floor/full/floor.json`, `A.precision` | 0.824151 |
| `floor/full/floor.json`, `by_block["10"].se_precision_diff` | 0.000590 |
| `floor/full/floor.json`, `N1.z_precision` | 1.096 |

## Exercises

1. **The binomial error.** Map A has 10,070,832 points and a precision of 0.8242. What standard error does the binomial formula give?
   *Answer: $\sqrt{0.8242 \cdot 0.1758 / 10{,}070{,}832} = 0.00012$*
2. **Effective sample size.** With 10 m blocks the bootstrap gives 0.0149. How many independent points would give that error?
   *Answer: $0.8242 \cdot 0.1758 / 0.0149^2 \approx 650$ (the lab's unrounded values give 656)*
3. **Ten settings.** A study tries ten voxel sizes on Keble College 04 and controls the family-wide error at 5 % with Bonferroni. What is its MDE for precision at 5 cm, with $\sigma_\Delta = 0.00059$?
   *Answer: $(2.81 + 0.84) \cdot 0.00059 = 0.0022$*
4. **Power.** A method is expected to raise precision at 5 cm by 0.001. How often would a single paired comparison on this sequence detect it?
   *Answer: $\Phi(0.001/0.00059 - 1.96) = \Phi(-0.26) \approx 0.40$, four times in ten*
5. **A better N1.** Write the stronger calibration test from the lab section: ten disjoint pairs of maps, every 20th sweep at offsets 0 and 10, 1 and 11, up to 9 and 19. What should the standard deviation of their ten differences be, and how far from it can ten values plausibly fall?
   *Answer: about $\sigma_\Delta = 0.00059$. With ten values, the sample standard deviation has a relative error of about $1/\sqrt{2 \cdot 9} \approx 24\,\%$, so values from about 0.0003 to 0.0009 are unremarkable. Even ten pairs only catch a bootstrap that is off by a factor of two or more. The pairs are also not fully independent: their sweeps interleave in time and see the same scene*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall. [doi:10.1201/9780429246593](https://doi.org/10.1201/9780429246593). [P]
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3), 1217–1241. [doi:10.1214/aos/1176347265](https://doi.org/10.1214/aos/1176347265). Resampling blocks of consecutive observations with replacement. [P]
- Lahiri, S. N. (2003). *Resampling Methods for Dependent Data*. Springer. [doi:10.1007/978-1-4757-3803-2](https://doi.org/10.1007/978-1-4757-3803-2). Chapter 12, spatial data. [P]
- Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8), 913–929. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881). Blocking by space for dependent data. It also warns that blocks can overstate the error when the target is interpolation between nearby points, which is the case for a map scored against a survey of the same place. [P]
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. Lawrence Erlbaum. [doi:10.4324/9780203771587](https://doi.org/10.4324/9780203771587). Power analysis. [P]

## State of this chapter

| Item | Status |
|---|---|
| 13.1–13.4 | written; block bootstrap tested against two known answers (`tests/test_ch13.py`) |
| 13.5–13.7 | written |
| Lab | N1 passes, one pair only (see the lab section) |
| Exercises | answers checked by hand |
| Re-run from a clean clone of commit `6d52ac4` | smoke and full outputs byte-identical; 59 tests pass |
