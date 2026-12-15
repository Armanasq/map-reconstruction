# 8. Inertial sensing

The rig's IMU writes 400 samples a second: three accelerations and three angular rates. Integrated twice, they give the motion of the rig with no reference to anything outside it, and that is their appeal. They also go wrong within seconds. On Keble College 04, integrating the raw samples from a perfect start leaves the position 16 m out after 10 s.

This chapter measures why, with the reference trajectory as the yardstick. The usual first step, estimating bias and noise from a stationary segment, is not available. The rig never stood still: at a median 1.2 m/s, the longest stretch below 2 cm/s and 0.02 rad/s lasts 0.2 s. Everything below is measured against motion the trajectory describes.

## 8.1 What an accelerometer and a gyroscope measure

A gyroscope measures angular velocity, $\boldsymbol\omega$, of its own frame relative to an inertial frame, expressed in its own axes. An accelerometer measures **specific force**, not acceleration:

$$\mathbf f_I = R_{WI}^\top\,(\mathbf a_W - \mathbf g_W),$$

where $\mathbf g_W = (0, 0, -g)$. An accelerometer at rest reads $+g$ upwards, and one in free fall reads zero. Getting this sign or the frame wrong breaks everything downstream. The first seconds of this sequence read $|\mathbf f| \approx 9.65$ m/s², gravity plus the small accelerations of a hand.

Both sensors sit in the IMU frame $I$, which is neither the body frame $B$ of the trajectory nor the LiDAR frame. The calibration of the official dataset tools gives camera-to-IMU and camera-to-LiDAR transforms. Chained with the LiDAR-to-body transform of Chapter 4, they put the IMU turned 89.05° about the body's vertical axis and 3.9 cm above its origin. `recon3d/spires.py` keeps that chain as `T_BASE_IMU`.

## 8.2 Error models

Each axis of each sensor is modelled as

$$\tilde{\omega} = \omega + b_g + n_g, \qquad \dot b_g = n_{b_g},$$

and the same for specific force. Here $b$ is a **bias** that wanders slowly as a random walk, and $n$ is white noise. The white noise has a density $N$ in units per $\sqrt{\text{Hz}}$, so a sample at rate $f_s$ has standard deviation $N\sqrt{f_s}$. Kalibr's `imu.yaml` for this rig gives $N_g = 2.26\times10^{-4}$ rad/s/√Hz and $N_a = 1.10\times10^{-3}$ m/s²/√Hz, with random walks of $8.3\times10^{-6}$ and $3.4\times10^{-5}$ in the corresponding units. Scale-factor errors and misalignment between the axes complete the usual model. They are not separated here.

**Allan variance** separates these terms on a still sensor. Average the signal over windows of length $\tau$, and take half the mean squared difference between consecutive windows. White noise falls as $\tau^{-1/2}$, a random-walk bias rises as $\tau^{1/2}$, and the flat floor between them is the bias instability.

### Noise without a still sensor

White noise is fast, and walking is not. The second difference of 400 Hz samples, $x_{k+1} - 2x_k + x_{k-1}$, cancels any motion that is smooth over 5 ms and leaves $\sqrt6$ times the per-sample noise. A robust spread (1.4826 × MAD) of those differences ignores the rare large ones from impacts. Check N1, written before the run, required the densities measured this way to be within a factor of 3 of `imu.yaml`, above and below:

<!-- generated:noise-table -->
| Axis | measured density | `imu.yaml` | ratio |
|---|---:|---:|---:|
| gyroscope x | 0.000119 | 0.000226 | 0.53 |
| gyroscope y | 0.000135 | 0.000226 | 0.60 |
| gyroscope z | 0.000139 | 0.000226 | 0.61 |
| accelerometer x | 0.000623 | 0.0011 | 0.57 |
| accelerometer y | 0.000699 | 0.0011 | 0.64 |
| accelerometer z | 0.0013 | 0.0011 | 1.18 |
<!-- /generated:noise-table -->

N1 passed. The gyroscope and the horizontal accelerometer axes are quieter than the file says, by a factor of about 1.7. The file may hold values inflated on purpose, which keeps an estimator from trusting the IMU too much; it does not say. The vertical accelerometer is noisier than the file. Footsteps strike vertically, and their impacts are not smooth over 5 ms. That explanation was not tested.

### Bias against the reference

The trajectory gives the body's angular velocity, from consecutive rotations on a 20 Hz grid. Both it and the gyroscope were low-passed with the same Gaussian (0.1 s standard deviation) and compared. The two agree almost perfectly in shape: cross-correlating their magnitudes peaks at 0.99987, at an offset of −1 ms between the IMU clock and the trajectory. That is the resolution of the search.

Check X1 fitted the rotation between them by least squares (Kabsch) and required it within 1° of the calibration chain. It came out 0.91° away, and passed by little.

The gyroscope's bias is the mean residual: 4.4, 1.6 and 0.3 mrad/s on its three axes. Over 60 s windows it moved by 0.05, 0.27 and 0.02 mrad/s, so it is nearly constant over the 11 minutes. The Allan deviation of the residual falls from $1.9\times10^{-3}$ rad/s at 0.1 s to $6\times10^{-5}$ at 100 s without reaching a floor. The bias instability is below that, and the reference itself limits the measurement.

The accelerometer's mean residual is 0.13, −0.10 and −0.15 m/s². Its horizontal part, 0.16 m/s², is what a 0.93° tilt of gravity produces, $g\sin 0.93°$. That is about the misalignment X1 measured between the fitted and the calibrated rotation. So part of what looks like accelerometer bias may be a calibration error of the frames. With one sequence the two cannot be separated, and the lab removes both together as one bias.

## 8.3 Integrating, and why it drifts

Integration chains three steps: rotate with the gyroscope, turn specific force into acceleration with that rotation and gravity, then integrate acceleration twice. Errors enter at each step and grow with a power of time:

| Error | Position error after time $t$ |
|---|---|
| initial velocity $\delta v$ | $\delta v\,t$ |
| accelerometer bias $\delta b_a$, or initial tilt $\delta\theta$ | $\tfrac12\,\delta b_a\,t^2$, or $\tfrac12\,g\,\delta\theta\,t^2$ |
| gyroscope bias $\delta b_g$ | $\tfrac16\,g\,\delta b_g\,t^3$ |
| accelerometer white noise | $N_a\,t^{3/2}/\sqrt3$ |
| gyroscope white noise | $g\,N_g\,t^{5/2}/\sqrt{20}$ |

Tilt couples gravity, 9.81 m/s², into the horizontal, and that is why gyroscope errors dominate. A 1° tilt is a false horizontal acceleration of 0.17 m/s², or 8.6 m after 10 s.

The lab integrates the raw 400 Hz samples from 60 starts spread over the sequence. Each start takes position, attitude and velocity from the reference at the IMU, and runs for 10 s. Check D1 predicted that, with the sequence-mean biases removed, the median error would grow as $t^2$ to $t^3$ between 2 and 10 s, a log-log slope between 1.5 and 3.5.

<figure class="plate">
<!-- generated:fig8-1-chart -->
<svg class="chart" viewBox="0 0 640 320" role="img" aria-labelledby="f81t f81d">
<title id="f81t">Median position error of pure inertial integration against time</title>
<desc id="f81d">Both axes logarithmic. Without bias correction the error grows from 12 cm at 1 s to 16 m at 10 s. With the sequence-mean biases removed it is 7 cm at 1 s and 1.1 m at 10 s. With the initial-velocity error also removed it is 8 mm at 1 s and 0.87 m at 10 s. White noise alone predicts 0.8 mm at 1 s and 16 cm at 10 s. Values in the table below.</desc>
<line class="grid" x1="60" x2="470" y1="276.0" y2="276.0"/><text class="tick" x="54" y="280.0" text-anchor="end">0.1 mm</text>
<line class="grid" x1="60" x2="470" y1="233.0" y2="233.0"/><text class="tick" x="54" y="237.0" text-anchor="end">1 mm</text>
<line class="grid" x1="60" x2="470" y1="190.0" y2="190.0"/><text class="tick" x="54" y="194.0" text-anchor="end">1 cm</text>
<line class="grid" x1="60" x2="470" y1="147.0" y2="147.0"/><text class="tick" x="54" y="151.0" text-anchor="end">10 cm</text>
<line class="grid" x1="60" x2="470" y1="104.0" y2="104.0"/><text class="tick" x="54" y="108.0" text-anchor="end">1 m</text>
<line class="grid" x1="60" x2="470" y1="61.0" y2="61.0"/><text class="tick" x="54" y="65.0" text-anchor="end">10 m</text>
<line class="grid" x1="60" x2="470" y1="18.0" y2="18.0"/><text class="tick" x="54" y="22.0" text-anchor="end">100 m</text>
<text class="tick" x="93.8" y="292" text-anchor="middle">1 s</text>
<text class="tick" x="198.7" y="292" text-anchor="middle">2 s</text>
<text class="tick" x="337.5" y="292" text-anchor="middle">5 s</text>
<text class="tick" x="442.4" y="292" text-anchor="middle">10 s</text>
<text class="tick" x="265.0" y="314" text-anchor="middle">time since the start of integration</text>
<polyline class="ref" points="93.8,237.0 198.7,210.5 337.5,170.3 442.4,138.4"/>
<polyline class="line s2" points="93.8,143.5 198.7,118.3 337.5,81.6 442.4,52.3"/>
<circle class="dot s2" cx="93.8" cy="143.5" r="4"><title>no bias correction, 1 s: 0.12 m</title></circle>
<circle class="dot s2" cx="198.7" cy="118.3" r="4"><title>no bias correction, 2 s: 0.465 m</title></circle>
<circle class="dot s2" cx="337.5" cy="81.6" r="4"><title>no bias correction, 5 s: 3.32 m</title></circle>
<circle class="dot s2" cx="442.4" cy="52.3" r="4"><title>no bias correction, 10 s: 15.9 m</title></circle>
<polyline class="line s1" points="93.8,153.0 198.7,139.9 337.5,119.2 442.4,101.4"/>
<circle class="dot s1" cx="93.8" cy="153.0" r="4"><title>biases removed, 1 s: 0.0726 m</title></circle>
<circle class="dot s1" cx="198.7" cy="139.9" r="4"><title>biases removed, 2 s: 0.146 m</title></circle>
<circle class="dot s1" cx="337.5" cy="119.2" r="4"><title>biases removed, 5 s: 0.443 m</title></circle>
<circle class="dot s1" cx="442.4" cy="101.4" r="4"><title>biases removed, 10 s: 1.15 m</title></circle>
<polyline class="line s3" points="93.8,193.5 198.7,171.8 337.5,133.9 442.4,106.7"/>
<circle class="dot s3" cx="93.8" cy="193.5" r="4"><title>bias and velocity removed, 1 s: 0.0083 m</title></circle>
<circle class="dot s3" cx="198.7" cy="171.8" r="4"><title>bias and velocity removed, 2 s: 0.0265 m</title></circle>
<circle class="dot s3" cx="337.5" cy="133.9" r="4"><title>bias and velocity removed, 5 s: 0.202 m</title></circle>
<circle class="dot s3" cx="442.4" cy="106.7" r="4"><title>bias and velocity removed, 10 s: 0.866 m</title></circle>
<line class="line s2" x1="478" x2="492" y1="52.3" y2="52.3"/><text class="lab" x="498" y="56.3">no bias correction</text>
<line class="line s1" x1="478" x2="492" y1="101.4" y2="101.4"/><text class="lab" x="498" y="105.4">biases removed</text>
<line class="line s3" x1="478" x2="492" y1="115.4" y2="115.4"/><text class="lab" x="498" y="119.4">bias and velocity removed</text>
<line class="ref" x1="478" x2="492" y1="138.4" y2="138.4"/><text class="lab" x="498" y="142.4">white noise only</text>
</svg>
<!-- /generated:fig8-1-chart -->
<figcaption><b>Figure 8.1.</b> Median position error of pure inertial integration over 60 starts on Keble College 04, against the reference trajectory. Code: <code>labs/ch08/imu.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig8-1-table -->
| Time | no bias correction | biases removed | bias and velocity removed | white noise only |
|---:|---:|---:|---:|---:|
| 1 s | 12 cm | 7.26 cm | 0.83 cm | 0.0806 cm |
| 2 s | 46.5 cm | 14.6 cm | 2.65 cm | 0.333 cm |
| 5 s | 3.32 m | 44.3 cm | 20.2 cm | 2.86 cm |
| 10 s | 15.9 m | 1.15 m | 86.6 cm | 15.8 cm |
<!-- /generated:fig8-1-table -->

Without bias correction, the error is 16 m after 10 s. A gyroscope bias of 4.4 mrad/s alone gives $\tfrac16 \times 9.81 \times 0.0044 \times 10^3 = 7$ m. Removing the biases cuts the error to 1.1 m.

**D1 failed.** Its slope was 1.28, closer to linear than to quadratic. The error was already 7 cm after 1 s, which no bias or tilt of this size can produce that fast. A linear term points to the initial velocity. The reference gives position, and velocity has to be differentiated from it. Two reasonable ways of doing that, with and without light smoothing, disagree by a median of 5.8 cm/s (`motion` in the run record). To test that cause, the lab removed, for each start, the initial-velocity error that best explains its first second. Position error is exactly linear in initial velocity, so no new integration is needed. The error after 1 s fell from 7 cm to 8 mm, and the slope rose to 2.17, inside D1's range. The integration behaves as the table predicts. The starting velocity from the reference is good to only a few centimetres per second.

D1 stays failed as written. The lesson is that a reference trajectory accurate to a centimetre in position is not, for the same reason, accurate to a centimetre per second in velocity. Methods that initialise an inertial filter from it inherit that error.

Visual-inertial systems avoid differentiating positions. They take two known positions a short time apart, integrate the IMU between them, and solve for the velocity (Forster et al., 2017, for the preintegrated increments; Qin et al., 2018, Sec. V, for the alignment that starts VINS-Mono). `labs/ch08/fix_velocity.py` does this over the second before each start, so the window D1 scores is not touched. A unit test on a synthetic track with constant acceleration recovers the true velocity to $10^{-6}$ m/s. With the same 60 starts, biases and horizons, the error after 1 s is 2.0 cm instead of 7.3 cm, and the slope from 2 to 10 s is 1.78. D1, unchanged, passes with this starting velocity. The new velocity differs from the differentiated one by a median of 7.6 cm/s.

Even the best curve stays far above what white noise alone predicts, 0.87 m against 16 cm at 10 s. The difference is bias that the sequence mean does not capture, residual tilt, and the reference's own errors.

## 8.4 Gravity, Earth rotation, and what can be ignored

**Earth rotation** is $7.29\times10^{-5}$ rad/s, 15° per hour. At Oxford's latitude, 51.75°, its vertical component is $5.7\times10^{-5}$ rad/s. The gyroscope's bias here is 60 times larger, so Earth rate is lost in it.

**Coriolis acceleration** at walking speed is $2\Omega v = 2 \times 7.29\times10^{-5} \times 1.5 = 2.2\times10^{-4}$ m/s², 1 cm after 10 s. It can be ignored over the seconds an IMU is trusted alone.

**The value of $g$** matters more than either. The lab uses 9.81 m/s². A local value 0.002 m/s² different is 10 cm of vertical error after 10 s, though in the corrected curves it is absorbed into the vertical bias. Gravity models give $g$ for a site to better than $10^{-4}$ m/s².

**The lever arm** of 4 cm between IMU and body adds $\boldsymbol\alpha\times\mathbf r + \boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r)$ to the IMU's acceleration. For a hand turning at 2 rad/s that is 0.16 m/s², as large as the biases above. The lab differentiates the IMU's own position, so the term is included.

## Run it yourself

The lab reads `raw/imu.csv` (37 MB) and the reference trajectory, and took 16 s on the course's compute server.

```bash
SPIRES_ROOT=<dataset root> python -W error -m labs.ch08.imu runs/ch08/imu --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch08.imu runs/ch08/imu
SPIRES_ROOT=<dataset root> python -W error -m labs.ch08.fix_velocity runs/ch08/imu runs/ch08/fix_velocity --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch08.fix_velocity runs/ch08/imu runs/ch08/fix_velocity
python labs/ch08/chart.py runs/ch08
```

It ends with `"PASS": false`, the D1 failure. The records of the published run are in `results/ch08/`. Values to compare:

| File and key | Value |
|---|---|
| `imu/full/imu.json`, `X1.angle_deg` | 0.90741 |
| `imu/full/imu.json`, `D1.slope_2_10s` | 1.2756 |
| `imu/full/imu.json`, `D1.slope_2_10s_velocity_fitted` | 2.1685 |
| `fix_velocity/full/fix_velocity.json`, `slope_2_10s` | 1.7811 |

## Exercises

1. **Per sample.** What standard deviation does a gyroscope sample at 400 Hz have, with the density in `imu.yaml`?
   *Answer: $2.26\times10^{-4}\times\sqrt{400} = 4.5\times10^{-3}$ rad/s, 0.26°/s*
2. **A tilt of one degree.** After how long does a 1° tilt produce 1 m of horizontal error?
   *Answer: $t = \sqrt{2/(9.81\sin1°)} = 3.4$ s*
3. **From bias to metres.** A gyroscope bias of 4.4 mrad/s acts for 5 s. What is the tilt at the end, and the position error from the gravity it leaks?
   *Answer: 22 mrad, 1.26°; $\tfrac16 \times 9.81 \times 0.0044 \times 125 = 0.9$ m*
4. **Velocity from positions.** Positions at 20 Hz each have 3 mm of independent noise. What is the noise of a central-difference velocity?
   *Answer: $3\sqrt2/(2 \times 0.05) = 4.2$ cm/s, the size of the disagreement the lab found*
5. **Second differences.** Show that for white noise of standard deviation $\sigma$, $x_{k+1} - 2x_k + x_{k-1}$ has standard deviation $\sqrt6\,\sigma$, and that a quadratic signal cancels.
   *Answer: the variance is $(1 + 4 + 1)\sigma^2$; for $x = at^2 + bt + c$ the second difference is the constant $2a\,\Delta t^2$, which the median removes*
6. **Earth or bias.** Could the gyroscope of this rig detect Earth's rotation by averaging for a minute? Use the Allan deviation at 50 s.
   *Answer: the deviation at 50 s is $1.0\times10^{-4}$ rad/s against Earth's $7.3\times10^{-5}$, so not reliably, and the bias of $4.4\times10^{-3}$ would have to be known far better than that first*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- IEEE (1998). *IEEE Standard Specification Format Guide and Test Procedure for Single-Axis Interferometric Fiber Optic Gyros*, Std 952-1997, Annex C. Allan variance. [I]
- El-Sheimy, N., Hou, H. and Niu, X. (2008). Analysis and modeling of inertial sensors using Allan variance. *IEEE Transactions on Instrumentation and Measurement* 57(1), 140–149. [P]
- Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems*, 2nd ed. Artech House. Error growth of inertial navigation. [P]
- Furgale, P., Rehder, J. and Siegwart, R. (2013). Unified temporal and spatial calibration for multi-sensor systems. *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 1280–1286. Kalibr and its IMU noise parameters. [P]
- Forster, C., Carlone, L., Dellaert, F. and Scaramuzza, D. (2017). On-manifold preintegration for real-time visual–inertial odometry. *IEEE Transactions on Robotics* 33(1), 1–21. The integration used in Part G. [P]
- Qin, T., Li, P. and Shen, S. (2018). VINS-Mono: a robust and versatile monocular visual-inertial state estimator. *IEEE Transactions on Robotics* 34(4), 1004–1020. [doi:10.1109/TRO.2018.2853729](https://doi.org/10.1109/TRO.2018.2853729). The initial alignment of Section V, used by `fix_velocity.py`. [P]

## State of this chapter

| Item | Status |
|---|---|
| 8.1 what the sensors measure | written; IMU frame from the dataset's calibration chain |
| 8.2 error models | N1 and X1 pass; biases measured against the reference, no stationary segment exists; Allan deviation of the residual only |
| 8.3 integration and drift | **D1 fails** (slope 1.28), cause tested (initial velocity from the reference; slope 2.17 once removed). With the velocity from the inertial data before each start (`fix_velocity.py`), D1 passes unchanged (slope 1.78) |
| 8.4 what can be ignored | written, with numbers for this rig |
| Exercises | answers checked by hand or read from the run |
| Re-run from a clean clone of commit `68f9226` | both result files byte-identical; 48 tests pass |
| `fix_velocity.py` re-run from a clean clone of commit `1afab55` | smoke and full outputs match the numbers above; 66 tests pass |
