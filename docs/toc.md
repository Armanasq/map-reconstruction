# Course outline

The table of contents and plan of work for a hands-on course built on the Oxford Spires dataset.
{ .standfirst }

This course starts from the question of what a 3D map is and ends with a full, coloured, evaluated map of an Oxford college. That final map is built from raw LiDAR, camera and inertial data, with trajectories the reader estimates without help. Every method in between is implemented, run on real data and scored against a terrestrial laser survey that is accurate to a few millimetres.

It is written for researchers at PhD level and beyond who are new to 3D reconstruction. It assumes undergraduate linear algebra, probability, and working Python. C++ is introduced where it is needed. The mathematics is developed in full where a later chapter depends on it, and cited where it does not.

This document is the plan. Chapters are released when their experiments have been run and their acceptance tests have passed.

### Three kinds of method in this course

Not every method in this outline is built from scratch. Each one carries a mark saying how the course treats it, and every reported number says which kind of result it is:

| Mark | Meaning | What the reader can rely on |
|---|---|---|
| **[I]** | implemented here and run on the course data | our code, our measurement, with its acceptance test |
| **[R]** | published code, re-run here under the course protocol | the authors' method, our measurement |
| **[P]** | discussed from the paper only; numbers quoted as the authors report them | the authors' claim, not independently checked |

A method moves from [P] to [R] only when its code is available and has been run on the course data. A number is never presented as ours if we did not measure it.

---

## Three levels

The ten parts form one long route, but they are not one mandatory course. They fall into three levels:

| Level | Parts | Chapters | Deliverable |
|---|---|---|---|
| **1. Core reconstruction** | A–F (LiDAR sections of B first) | 1–26 | A complete, evaluated reconstruction of one sequence under the reference trajectory. It includes the forward-model method of Part F and its baselines. |
| **2. Independent state estimation** | G | 27–31 | A trajectory estimated without the reference, and a reconstruction from it. Trajectory error and geometric error are scored separately. |
| **3. Research extensions** | H–J | 32–42 | Image-based reconstruction, neural fields, multi-sensor and site-scale mapping, and research practice |

Chapters 7 (cameras), 8 (inertial sensing) and 9 (rig calibration) are not prerequisites for the LiDAR-only work in Level 1. The one exception is the LiDAR-to-body extrinsic in Section 9.1, which Level 1 uses from the dataset's calibration file.

**The first milestone is much narrower than the course.** It runs on one sequence:

1. data audit
2. de-skewing under the reference trajectory
3. the VDBFusion baseline
4. the batch forward-model reconstruction
5. quantitative comparison
6. the C++ streaming implementation

The rest of the course grows out of that experiment and is written as its chapters become verified.

---

## How the course is organised

The chapters fall into ten parts. Most readers should follow them in order. The diagram shows which parts can be read independently.

```mermaid
flowchart TD
  A[A. Foundations] --> B[B. Sensors and the dataset]
  B --> C[C. Measuring a reconstruction]
  C --> D[D. A first map from reference poses]
  D --> E[E. Surface reconstruction and volumetric fusion]
  E --> F[F. Forward-model LiDAR fusion]
  D --> G[G. Estimating the trajectory]
  A --> H[H. Reconstruction from images]
  B --> H
  G --> I[I. Multi-sensor, site-scale mapping]
  E --> I
  H --> I
  F --> I
  I --> J[J. Research practice]
```

Parts D to F deliberately use the dataset's reference trajectory. Errors in the map can then be blamed on the reconstruction method, not on pose estimation. Part G removes that support, and Part I combines everything.

Each implementation chapter follows the same discipline, though the chapters are not written to one template:

- the acceptance criterion is written down before the first scored run
- the code is first run on a small slice of real data, from start to final output
- at least one result is checked against an answer that does not come from our own code, such as a published value, a second tool, a hand calculation or a byte count
- failures are kept in the text with their measured cause

**The outline is allowed to change, and must.** When an experiment contradicts a chapter's assumption, the chapter is revised and so is every later chapter that depends on the assumption. The change log records each such revision and the measurement behind it. Chapters may be added, merged, split or reordered. The route from foundations to a full site map, and the requirement that every result come from a run, stay fixed.

### How the repository is laid out

| Directory | Contents |
|---|---|
| `docs/` | the chapters |
| `modules/` | first-principles implementations of the mathematics and algorithms, each with `validate.py`, its acceptance tests, a generated `results.json`, figures and videos |
| `tasks/` | practical exercises that run independently |
| `projects/` | integrated reconstruction systems and research experiments |
| `datasets/` | manifests, schemas and download instructions; no data |
| `configs/` | versioned experiment configurations |
| `tests/` | unit, integration and regression tests |
| `results/` | metrics, figures and run records |
| `media/` | renders and videos produced from real runs |
| `site/` | the website and the progress tracker |

Every module and task is in one of four states:

- **verified:** its acceptance test ran and passed
- **failed:** it ran and did not pass, and the number and the cause are kept
- **partial:** some of its acceptance tests pass
- **spec:** it has not been built yet

### What you need

| Resource | Parts A–F | Parts G–I |
|---|---|---|
| Computer | 8 or more CPU cores, 32 GB RAM | the same; a GPU with 12 GB or more for Chapters 35–36 only |
| Disk | about 15 GB: one sequence's raw LiDAR (4.6 GB), the site's laser survey (1.6 GB), derived files | 100 GB or more for several sequences with images |
| Software | Linux, conda-forge, Python 3.11, C++17, OpenVDB, Open3D | adds COLMAP, GTSAM, a PyTorch stack for neural methods |
| Data | one sequence: Keble College 04 | the other Keble sequences, then other sites |

Everything except the neural-rendering chapters runs on a CPU.

---

## Part A. Foundations

### 1. What 3D map reconstruction is

1.1 From measurements to geometry: the problem stated precisely

1.2 Neighbouring problems and how they differ:
- mapping for robot navigation
- SLAM
- photogrammetry
- surveying
- novel-view synthesis

1.3 What a map is for, and why that decides how it should be represented and judged

1.4 Representations at a glance:
- points
- surfels
- meshes
- occupancy
- signed distance fields
- radiance fields and Gaussians

1.5 A short history in five systems:
- volumetric range fusion (Curless and Levoy, 1996)
- KinectFusion (2011)
- LOAM (2014)
- COLMAP (2016)
- NeRF (2020) and 3D Gaussian splatting (2023)

1.6 Sources of error:
- the sensor
- the timing
- the trajectory
- the scene changing
- the method

1.7 The map you will have built by the end, and the route to it

### 2. Tools and the working environment

2.1 A reproducible environment from conda-forge and its lockfile

2.2 Building OpenVDB-based code from source, and why the course links against C++ rather than wrapping it

2.3 Viewing 3D data:
- Open3D
- CloudCompare
- rendering figures and fly-through videos from scripts

2.4 Working with data you cannot copy to your laptop: remote compute and small returned outputs

2.5 Run records. Each run records:
- the code version
- a configuration hash
- input checksums
- the machine
- the time
- peak memory

2.6 Smoke tests, acceptance files and known-answer tests: the conventions used in every later chapter

**Lab.** Rebuild the environment. Integrate a synthetic sphere with VDBFusion and recover its radius to within half a voxel.

### 3. Mathematical toolkit

Only the tools later chapters use, each with the chapter that needs it.

3.1 Linear algebra for geometry:
- the eigendecomposition and the singular value decomposition
- the pseudo-inverse
- conditioning

3.2 Least squares:
- normal equations and QR
- weighted and total least squares
- what the residuals tell you

3.3 Probability for measurement:
- Gaussian models and their products
- maximum likelihood and maximum a posteriori estimation
- the Fisher information and the Cramér–Rao bound

3.4 Nonlinear optimisation:
- Gauss–Newton and Levenberg–Marquardt
- line search and trust regions
- sparsity

3.5 Robust estimation:
- M-estimators
- iteratively reweighted least squares
- RANSAC

3.6 Floating-point arithmetic at map scale. Single precision at coordinates of hundreds of metres resolves millimetres badly, and that matters for this course.

**Exercises.**
- Fit a plane to noisy points by total least squares and check the result against the Cramér–Rao bound
- Show that a Huber loss solved by reweighting converges to the same fit as direct minimisation

### 4. Rotations, rigid motion and coordinate frames

4.1 Rotation matrices, the axis–angle form and unit quaternions

4.2 Quaternion conventions:
- Hamilton and JPL
- scalar-first and scalar-last ordering

Mixing conventions is the most common silent error in this field.

4.3 Rigid transforms in SE(3): composition, inversion, and transforming points and directions

4.4 Lie groups for practitioners:
- the exponential and logarithm maps
- perturbations on the manifold
- Jacobians of rotated points

4.5 Interpolating poses:
- spherical linear interpolation
- continuous-time trajectories
- interpolation error

4.6 Frame graphs: world, body, sensor, and the transforms between them

4.7 Uncertainty on poses: covariance in the tangent space, and its propagation to points

**Lab.** A small transform library with property-based tests. A deliberately wrong extrinsic shows how large a 180° error looks in a real map.

### 5. Geometry of 3D data

5.1 Point clouds:
- attributes
- density
- sampling bias with range

5.2 Spatial data structures:
- k-d trees
- octrees
- hashed voxel grids
- the VDB tree

5.3 Nearest neighbours at scale, and the cost of an exact query

5.4 Local geometry:
- normals by principal component analysis
- curvature
- planarity and linearity measures

5.5 Downsampling and outlier removal, and what each removes besides noise

5.6 Surfaces:
- triangle meshes and their topology
- point-to-triangle distance
- mesh quality measures

**Lab.** Classify a laser survey into planar, edge, thin and vegetated structure. The labels are reused in every later evaluation.

---

## Part B. Sensors and the dataset

### 6. LiDAR as a measuring instrument

6.1 Time-of-flight ranging: pulsed and continuous-wave principles

6.2 Scanning architectures: spinning multi-beam, solid-state, and the beam patterns they produce

6.3 Beam divergence and the footprint. A return describes an area, not a point.

6.4 Multiple returns:
- what a dual-return sensor reports
- the minimum separation at which two surfaces are resolved

6.5 Intensity and reflectivity

6.6 Systematic effects:
- mixed pixels at depth edges
- incidence angle
- range bias
- wet and dark surfaces

6.7 Beams that return nothing:
- sky
- absorbing and specular surfaces
- range limits

6.8 Noise models for range, from the datasheet and from data

6.9 What a recorded point cloud keeps of the sensor's firing, and what it loses:
- the firing schedule
- the return mode
- which echo is first
- whether a firing produced no echo

The return mode is the main open question. The two manual editions in the source register differ on it, so the mode is settled from the recording's own metadata, not by choosing the manual that suits the model.

**Lab.** From the raw points:
- recover each ring's elevation and the column spacing, and compare them with the manual
- test whether echo pairs are consistent with the return mode the manual describes
- measure range noise on planar surveyed patches as a function of range and incidence

### 7. Cameras

7.1 Image formation and the pinhole model

7.2 Lens distortion, and wide-angle and fisheye models, including the one used by this dataset's cameras

7.3 Global and rolling shutters, exposure, and motion blur

7.4 Intrinsic calibration and how to judge its quality

7.5 Photometric effects:
- vignetting
- white balance
- lighting changes between sessions

**Lab.** Undistort fisheye images from the dataset. Check the calibration against straight edges of buildings.

### 8. Inertial sensing

8.1 Accelerometers and gyroscopes: what each measures, and in which frame

8.2 Error models: bias, random walk, scale, and Allan variance

8.3 Integrating inertial measurements, and why pure integration drifts within seconds

8.4 Gravity, Earth rotation, and what can be neglected at walking speed

**Lab.** Estimate bias and noise from a stationary segment of the data. Predict the drift of pure integration, then measure it against the reference trajectory.

### 9. Calibration and time synchronisation of a sensor rig

9.1 Extrinsic calibration between LiDAR, cameras and IMU: what is estimated, and from what

9.2 Time offsets between sensors, and their effect on a moving platform

9.3 Checking a calibration with the data itself:
- projecting LiDAR into images
- comparing edges
- checking map sharpness

9.4 When to trust a published calibration, and how to tell it is wrong

**Lab.** Project de-skewed LiDAR returns into all three cameras and measure the residual edge misalignment.

### 10. The Oxford Spires dataset

10.1 Purpose, sites and scale. The dataset covers six Oxford sites:
- Keble College
- Christ Church
- the Bodleian Library
- Blenheim Palace
- the Observatory Quarter
- the HB Allen Centre

10.2 The handheld rig:
- a 64-beam spinning LiDAR
- three global-shutter fisheye cameras
- an IMU

10.3 The reference survey:
- terrestrial laser scans (Leica RTC360)
- registration
- the accuracy stated in its reports

10.4 Trajectories: the survey-registered reference, LiDAR–inertial SLAM, hierarchical bundle adjustment, and COLMAP

10.5 The official benchmarks:
- localisation
- reconstruction
- novel-view synthesis

10.6 Download plan: which files each part of the course needs, and their sizes

10.7 What the dataset does not contain:
- the survey date relative to each sequence
- the raw sensor packets
- an explicit record of firings that produced no echo

A firing grid can be rebuilt from ring and angle. A slot missing from that grid can then mean two things:
- the firing returned nothing
- the driver filtered the point

Chapter 11 tests whether the two can be told apart.

10.8 How the course splits the data: development sequences, and held-out sequences opened once

### 11. Reading the data correctly

11.1 Binary point-cloud files: fields, sizes, counts and padding. A reader that ignores the COUNT field silently reads the wrong bytes.

11.2 Byte accounting as a test: file size equals header plus points times record size

11.3 Timestamps: per-point times, sweep times, and clock domains

11.4 ROS 1 and ROS 2 bags, and extracting images and inertial data from them

11.5 Rebuilding firings from a point cloud, and the five states a firing slot can be in:

| State | Meaning |
|---|---|
| recorded | the firing is recorded with its echoes |
| recorded, no echo | the firing is recorded with zero echoes; this needs the packets or an explicit marker |
| inferred | the firing is inferred from the scan schedule, with nothing recorded |
| missing | the measurement is unavailable: dropped, filtered, or outside the recording |
| invalid | the measurement is recorded but fails a validity check |

Only the first state is observed directly in a point cloud. Part F's likelihood treats each state differently, so the chapter states which of them the course data can support.

11.6 Provenance of every quantity the later chapters use:

| Quantity | Original source | Recovery method | Verification |
|---|---|---|---|
| XYZ | point-cloud file | binary parser | byte accounting |
| Ring | point-cloud file | direct field | range and count checks |
| Timestamp | point-cloud file, bag | time conversion | independent clock checks |
| Echo identity and order | raw records | schema inspection | return-mode verification |
| Beam column | raw records, azimuth | firing reconstruction | angular consistency |
| Empty firing | packets or the firing grid | only if recoverable | completeness checks |
| Pose | reference trajectory | SE(3) interpolation | independent trajectory checks |

11.7 A data survey of the Keble College 04 sequence: counts, timing, echo pairs, firing-grid occupancy. Each figure is published only after the chapter's tests reproduce it on every sweep, not on a sample.

11.8 Habits that catch bad data before it costs days of computation

**Lab.** Write the survey script. Run it end to end on a small sample with pass criteria stated in advance, then on the whole sequence. Keep it as a regression test.

---

## Part C. Measuring a reconstruction

This part comes before any reconstruction method on purpose. A method cannot be improved by a measurement that cannot detect the improvement.

### 12. Evaluating a 3D reconstruction

12.1 Distances between point sets and surfaces

12.2 Accuracy and completeness. Precision, recall and F-score at a threshold. Chamfer and Hausdorff distances.

12.3 Preparing the reference: cropping, downsampling, and the scanned region

12.4 Recall on observed geometry only, which separates fidelity to the measurements from completion of unseen surfaces

12.5 Sampling a mesh for scoring, and how sampling density changes precision

12.6 Results by structure class

12.7 Trajectory metrics:
- absolute trajectory error
- relative pose error
- alignment in SE(3) and Sim(3)

12.8 Why trajectory error and reconstruction error must be measured separately

**Lab.**
- Reproduce the dataset's official reconstruction evaluation exactly
- Shift the reference by known amounts and confirm the metrics respond as geometry predicts

### 13. Experiments, statistics and reproducibility

13.1 Why neighbouring points are not independent samples

13.2 Spatial blocks and the block bootstrap

13.3 The minimum detectable effect, and computing it before building anything

13.4 Paired comparisons of two maps

13.5 Tuning budgets, held-out data and multiple comparisons

13.6 Acceptance criteria written before the run, and what to do when a run fails

13.7 Provenance: making every figure traceable to its code, configuration and data

**Lab.**
- Compute the noise floor of the evaluation on Keble College 04 from two maps of the same data
- From that floor, compute the smallest difference between methods the sequence can show

---

## Part D. A first map from reference poses

### 14. Motion distortion and de-skewing

14.1 Why a sweep taken while walking is not a snapshot

14.2 Per-point de-skewing:
- the pose at each point's time
- each return's own origin

14.3 Approximations, such as binning in time or assuming constant velocity, and the error each one introduces

14.4 Choosing the de-skewing settings without the survey. The choice uses only the sensor data and the trajectory:
- consistency between consecutive sweeps
- agreement with an independent de-skewing pipeline on the same sweeps

14.5 Validation against the survey, run once after the settings are frozen, by range, with controls that must fail. The survey is never used to tune or correct the input. Otherwise every later comparison would be scored against the reference it was fitted to.

14.6 A common input format for every later method: one de-skewed sweep as a grid of beam slots, with empty slots kept

**Lab.** De-skew the whole sequence. Produce a before-and-after video against the survey.

### 15. Accumulating a point-cloud map

15.1 Transforming sweeps into the world frame

15.2 Duplicate returns, and why counting a beam twice biases density-based methods

15.3 Voxel downsampling and statistical outlier removal

15.4 Ghosts: people and vehicles accumulated into the map

15.5 The first full map of Keble College, scored against the survey

**Lab.** Build the accumulated map. Render a fly-through. Record where it disagrees with the survey and why.

---

## Part E. Surface reconstruction and volumetric fusion

### 16. Surfaces from points

16.1 Poisson surface reconstruction

16.2 Ball pivoting and moving least squares

16.3 Visibility-based meshing from Delaunay tetrahedra

16.4 What each method assumes about noise, density and closed surfaces

**Lab.** Mesh the accumulated map three ways. Score each against the survey.

### 17. Occupancy and free space

17.1 Occupancy grids and the log-odds update

17.2 Inverse and forward sensor models, the distinction the forward-model method in Part F builds on

17.3 Octree occupancy maps

17.4 Free space as evidence:
- ray casting
- carving out transient objects
- the cost of carving thin structure

17.5 Dedicated dynamic-object removal methods, and their assumptions

### 18. Truncated signed distance fusion

18.1 Signed distance functions and their zero level set

18.2 Projective and non-projective distance along a ray

18.3 Truncation and weighting

18.4 The weighted running average as a least-squares estimate under Gaussian noise

18.5 Space carving inside the fusion

18.6 Extracting a mesh: marching cubes, its ambiguities, and its resolution limits

18.7 Sparse volumes with OpenVDB

**Lab.** Implement a minimal fusion in a few hundred lines. Check it against an analytic surface before using the library version.

### 19. VDBFusion on Spires

19.1 Configuration by stated rule, with default and tuned settings both reported

19.2 Input variants:
- every return
- duplicates removed
- first return only

19.3 Results at 5 and 10 cm voxels, by structure class

19.4 Runtime and memory per sweep

19.5 A catalogue of failures, each with location and image

**Lab.** Run the full baseline. Produce the error-coloured mesh and a video of the map growing over the sequence.

### 20. Error against the number of observations

More observations do not always help. With systematic range bias, wrong poses, moving objects or a mismatched model, adding data can make a reconstruction worse. Two hypotheses are therefore stated separately:

- under static geometry and a calibrated observation model, more observations should reduce the expected geometric error
- under contamination and systematic error, a method can only be expected to degrade more slowly than its competitors, not to improve

20.1 Error against observation count under five controlled conditions, each tested on its own:

1. static geometry
2. moving-object contamination
3. systematic range bias
4. pose perturbations
5. the mixed conditions of real data

20.2 Three measures of an error curve:
- its slope
- the area under it
- its sensitivity to the order in which observations arrive

20.3 Simple explanations, each run as a method:
- keyframes only
- duplicates removed
- a Huber-robust signed distance
- free-space carving
- dynamic-object removal before fusion

20.4 Attributing off-survey geometry to causes:
- foreground and outlier returns
- mixed pixels at edges
- second surfaces
- range bias

20.5 The decision this chapter makes. If a simple explanation removes the failure, Part F is held to beating it, and the text says so.

---

## Part F. Forward-model LiDAR fusion

This part develops a method that is research in progress, not an established technique.

The unit of observation is one firing of the sensor. What is modelled is the event the sensor reports for that firing: no echo, one echo, or a first and a last echo. The map is a sparse signed distance field whose surface elements carry three properties:

- a latent existence
- an effective backscatter
- a transmittance

Every reported event is explained by a normalised probability over the map's surfaces, an unmapped foreground object, and clutter. The parameters are estimated by generalised EM. It is built first as a batch reference in Python on small regions, and only then as a streaming C++ implementation measured against that reference.

VDBFusion stays an unchanged, pinned baseline. The new method may share OpenVDB's data structures, but it optimises a different objective, so it is a separate algorithm, not a modification of VDBFusion. Whether it improves on the baselines is the experiment, and a negative result is reported as one.

### 21. Mathematical foundations: from EM to variational EM

21.1 Latent-variable models, and the complete-data and observed-data likelihoods

21.2 EM derived from the decomposition of the log-likelihood into a lower bound and a Kullback–Leibler term

21.3 What monotone ascent guarantees, and what it does not:
- local optima
- saddle points
- the rate of convergence

21.4 Generalised EM:
- conditional maximisation steps (ECM), where each block of parameters is improved in turn
- why each step must be checked to increase the bound

21.5 Mean-field variational EM, the evidence lower bound, and why mean-field posteriors tend to be overconfident

21.6 Online and incremental EM, and the conditions under which a streaming approximation tracks the batch solution

21.7 Weighted least squares and the signed distance average, derived as maximum-likelihood estimation under Gaussian range noise. This relation is derived in full. Any wider correspondence between robust losses and EM is stated only where it is derived.

**Exercises.** Recover a one-dimensional range mixture by batch EM, ECM and variational EM. Plot each step's bound to show where monotonicity holds and where it would fail without the step check.

### 22. The physical firing model

22.1 The observation: one firing as an ordered set of zero, one or two echoes, with origin, direction and footprint. This assumes the return mode settled in Chapter 6.

22.2 The map θ = (d, e, β, t), defined as:
- d: the signed distance
- e: latent existence
- β: effective backscatter
- t: transmittance

An opaque dark surface, a glass pane and a hedge each have a representation in it.

22.3 Along each sub-ray of the footprint, the map gives the ordered surface crossings:
- two-way transmittance up to each crossing
- the returned signal, with range and incidence

22.4 Echo formation in the receiver:
- returns closer than the separation distance merge
- a pulse-overlap model gives the reported range of a merged echo

Merging inside the receiver is distinct from mixing across the footprint.

22.5 Detection probability as a function of signal, and range noise as a function of range and incidence

22.6 Extra sources:
- a foreground component for unmapped objects on the beam, which attenuates what lies behind it and claims no identity over time
- a clutter component

22.7 The probability of each reported event, with intermediate detections summed out. The proof that the event probabilities sum to one.

22.8 Conditional systematic range error: scale, offset and incidence term

22.9 Assumptions stated as tests:
- echo order is preserved
- a coinciding pair is one echo
- detections are independent given their signals

22.10 What the model needs from the data, and what follows if Chapter 11 cannot supply it. For example, the no-echo term is used only if empty firings can be separated from filtered points.

### 23. A batch reference implementation and synthetic validation

23.1 A direct Python implementation on regions of about 20 m, written for clarity, not speed

23.2 The E-step: responsibilities over the sources of each event, and coordinate ascent on existence

23.3 The M-steps:
- Newton steps for backscatter and transmittance
- Gauss–Newton for the distance field over the full bound
- weighted regression for the range error
- closed forms for the source priors

23.4 Step acceptance. The bound is recomputed with the crossing topology re-derived after each step, and the step is halved if the bound falls.

23.5 Two synthetic generators:
- one draws from the model's own likelihood
- one is an independent full-waveform laser-scanning simulator configured to the sensor's geometry

Recovery on the first checks the inference. Recovery on the second checks the model.

23.6 Tests with known answers:
- the bound never decreases
- parameters and latent causes are recovered on both generators
- gradients agree with finite differences

### 24. Range error and identifiability

24.1 Which parameters the data can separate:
- scale and offset need a spread of ranges per surface
- the incidence term needs a spread of incidence angles
- backscatter and transmittance trade off for weak echoes

24.2 Fisher information and condition numbers, reported with every estimate

24.3 Estimating the range error under fixed poses, and why it cannot be estimated when poses are free

24.4 Calibrating the receiver's separation distance and the footprint from depth edges whose true gap the survey gives, with the confounds that remain

24.5 The estimate on real data, compared with a direct measurement against the survey. This is a consistency check, not independent confirmation, because the reference poses were themselves registered to the survey.

### 25. Batch reconstruction of the Keble College 04 sequence

25.1 Smoke run on one region, then every region of the sequence under the reference trajectory

25.2 Outputs:
- meshes
- existence probabilities, with a calibration check
- backscatter and transmittance maps
- geometric uncertainty

25.3 Per-source maps: where the model places foreground returns, mixed echoes, second surfaces and clutter

25.4 Comparison under one protocol, with each result marked [I], [R] or [P]. The baselines are:
- VDBFusion [R]
- a Huber-robust TSDF [I]
- dynamic-object removal followed by VDBFusion [R]
- the occupancy planar patch method, whose code is not released at the time of writing [P]

25.5 Quality at 1, 5, 10 and 20 cm, with recall on observed geometry. Error against observation count under the five conditions of Chapter 20.

25.6 Predictive log-likelihood on held-out time blocks against independent-return and single-return models, separately for zero, one and two echoes

25.7 Ablations. Each of the following is removed in turn:
- each source
- the footprint
- echo merging
- the range model
- the no-echo term
- the second echo

25.8 What one sequence can and cannot show

### 26. A streaming C++ implementation

26.1 Sufficient statistics, and what has to stay in memory per element

26.2 Sparse-volume operations and hierarchical ray traversal in OpenVDB, skipping empty space by block

26.3 Parallel inference with race-free element updates

26.4 Mesh extraction from the zero level set with an existence threshold

26.5 Equivalence with the batch reference:
- on synthetic data, per element, to stated tolerances
- on real data, as differences in the map and in every metric of Chapter 25

26.6 Cost: time per sweep, memory, and crossings per firing by surface class, reported as an accuracy, latency and memory frontier on identical hardware

26.7 Python bindings and the release of the implementation

---

## Part G. Estimating the trajectory

The reference trajectory is removed from here on. Every map from this part is scored twice:

- once for the trajectory, against the reference
- once for the geometry, against the survey

### 27. Point-cloud registration

27.1 The registration problem and its cost functions

27.2 ICP variants:
- point-to-point
- point-to-plane
- generalised ICP

27.3 Correspondence, convergence basins and degeneracy in corridors and open spaces

27.4 Normal distributions transform

27.5 Global registration:
- local features
- RANSAC
- certifiable robust estimators

**Lab.** Register pairs of sweeps at increasing separation. Measure the basin of convergence.

### 28. LiDAR odometry

28.1 Scan-to-scan and scan-to-map odometry

28.2 Feature-based (edges and planes) and dense approaches

28.3 De-skewing without a reference trajectory: constant velocity, then iterative refinement

28.4 Drift, measured on Spires against the reference

**Lab.** A complete LiDAR odometry on Keble College 04. Compare it with a published open-source system run on the same data.

### 29. LiDAR–inertial odometry

29.1 IMU preintegration

29.2 Error-state Kalman filtering for LiDAR–inertial fusion

29.3 Factor-graph formulations

29.4 Inertial de-skewing

29.5 Observability, and the failure modes where the inertial sensor matters most

**Lab.** Add the IMU to Chapter 28's odometry. Measure the change in drift and in map sharpness.

### 30. Loop closure and pose-graph optimisation

30.1 Place recognition for LiDAR

30.2 Pose graphs and factor graphs

30.3 Robust optimisation against false loop closures

30.4 Aligning several sessions of the same site

**Lab.** Close the loops of a sequence. Show the map before and after.

### 31. Refining the trajectory against the map

31.1 Bundle adjustment for LiDAR using planes and edges

31.2 Refining poses against a signed distance field

31.3 How trajectory error appears in a reconstructed map

31.4 A controlled study: reconstruction error against injected pose error, for each fusion method

---

## Part H. Reconstruction from images

### 32. Multi-view geometry

32.1 Projective geometry and homogeneous coordinates

32.2 Epipolar geometry, and the essential and fundamental matrices

32.3 Triangulation and its uncertainty

32.4 Camera pose from known points

32.5 RANSAC in practice

### 33. Structure from motion

33.1 Features and matching, classical and learned

33.2 Incremental reconstruction and bundle adjustment

33.3 Fisheye cameras in structure from motion

33.4 Scale and gauge freedom. Aligning a reconstruction to metric reference data.

**Lab.** Run COLMAP on images from the dataset. Evaluate its trajectory against the reference and its sparse points against the survey.

### 34. Multi-view stereo

34.1 Plane sweeping and PatchMatch stereo

34.2 Fusing depth maps into a surface

34.3 Learned multi-view stereo

34.4 Where images beat LiDAR, and where they fail:
- fine texture
- texture-less walls
- glass
- distant towers

**Lab.** Produce a dense image-based reconstruction of the site. Compare it with the LiDAR maps of Part E under the same protocol.

### 35. Neural radiance fields

35.1 The volume rendering equation

35.2 Positional encodings and hash grids

35.3 Signed-distance-based neural surfaces, and extracting geometry from a radiance field

35.4 LiDAR depth as supervision

35.5 Evaluating geometry and appearance separately

### 36. Gaussian splatting

36.1 Gaussians as a scene representation, and differentiable rasterisation

36.2 Surface-aligned variants, and extracting meshes from splats

36.3 Combining LiDAR and images in one splatting model

36.4 Cost: GPU time and memory against the CPU methods of Parts E and F

**Lab.** Train both representations on the dataset's novel-view benchmark sequence. Report view quality and geometric accuracy against the survey.

---

## Part I. Multi-sensor, site-scale mapping

### 37. Fusing LiDAR and cameras

37.1 Colouring a LiDAR map, with occlusion handling and fisheye projection

37.2 Depth completion from sparse LiDAR

37.3 LiDAR as a geometric prior for image-based reconstruction

37.4 Verifying the fused result where the two sensors disagree

### 38. Dynamic scenes and change

38.1 Transient objects within a session

38.2 Comparing sessions of the same site

38.3 Real change against recurring sensor artefacts, and why they cannot be separated without a dated reference

### 39. Mapping a whole site

39.1 Merging sequences: registering sessions to each other

39.2 Submaps, out-of-core volumes and memory budgets

39.3 Global consistency checks

39.4 Coverage, and planning what is missing

### 40. Capstone: a full map from raw data

This is a later research capstone, not an acceptance criterion for the earlier levels. It is specified here so that the earlier chapters build towards it.

The goal is one site-scale, coloured mesh of Keble College. It is built from the raw recordings of several sequences:

- LiDAR
- all three cameras
- the IMU

Estimated trajectories are used throughout. The result is evaluated against the survey stage by stage, so that each loss of accuracy is traced to the stage that caused it.

The same pipeline is then run, unchanged, on a second site. That shows how much of it was tuned to Keble.

What the chapter finally reports depends on what Levels 1 and 2 achieved. If they fall short, the capstone reports how far the pipeline gets and why it stops there.

---

## Part J. Research practice

### 41. Reading, reproducing and comparing published results

41.1 Why numbers from different papers are often not comparable, with a worked example on this dataset

41.2 Re-running baselines under one protocol

41.3 Reporting a negative result

### 42. Open problems and how to extend this work

42.1 What the course's results establish, and what they leave open

42.2 Generalisation across sensors, sites and seasons

42.3 Directions beyond geometry: semantic and object-level maps, and maps for long-term operation

---

## Appendices

- **A.** Environment, build instructions and troubleshooting
- **B.** Data reference: every file used, with its format, size and checksum
- **C.** Reproduction table: one command per chapter, expected runtime, and expected output with its tolerance
- **D.** Notation
- **E.** Glossary
- **F.** Source register: every cited work with a stable id, its reading status (unread, reviewed, read in full, technically reproduced), the chapters it supports, its assumptions and limitations, and whether its results were reproduced here. A paper's reported results are kept apart from our measurements
- **G.** Solutions to exercises

---

## Change log

- **0.3.** Adopted as the master architecture, after review:
  - methods are marked as implemented, re-run or paper-only
  - the course has three levels
  - firing states and data provenance are explicit in Chapter 11, and preliminary measurements are held back until reproduced on every sweep
  - the survey is excluded from tuning in Chapter 14
  - Chapter 20 tests the conditional hypothesis under five controlled conditions
  - Part F follows the current research proposal: a firing-level model with existence, backscatter and transmittance, a batch reference before the streaming C++ version, and no requirement to reproduce VDBFusion
  - the capstone is a later goal, not an acceptance criterion
- **0.2.** First public outline. It extends the plan from LiDAR reconstruction under reference poses to trajectory estimation, image-based reconstruction and multi-sensor, site-scale mapping
