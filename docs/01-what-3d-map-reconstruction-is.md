# 1. What 3D map reconstruction is

A person carries a sensor head through Keble College, Oxford, for a little over eleven minutes. On top of the head a 64-beam LiDAR spins ten times a second. Every rotation produces a *sweep*: tens of thousands of distances, each measured along a known direction at a known instant. The recording holds 6,828 such sweeps.

Months earlier, a surveyor set a tripod-mounted laser scanner at dozens of positions around the same quadrangles. The merged result locates the walls, windows and lawns to within a few millimetres.

The question this course answers is how the first recording can be turned into something that agrees with the second. The answer comes as a set of methods, and each one can be checked.

<figure class="plate">
<img src="../assets/ch01/fig1-1-tls.webp" width="2000" height="1250" loading="lazy" alt="Aerial view of the Keble College survey in true colour, two quadrangles with lawns, with the walked path drawn as a thin pale line around and across them.">
<img src="../assets/ch01/fig1-1-fused.webp" width="2000" height="1250" loading="lazy" alt="The same view of the map fused from the LiDAR sweeps, in one grey: walls, lawns and trees are present, roofs are missing.">
<figcaption><b>Figure 1.1.</b> Keble College under a low sun, cropped to 25 m around the walk. <b>Top:</b> the survey, 15.4 million points after thinning to one per 4 cm cell, in the scanner's own colours. The line is the walked path, 783 m in 681 s. <b>Bottom:</b> the 6,825 sweeps that the reference trajectory covers. Each is de-skewed and stripped of duplicate echoes, and the sweeps are fused into 23.7 million cells of 5 cm. The 23.6 million inside the crop are drawn in one grey. The roofs are missing because the sensor was carried at head height. Of the fused returns, 84 % lie within 5 cm of the survey. Of the cells, only 55 % do: cells hit by one to four returns hold 13 % of the returns but make up 61 % of the cells, and lie a median 5–8 cm from the survey. Code: <code>labs/ch01/build_data.py</code>, <code>diag_accum.py</code>, <code>fig_data.py</code>, <code>render.py</code>.</figcaption>
</figure>

## 1.1 The problem, stated precisely

### The scene

Treat the static part of the world as a set of surfaces $\mathcal S \subset \mathbb R^3$: a two-dimensional manifold, possibly with boundaries (the edge of a roof) and possibly disconnected (a lamp post and the wall behind it). Surfaces also carry properties: how much light they reflect, whether light passes through them, their colour. Most of this course is about geometry. Chapter 22 is where the other properties become part of the model.

### The measurement

One LiDAR return $j$ is a triple: the position of the sensor $\mathbf o_j$ at the moment of firing, a unit direction $\mathbf u_j$, and a range $\rho_j$. The measured point is

$$
\mathbf p_j = \mathbf o_j + \rho_j\,\mathbf u_j .
$$

**The ideal sensor.** It reports the distance to the first surface along the ray:

$$
\rho_j = r_{\mathcal S}(\mathbf o_j, \mathbf u_j), \qquad
r_{\mathcal S}(\mathbf o, \mathbf u) = \min\{\,t > 0 : \mathbf o + t\,\mathbf u \in \mathcal S\,\}.
$$

The function $r_{\mathcal S}$ is the *ray-casting function* of the scene. Given $\mathcal S$, computing it is easy. Graphics hardware does it billions of times a second.

**The real sensor.** It adds noise $\rho_j = r_{\mathcal S}(\mathbf o_j,\mathbf u_j) + \varepsilon_j$, and it departs from the ideal in ways that are not noise:

- a beam has a finite width and can straddle an edge
- it can return two echoes
- it can return nothing

Chapter 6 measures each of these effects.

### The frames

The sensor measures in its own frame $L$. It is carried on a body $B$ whose pose in the world $W$ changes continuously, so a point measured at time $t_j$ reaches the world frame through two transforms:

$$
\mathbf p^{W}_j \;=\; \mathbf T_{WB}(t_j)\;\mathbf T_{BL}\;\mathbf p^{L}_j ,
$$

where $\mathbf T \in SE(3)$ are rigid transforms (Chapter 4).

- $\mathbf T_{BL}$ is fixed by the rig. It comes from calibration, and in this dataset it includes a rotation of 180° about the vertical axis
- $\mathbf T_{WB}(t)$ is the trajectory

Every point carries its own $t_j$, because the sweep takes a tenth of a second and the person keeps walking.

### Reconstruction as estimation

Collect all returns into $\mathcal Z = \{(\rho_j, \mathbf u_j, t_j)\}$ and the trajectory into $\mathcal X$. Reconstruction asks for the scene that best explains the measurements. In probabilistic form it is a maximum a posteriori estimate:

$$
\hat{\mathcal S} \;=\; \arg\max_{\mathcal S}\; p(\mathcal Z \mid \mathcal S, \mathcal X)\, p(\mathcal S).
$$

The two factors play different roles.

- **The likelihood $p(\mathcal Z\mid\mathcal S,\mathcal X)$ is the forward model.** It says how a scene produces measurements: ray casting plus a noise model
- **The prior $p(\mathcal S)$ encodes what we believe about surfaces before measuring.** Typical beliefs are that surfaces are smooth, that walls are planar, or that unobserved space is empty. Every method in this course has a prior, though most do not state it

When $\mathcal X$ is known, as it will be in Parts D to F, this is *reconstruction with known poses*. When $\mathcal X$ is unknown and estimated together with the map, it is *simultaneous localisation and mapping*, Part G.

### Why the inverse problem is hard

Going from $\mathcal S$ to $\mathcal Z$ is a computation. Going back is an inverse problem, and it is ill-posed in Hadamard's sense in all three ways a problem can be.

1. **A solution need not be unique.** Parts of the scene that no beam reached are unconstrained. A wall seen only from the front says nothing about its thickness. Any surface hidden behind it is consistent with the data
2. **A solution need not exist in the model's class.** Real returns include people walking past, leaves that moved, and echoes from glass. No static surface explains all of them at once. A method must decide which measurements to disbelieve
3. **The solution need not depend continuously on the data.** Near grazing incidence, a millimetre of range noise moves the inferred surface by centimetres along the wall. Near a depth edge, a return can jump between foreground and background

Each family of methods in this course handles these three problems differently. A large part of judging a method is asking which of the three it addresses, and how.

## 1.2 Neighbouring problems

The same data can serve problems that look alike and are judged differently. Keeping them apart avoids the most common confusion in reading the literature: a method that excels at one is often cited as if it solved another.

| Problem | What is estimated | Typical output | Judged by |
|---|---|---|---|
| Mapping for navigation | free and occupied space around a robot | occupancy grid, distance field | safe, complete free space; query speed |
| SLAM | the trajectory and a map consistent with it | pose graph plus map | trajectory error; map consistency |
| Photogrammetry | camera poses and dense surfaces from images | points, mesh, texture | reprojection error; accuracy against a survey |
| Surveying | surfaces to stated metric accuracy | registered point cloud | certified accuracy (millimetres) |
| Novel-view synthesis | the appearance of the scene from new viewpoints | radiance field, Gaussians | image similarity on held-out views |
| **3D map reconstruction** (this course) | surfaces, from mobile sensor data | mesh, distance field | accuracy and completeness against a survey |

The last row is closest to surveying, but its input is far worse than a surveyor's. The sensor is mounted on a moving person, it is about ten times noisier, and its pose is never known exactly.

The last two rows are often confused. A radiance field can render photorealistic views of a façade whose geometry is wrong by decimetres. Rendering quality is evidence about appearance, not about where surfaces are. Chapter 35 measures the difference on this dataset.

## 1.3 What a map is for decides how it is built

There is no best map in the abstract. Two examples show how the purpose changes every design decision.

**A robot planning a path** needs to know where it may go. Its critical query is "is this cell free?", together with the distance to the nearest obstacle. A missing chair leg is a collision, while a wall 3 cm off is harmless. Such a map needs explicit free space, which a point cloud does not contain.

**A conservation architect measuring a façade** needs the opposite. Free space is irrelevant, but a 3 cm error in a cornice is a wrong drawing. This map needs accurate surfaces and an honest statement of their uncertainty. It also needs a guarantee that nothing was smoothed into existence where nothing was measured.

This course is built around the second purpose, measured against a survey. Chapter 12 is where the distinction becomes concrete. It explains why recall is reported over all surveyed geometry and also over geometry the sensor actually observed. A method that fills holes plausibly scores well on the first and gains nothing on the second.

## 1.4 Representations

A representation is a choice of what $\mathcal S$ is allowed to be. Each choice makes some questions cheap and others impossible.

### Explicit representations

**Point set.** $\mathcal P = \{\mathbf p_i\}_{i=1}^N$. A point set is what the sensor gives, and it is the representation of the survey used as the reference here. It has no connectivity, normals, inside or outside. Two points 2 cm apart may lie on the same wall or on a wall and the lamp in front of it. Without more information, the point set cannot tell which.

**Surfels.** Each element is a small oriented disc $(\mathbf p_i, \mathbf n_i, r_i)$: a centre, a normal and a radius. Surfels add orientation and extent to points. They render well and stay easy to update, but they still leave the topology unstated.

**Triangle mesh.** A mesh is a pair $\mathcal M = (V, F)$ of vertices $V \subset \mathbb R^3$ and triangular faces $F$, defining a piecewise-linear surface. It is the usual end product, because it answers everything a CAD tool asks: area, normals, inside and outside, and the distance from any point. Its weakness is incremental update. Merging new measurements into a mesh means re-deciding its connectivity.

### Implicit representations

**Occupancy.** Space is divided into cells $c$, and each cell holds the probability $o_c = P(c \text{ is occupied})$. Updates are additive in the log-odds:

$$
\ell_c = \log\frac{o_c}{1-o_c}.
$$

Under independence assumptions examined in Chapter 17, a new measurement adds a term to $\ell_c$. An occupancy grid states free space explicitly, which navigation needs. It represents surfaces only to within a cell.

**Signed distance field.** A function $f:\mathbb R^3 \to \mathbb R$ gives the distance to the nearest surface, positive in front and negative behind. The surface is its zero level set:

$$
\mathcal S = f^{-1}(0) = \{\mathbf x : f(\mathbf x) = 0\}.
$$

A true distance function satisfies the eikonal equation $\lVert\nabla f\rVert = 1$ almost everywhere, and its gradient at the surface is the normal.

Stored on a grid and evaluated between grid points by interpolation, $f$ locates the surface far more finely than the grid spacing. A grid of 5 cm can place a wall to a few millimetres, because the zero crossing is interpolated, not snapped to a cell.

In practice $f$ is stored only near surfaces, clipped to $[-\tau, \tau]$: the *truncated* signed distance field, or TSDF. Chapter 18 derives why averaging truncated distances from many sweeps is a least-squares estimate of the surface position.

**Radiance field.** A pair of functions defined everywhere:

- a density $\sigma(\mathbf x) \ge 0$
- a colour $\mathbf c(\mathbf x, \mathbf d)$ that depends on the viewing direction

Along a camera ray $\mathbf x(t) = \mathbf o + t\mathbf d$, the rendered colour is the volume-rendering integral:

$$
C(\mathbf o,\mathbf d) = \int_{t_n}^{t_f} T(t)\,\sigma(\mathbf x(t))\,\mathbf c(\mathbf x(t),\mathbf d)\,\mathrm dt,
\qquad
T(t) = \exp\!\Big(-\!\int_{t_n}^{t}\sigma(\mathbf x(s))\,\mathrm ds\Big).
$$

$T(t)$ is the probability that light travels from $t_n$ to $t$ unblocked. Nothing in this formulation requires $\sigma$ to concentrate on a thin surface. A radiance field can reproduce images with density smeared through space, which is why its geometry has to be extracted and checked separately (Chapter 35).

**Gaussians.** The scene is a set of anisotropic Gaussians

$$
G_i(\mathbf x) = \exp\!\big(-\tfrac12(\mathbf x-\boldsymbol\mu_i)^\top\boldsymbol\Sigma_i^{-1}(\mathbf x-\boldsymbol\mu_i)\big),
$$

each with an opacity and a view-dependent colour, rendered by projecting the Gaussians to the image and blending them front to back. This is explicit and fast to render. It inherits the radiance field's indifference to where exactly the surface is (Chapter 36).

### What each one costs: a calculation

Representations differ most sharply in how their memory grows with resolution. A dense grid over a region of volume $V$ at cell size $v$ holds $V/v^3$ cells.

Take the survey of Keble College, cut to 40 m around the walk. Its points fit in a box of 274 × 259 × 79 m, so $V = 5.6\times10^{6}\,\text{m}^3$. At $v = 5$ cm a dense grid over that box holds

$$
\frac{5.6\times 10^{6}}{(0.05)^3} = 4.5\times 10^{10}\ \text{cells}.
$$

At 8 bytes per cell (a distance and a weight, as single-precision floats), that is 358 GB. Halving the cell size multiplies it by eight.

A dense grid also pays for the extremes of the data. Of the survey's points, 98.9 % lie in a band 28 m tall. The box is 79 m tall because 194 points lie more than 5 m above that band, the highest 43 m above it, and the grid allocates every cell up to them.

The surfaces themselves are two-dimensional. A TSDF only needs the cells within $\tau$ of a surface of area $A$:

$$
N_\text{band} \approx \frac{A}{v^2}\cdot\frac{2\tau}{v} .
$$

That count grows as $v^{-3}$ through the band term, but it is proportional to the surface area, not the volume.

Sparse structures exploit exactly this. A hashed voxel grid, or the VDB tree used in Chapter 19, allocates memory only where surfaces are. For a site like Keble, most of the volume is air above the lawns.

**Measured on the survey.** The survey's points fall in $1.08\times10^{7}$ of the $4.5\times10^{10}$ cells, 0.024 %. Taking that count as $A/v^2$ and $\tau = 15$ cm, so $2\tau/v = 6$, the band holds about $6.5\times10^{7}$ cells, or 0.52 GB. That is about 690 times less than the dense grid over the same box.

### Summary

| Representation | Surface | Free space | Appearance | Memory grows with | Incremental update | Chapters |
|---|---|---|---|---|---|---|
| point set | sampled | no | per point | number of samples | append | 15 |
| surfels | sampled, oriented | no | per element | number of elements | merge nearby elements | 15 |
| mesh | continuous | inside/outside, if closed | texture | surface complexity | hard | 16, 18 |
| occupancy | to within a cell | yes | no | volume, or surface if sparse | add log-odds | 17 |
| (T)SDF | sub-cell, interpolated | near surfaces | optional | surface band if sparse | weighted average | 18–26 |
| radiance field | not directly | implicit in density | yes | network or grid size | retraining | 35 |
| Gaussians | not directly | implicit | yes | number of Gaussians | optimisation | 36 |

<figure class="plate">
<div class="panels">
<div><img src="../assets/ch01/fig1-2-points.webp" width="1000" height="892" loading="lazy" alt="A doorway with steps in a stone façade, drawn as a dense cloud of grey points, with a bush on each side of the door."><span class="label">Points, 2.0 million returns (Chapter 15)</span></div>
<div><img src="../assets/ch01/fig1-2-occ.webp" width="1000" height="892" loading="lazy" alt="The same doorway built from small grey cubes, the occupied 10 cm cells. Windows and the door opening are clear; parts of the bushes and ground are missing."><span class="label">Occupancy, 10 cm cells (Chapter 17)</span></div>
<div><img src="../assets/ch01/fig1-2-tsdf.webp" width="1000" height="892" loading="lazy" alt="The points again, cut by a horizontal plane at chest height. Along the wall the plane shows a red band behind the surface and a blue band in front."><span class="label">Signed distance, a slice 1.4 m above the ground (Chapter 18)</span></div>
<div><img src="../assets/ch01/fig1-2-mesh.webp" width="1000" height="892" loading="lazy" alt="The same doorway as a smooth grey surface. Window recesses and steps are sharp, and the bushes are lumpy."><span class="label">Mesh, the zero level set (Chapters 16 and 18)</span></div>
<div class="span2"><img src="../assets/ch01/fig1-2-slice.webp" width="1280" height="880" loading="lazy" alt="The slice seen from above as a grid of coloured squares. A dark line runs along the wall and into the door reveals, with red on the wall side and blue on the open side. Below it, in the open, a loose scatter of red and blue squares."><span class="label">The slice from above, 8 m wide and 5.5 m deep, seen from the same side: the wall at the top, the open quadrangle below</span></div>
</div>
<!-- generated:fig1-2-key -->
<svg class="key" viewBox="0 0 560 56" role="img" aria-label="Colour key: signed distance from red, 15 cm behind a surface, through light grey at the surface, to blue, 15 cm in front; flat pale grey, not observed; dark line, the zero level set."><defs><linearGradient id="divk"><stop offset="0" stop-color="#ec4647"/><stop offset=".5" stop-color="#efefef"/><stop offset="1" stop-color="#2370cd"/></linearGradient></defs><rect x="20" y="16" width="300" height="12" fill="url(#divk)"/><line class="grid" x1="20.0" x2="20.0" y1="30" y2="34"/><text class="tick" x="20.0" y="47" text-anchor="middle">−15</text><line class="grid" x1="170.0" x2="170.0" y1="30" y2="34"/><text class="tick" x="170.0" y="47" text-anchor="middle">0</text><line class="grid" x1="320.0" x2="320.0" y1="30" y2="34"/><text class="tick" x="320.0" y="47" text-anchor="middle">+15</text><text class="tick" x="330" y="26">cm, behind / in front</text><rect x="440" y="16" width="12" height="12" fill="#e4e4e4"/><text class="tick" x="458" y="26">not observed</text></svg>
<!-- /generated:fig1-2-key -->
<figcaption><b>Figure 1.2.</b> One 8 m section of a Keble façade, a doorway with steps, in four representations. All four come from the same 2.0 million de-skewed returns of the whole walk, and each is a minimal version of the method of the chapter named under it. <b>Points</b> keep every return, people walking past included. <b>Occupancy</b> keeps the 19,547 cells whose log-odds ends above zero: each return adds 0.85 to its cell, and each ray that passes through a cell takes 0.4 away. <b>Signed distance</b> is shown as one horizontal slice. Red is behind a surface, blue is in front, and the dark line is where the field changes sign. Flat grey cells are those no return came within 15 cm of. Seen from above, the line follows the wall, turns into the door reveals and wraps the bush. The loose scatter 1.2 m or more in front of the wall was not there when the survey was made: of the 164 returns in it, 99.4 % have no survey point within 50 cm. <b>Mesh</b> is the zero level set of the signed distance, 98,057 vertices. This figure fails one of its acceptance tests (see "State of this chapter"). Code: <code>labs/ch01/facade.py</code>, <code>diag_facade.py</code>, <code>publish.py</code>.</figcaption>
</figure>

## 1.5 A short history in five systems

The field moved in steps, each set off by a change in sensors or computing hardware. Five systems mark the steps that matter for this course.

**1996: volumetric range fusion.** Curless and Levoy merged many range images of an object into a single model (Curless and Levoy, 1996). Each range image contributes a signed distance $d_i(\mathbf x)$ and a weight $w_i(\mathbf x)$ to every cell near its surface. The fused field is the weighted average:

$$
D(\mathbf x) = \frac{\sum_i w_i(\mathbf x)\,d_i(\mathbf x)}{\sum_i w_i(\mathbf x)},\qquad W(\mathbf x) = \sum_i w_i(\mathbf x).
$$

They computed it incrementally:

$$
D_{k+1} = \frac{W_k D_k + w_{k+1} d_{k+1}}{W_k + w_{k+1}}, \qquad W_{k+1} = W_k + w_{k+1}.
$$

In one dimension, the fused zero crossing is the weighted mean of the measured ranges. The paper also kept track of empty space, so that holes could be filled consistently with what the scanner had seen through. Almost every TSDF method in use today, the baseline of Part E included, is this update with different weights and data structures.

**2011: KinectFusion.** Newcombe and colleagues ran the same fusion in real time on a graphics card, fed by a consumer depth camera, and tracked the camera against the model being built (Newcombe et al., 2011). Each frame was aligned by ICP to a surface ray-cast from the current TSDF, then fused into it. Mapping and tracking became one loop. Its fixed dense grid limited it to a room. Later systems made the grid sparse, which is why a city block now fits in memory.

**2014: LOAM.** Zhang and Singh split LiDAR odometry into two processes running at different rates (Zhang and Singh, 2014):

- a fast one that matched edge and planar features between sweeps
- a slow one that registered them to a growing map

It made accurate LiDAR odometry practical on a moving platform, and descendants of its feature design are still in common use. (This course has not yet read the paper in full. Its role here is historical, and Chapter 28 treats it properly.)

**2016: COLMAP.** Schönberger and Frahm rebuilt incremental structure from motion: geometric verification of image pairs, next-best-view selection, triangulation that tolerates outlier matches, and repeated bundle adjustment (Schönberger and Frahm, 2016). The result recovered camera poses and sparse geometry from unordered photographs reliably enough to become the default tool. The dataset used here ships COLMAP trajectories for that reason.

**2020 and 2023: radiance fields and Gaussians.** Mildenhall and colleagues represented a scene as a neural network mapping position and viewing direction to density and colour, trained through the volume-rendering integral of Section 1.4 (Mildenhall et al., 2020). Three years later, Kerbl and colleagues replaced the network with millions of explicit anisotropic Gaussians rasterised directly. Training dropped to tens of minutes, and rendering reached real-time rates at 1080p (Kerbl et al., 2023). Both changed what "reconstruction" means in computer vision, and both remain primarily view-synthesis methods. Whether their geometry is metrically correct is a separate question, examined on survey data in Part H.

## 1.6 Where errors come from

A reconstructed point is wrong when any link in the chain $\mathbf p^W = \mathbf T_{WB}(t)\,\mathbf T_{BL}\,(\rho\,\mathbf u)$ is wrong. The useful habit is to estimate each link's contribution in centimetres before running any method. That tells you which errors can be averaged away and which cannot.

### Propagating sensor and pose error to a point

Write the world point as $\mathbf p^W = \mathbf R\,\rho\,\mathbf u + \mathbf t$, where $(\mathbf R,\mathbf t)$ is the sensor pose.

Perturb the range by $\delta\rho$, the rotation by a small angle vector $\boldsymbol\delta\theta$ (so $\mathbf R \leftarrow \mathbf R\,\mathrm{Exp}(\boldsymbol\delta\theta)$), and the translation by $\boldsymbol\delta t$. To first order, with $\mathbf p = \rho\mathbf u$ and $[\cdot]_\times$ the cross-product matrix:

$$
\delta\mathbf p^W \approx \mathbf R\,\mathbf u\,\delta\rho \;-\; \mathbf R\,[\mathbf p]_\times\,\boldsymbol\delta\theta \;+\; \boldsymbol\delta t .
$$

If the three error sources are independent, the covariance of the point is

$$
\boldsymbol\Sigma_{\mathbf p} \approx \sigma_\rho^2\,(\mathbf R\mathbf u)(\mathbf R\mathbf u)^\top
\;+\; \mathbf R\,[\mathbf p]_\times\,\boldsymbol\Sigma_\theta\,[\mathbf p]_\times^\top\mathbf R^\top
\;+\; \boldsymbol\Sigma_t .
$$

Two facts follow.

**Range noise points along the beam.** It lies along the beam and does not grow with range.

**Rotation error grows with range.** It acts perpendicular to the beam with magnitude $\lVert[\mathbf p]_\times\boldsymbol\delta\theta\rVert \le \rho\,\lVert\boldsymbol\delta\theta\rVert$. A pose that is off by $0.1° = 1.75\times10^{-3}$ rad moves a point by:

| Range | Displacement |
|---|---|
| 5 m | 0.9 cm |
| 20 m | 3.5 cm |
| 60 m | 10.5 cm (the sensor's maximum range) |

At long range, angular pose error, not the sensor, sets the accuracy.

### The error budget of this dataset

| Source | Size | Averages out over many sweeps? | Where it is handled |
|---|---|---|---|
| Range noise | ±3 cm typical, per the sensor's specification | yes, as $\sigma/\sqrt N$ for $N$ independent returns on a surface | Ch. 6, 18 |
| Range bias | systematic, unknown until measured | **no**; every return shares it | Ch. 6, 24 |
| Trajectory error | about 1–2 cm, as stated for the reference trajectory | partly; its slowly varying part does not | Ch. 12, 31 |
| Angular pose error | 0.1° → 3.5 cm at 20 m (table above) | partly | Ch. 31 |
| Motion during a sweep | see below | **no**, if ignored; removed by de-skewing | Ch. 14 |
| Beam footprint, mixed echoes | up to the depth gap at an edge | no | Ch. 6, 22 |
| Moving objects, change since the survey | arbitrary | no | Ch. 20, 38 |
| Discretisation | up to half a cell without interpolation | no | Ch. 18 |
| Survey (reference) error | 1.9 mm at 10 m, 5.3 mm at 40 m; average misfit between scans 3–7 mm across the dataset's sites | n/a; this is the floor of the evaluation | Ch. 12 |

The column that matters is the third. Averaging is the reason fusion works. Random range noise of 3 cm averaged over 100 independent returns falls to 3 mm.

A bias $b$ shared by all returns does not fall at all: the fused surface converges, with ever more confidence, to the wrong place. A moving person is not noise around the wall either. Averaging the person into the wall moves the wall.

The question of when more data helps is answered with care in Chapter 20. The short version is that it helps only for errors with zero mean that are independent of each other.

### A worked example: motion during one sweep

A sweep takes $\Delta t = 0.1$ s. Suppose the whole sweep is placed with the pose at its middle. A return fired at time offset $s \in [-\Delta t/2, \Delta t/2]$ from the middle is then displaced by roughly

$$
\lVert\delta\mathbf p\rVert \approx \lVert\mathbf v\, s + \boldsymbol\omega\, s \times \mathbf p\rVert
\;\le\; |s|\,(\lVert\mathbf v\rVert + \lVert\boldsymbol\omega\rVert\,\rho),
$$

where $\mathbf v$ and $\boldsymbol\omega$ are the linear and angular velocity.

For walking at $1.2$ m/s while turning at $30°/\text{s}$ ($0.52$ rad/s), the worst case $|s| = 0.05$ s gives:

| Range | $\lvert s\rvert\,(\lVert\mathbf v\rVert + \lVert\boldsymbol\omega\rVert\,\rho)$ | Displacement |
|---|---|---|
| 5 m | $0.05\,(1.2 + 0.52 \times 5)$ | 19 cm |
| 20 m | $0.05\,(1.2 + 0.52 \times 20)$ | 58 cm |

These are not small corrections. They are larger than every evaluation threshold used in this course. This is why Chapter 14 places each return with the pose at its own timestamp.

**Measured on this recording.** Over consecutive 0.1 s windows of the reference trajectory, the sensor moves a median 12.2 cm per sweep, which is 1.22 m/s. It turns a median 1.78° per sweep (17.8°/s), 4.87° at the 95th percentile (48.7°/s) and 7.59° at the 99th (75.9°/s). With the median speed, the worst-case displacement at 5 m and 20 m is:

| Rotation rate | 5 m | 20 m |
|---|---|---|
| median, 17.8°/s | 14 cm | 37 cm |
| 95th percentile, 48.7°/s | 27 cm | 91 cm |
| 99th percentile, 75.9°/s | 39 cm | 139 cm |

The bound assumes constant velocity across the sweep. The reference trajectory is sampled at 20 Hz, so the turning rate can change halfway through a sweep. Chapter 14 therefore uses the pose at each return's own time, not a velocity.

<figure class="plate">
<div class="panels">
<div><img src="../assets/ch01/fig1-3-single.webp" width="1400" height="1160" loading="lazy" alt="One LiDAR sweep seen from above, every return placed with one pose. Returns on the walls and at long range are dark blue, meaning far from the survey."><span class="label">One pose for the whole sweep</span></div>
<div><img src="../assets/ch01/fig1-3-deskew.webp" width="1400" height="1160" loading="lazy" alt="The same sweep with each return placed with the pose at its own time. Most returns are light blue, meaning close to the survey."><span class="label">The pose at each return's own time</span></div>
</div>
<!-- generated:fig1-3-key -->
<svg class="key" viewBox="0 0 560 56" role="img" aria-label="Colour key: distance to the survey, light blue 0 cm to dark blue 20 cm or more; grey, no survey point within 2 m."><defs><linearGradient id="seqk"><stop offset="0.000" stop-color="#9dc8f7"/><stop offset="0.100" stop-color="#84b9f3"/><stop offset="0.200" stop-color="#6aabf1"/><stop offset="0.300" stop-color="#519ced"/><stop offset="0.400" stop-color="#338ced"/><stop offset="0.500" stop-color="#257de0"/><stop offset="0.600" stop-color="#2370cd"/><stop offset="0.700" stop-color="#1b64be"/><stop offset="0.800" stop-color="#1757ac"/><stop offset="0.900" stop-color="#0f4a96"/><stop offset="1.000" stop-color="#0e3d7e"/></linearGradient></defs><rect x="20" y="16" width="300" height="12" fill="url(#seqk)"/><line class="grid" x1="20.0" x2="20.0" y1="30" y2="34"/><text class="tick" x="20.0" y="47" text-anchor="middle">0</text><line class="grid" x1="95.0" x2="95.0" y1="30" y2="34"/><text class="tick" x="95.0" y="47" text-anchor="middle">5</text><line class="grid" x1="170.0" x2="170.0" y1="30" y2="34"/><text class="tick" x="170.0" y="47" text-anchor="middle">10</text><line class="grid" x1="245.0" x2="245.0" y1="30" y2="34"/><text class="tick" x="245.0" y="47" text-anchor="middle">15</text><line class="grid" x1="320.0" x2="320.0" y1="30" y2="34"/><text class="tick" x="320.0" y="47" text-anchor="middle">20</text><text class="tick" x="330" y="26">cm to the survey</text><rect x="440" y="16" width="12" height="12" fill="#bdbab3"/><text class="tick" x="458" y="26">none within 2 m</text></svg>
<!-- /generated:fig1-3-key -->
<!-- generated:fig1-3-chart -->
<svg class="chart" viewBox="0 0 640 300" role="img" aria-labelledby="f13t f13d">
<title id="f13t">Median distance to the survey by range band</title>
<desc id="f13d">Two lines over five range bands. With a pose per return the median stays between 1.9 and 4.5 cm. With one pose per sweep it rises from 2.7 to 6.6 cm. Values in the table below.</desc>
<line class="grid" x1="52" x2="490" y1="256.0" y2="256.0"/><text class="tick" x="44" y="260.0" text-anchor="end">0</text>
<line class="grid" x1="52" x2="490" y1="199.0" y2="199.0"/><text class="tick" x="44" y="203.0" text-anchor="end">2</text>
<line class="grid" x1="52" x2="490" y1="142.0" y2="142.0"/><text class="tick" x="44" y="146.0" text-anchor="end">4</text>
<line class="grid" x1="52" x2="490" y1="85.0" y2="85.0"/><text class="tick" x="44" y="89.0" text-anchor="end">6</text>
<line class="grid" x1="52" x2="490" y1="28.0" y2="28.0"/><text class="tick" x="44" y="32.0" text-anchor="end">8</text>
<text class="tick" x="44" y="16" text-anchor="end">cm</text>
<text class="tick" x="95.8" y="276" text-anchor="middle">1–5 m</text>
<text class="tick" x="183.4" y="276" text-anchor="middle">5–10 m</text>
<text class="tick" x="271.0" y="276" text-anchor="middle">10–20 m</text>
<text class="tick" x="358.6" y="276" text-anchor="middle">20–40 m</text>
<text class="tick" x="446.2" y="276" text-anchor="middle">40–60 m</text>
<text class="tick" x="271.0" y="294" text-anchor="middle">range from the sensor</text>
<polyline class="line s2" points="95.8,179.5 183.4,177.7 271.0,133.8 358.6,113.3 446.2,68.8"/>
<circle class="dot s2" cx="95.8" cy="179.5" r="4.5"><title>1–5 m, one pose per sweep: 2.68 cm (n = 261,166)</title></circle>
<circle class="dot s2" cx="183.4" cy="177.7" r="4.5"><title>5–10 m, one pose per sweep: 2.75 cm (n = 186,026)</title></circle>
<circle class="dot s2" cx="271.0" cy="133.8" r="4.5"><title>10–20 m, one pose per sweep: 4.29 cm (n = 86,092)</title></circle>
<circle class="dot s2" cx="358.6" cy="113.3" r="4.5"><title>20–40 m, one pose per sweep: 5.01 cm (n = 54,239)</title></circle>
<circle class="dot s2" cx="446.2" cy="68.8" r="4.5"><title>40–60 m, one pose per sweep: 6.57 cm (n = 9,452)</title></circle>
<line class="line s2" x1="458.2" x2="472.2" y1="68.8" y2="68.8"/><text class="lab" x="478.2" y="72.8">one pose per sweep</text>
<polyline class="line s1" points="95.8,192.0 183.4,201.3 271.0,186.6 358.6,159.2 446.2,126.5"/>
<circle class="dot s1" cx="95.8" cy="192.0" r="4.5"><title>1–5 m, pose per return: 2.25 cm (n = 261,166)</title></circle>
<circle class="dot s1" cx="183.4" cy="201.3" r="4.5"><title>5–10 m, pose per return: 1.92 cm (n = 186,026)</title></circle>
<circle class="dot s1" cx="271.0" cy="186.6" r="4.5"><title>10–20 m, pose per return: 2.44 cm (n = 86,092)</title></circle>
<circle class="dot s1" cx="358.6" cy="159.2" r="4.5"><title>20–40 m, pose per return: 3.39 cm (n = 54,239)</title></circle>
<circle class="dot s1" cx="446.2" cy="126.5" r="4.5"><title>40–60 m, pose per return: 4.54 cm (n = 9,452)</title></circle>
<line class="line s1" x1="458.2" x2="472.2" y1="126.5" y2="126.5"/><text class="lab" x="478.2" y="130.5">pose per return</text>
</svg>
<!-- /generated:fig1-3-chart -->
<figcaption><b>Figure 1.3.</b> <b>Top:</b> sweep 2818 seen from above, each return coloured by its distance to the survey. The sweep turns 4.75° in its 0.1 s, the turn closest to the 95th percentile over all sweeps (the median sweep turns 1.77°). Placed with one pose, its returns at 20–40 m lie a median 22.8 cm from the survey and those at 40–60 m 44.3 cm. With a pose per return the medians are 7.3 and 5.7 cm. <b>Bottom:</b> median distance by range band over the 20 sweeps spread evenly through the recording, the sample of the chapter's acceptance test. With one pose per sweep the median grows from 2.7 cm at 1–5 m to 6.6 cm at 40–60 m, the growth with range that Section 1.6 derives. With a pose per return it stays between 1.9 and 4.5 cm. Code: <code>labs/ch01/fig_data.py</code>, <code>render.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig1-3-table -->
| Range | Returns | One pose per sweep (cm) | Pose per return (cm) |
|---|---:|---:|---:|
| 1–5 m | 261,166 | 2.68 | 2.25 |
| 5–10 m | 186,026 | 2.75 | 1.92 |
| 10–20 m | 86,092 | 4.29 | 2.44 |
| 20–40 m | 54,239 | 5.01 | 3.39 |
| 40–60 m | 9,452 | 6.57 | 4.54 |
<!-- /generated:fig1-3-table -->

## 1.7 What you will have built, and the route to it

The course has three levels (see the [table of contents](toc.md)).

**Level 1.** You build every stage of a LiDAR reconstruction under the reference trajectory:

- reading and checking the raw data
- de-skewing
- a measurement protocol whose noise floor you know before comparing anything
- a volumetric-fusion baseline
- the forward-model method developed in Part F, from its derivation to a streaming C++ implementation

**Level 2.** You remove the reference trajectory and estimate your own. Trajectory error and reconstruction error are then measured separately, so that each loss can be traced.

**Level 3.** You add cameras, neural and Gaussian representations, and several sessions, towards a map of a whole site.

Every number in the chapters ahead comes from code in this repository run on the recording described in the first paragraph, unless it is marked as quoted from a paper. Every figure is rendered from those runs.

## Run it yourself

Every number and figure in this chapter comes from the scripts in `labs/ch01/`, run on the dataset. The commands below start from an empty folder and end with the images and tables on this page. Run them from the root of the repository.

**Set up.** Follow [Setup](setup.md) for the environment and Blender, then download the three files the chapter reads, 6.2 GB in total, and run the tests:

```bash
hf download ori-drs/oxford_spires_dataset --repo-type dataset --local-dir data/spires \
    sequences/2024-03-12-keble-college-04/raw/lidar-clouds.zip \
    sequences/2024-03-12-keble-college-04/processed/trajectory/gt-tum.txt \
    ground_truth_map/keble-college/merged-cloud-1cm.pcd
python -m pytest tests
```

The tests need no data. They compare the code with answers worked out by hand: the byte count of a point-cloud file, one ray through an occupancy grid, a sensor moving at a known speed, a camera projection, and a plane fused into a signed distance field.

**Run.** Each script with a `--smoke` option runs with it first. A smoke run uses the same code and data on a few sweeps and small images, and prints `"PASS": true` only if its acceptance tests hold. If one fails, stop and find out why before running the full step.

```bash
python -m labs.ch01.build_data runs/ch01_smoke --smoke
python -m labs.ch01.build_data runs/ch01
python -m labs.ch01.diag_accum runs/ch01
python -m labs.ch01.survey_extent runs/ch01
python -m labs.ch01.fig_data runs/ch01 site --smoke
python -m labs.ch01.fig_data runs/ch01 site
python -m labs.ch01.fig_data runs/ch01 sweep --smoke
python -m labs.ch01.fig_data runs/ch01 sweep
python -m labs.ch01.facade runs/ch01 --smoke
python -m labs.ch01.facade runs/ch01
python -m labs.ch01.diag_facade runs/ch01
python -m labs.ch01.publish runs/ch01 docs/assets/ch01
python labs/ch01/chart.py runs/ch01/fig/sweep.json
```

The sequence took 13 minutes on a machine with 24 CPU cores and two NVIDIA RTX 5070 graphics cards, after the download. The full data run is the longest step, at 3.4 minutes, and needs about 12 GB of memory.

**Compare.** The JSON outputs of the published run are in `results/ch01/`, with the same file names as in `runs/ch01/` and `runs/ch01/fig/`. A run in a fresh copy of the repository, with a newly created environment, reproduced every number on this page to the digits shown. These four are quick to check:

| File and key | Value |
|---|---|
| `runs/ch01/stats.json`, `S3_median_deskew_m` | 0.0211 |
| `runs/ch01/stats.json`, `voxels_5cm` | 23,715,957 |
| `runs/ch01/fig/sweep.json`, `chosen.index` | 2818 |
| `runs/ch01/fig/facade.json`, `F1.mesh_median_cm` and `F1.returns_median_cm` | 3.58 and 2.57 |

The full façade run ends with `"PASS": false`. That is the failed test of Figure 1.2, described at the end of this chapter, and it is expected. The images agree with the published ones to within a fraction of a grey level per pixel, because neither Blender's path tracer nor the WebP encoder is bit-exact across builds.

## Exercises

1. **Ray casting by hand.** A sensor at $\mathbf o = (0, 0, 1.5)$ m looks along $\mathbf u \propto (1, 0, -0.2)$ at flat ground $z = 0$ and a wall $x = 12$ m. Compute $r_{\mathcal S}(\mathbf o, \mathbf u)$, and say which surface is hit and why.
   *Answer: the ground, at $\rho = 7.65$ m. The wall would be at 12.24 m*
2. **Angular error.** At what range does a 0.05° pose error equal the 3 cm range noise of the sensor?
   *Answer: $0.03 / 8.73\times10^{-4} \approx 34$ m*
3. **Memory.** Repeat the dense-grid calculation of Section 1.4 at 2 cm cells. Then estimate the band count for 30,000 m² of surface with $\tau = 10$ cm.
   *Answer: dense, $7.0\times10^{11}$ cells, about 5.6 TB at 8 B per cell. Band, $(3\times10^4/4\times10^{-4})\times 10 = 7.5\times10^{8}$ cells, about 6 GB*
4. **Bias against noise.** A wall is observed by $N$ returns with independent noise $\sigma = 3$ cm and a common bias $b = 1$ cm. Write the root-mean-square error of the averaged position as a function of $N$, and find the $N$ beyond which more returns change it by less than 1 mm.
   *Answer: $\sqrt{b^2 + \sigma^2/N}$. It falls from 1.41 cm at $N=9$ to 1.05 cm at $N=90$. One more return changes it by less than 1 mm from $N = 5$ onwards ($1.673 \to 1.581$ cm). It never falls below $b = 1$ cm*
5. **Reading critically.** Find a paper that reports reconstruction quality on a dataset with a survey reference. Which of the three ill-posedness problems of Section 1.1 does its method address explicitly, and which does it leave to the evaluation?

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the paper.

- Curless, B. and Levoy, M. (1996). A volumetric method for building complex models from range images. *SIGGRAPH*. [P] here, implemented in Ch. 18
- Newcombe, R. A. et al. (2011). KinectFusion: Real-time dense surface mapping and tracking. *ISMAR*. [P]
- Zhang, J. and Singh, S. (2014). LOAM: Lidar odometry and mapping in real-time. *RSS*. [P], not yet read in full
- Schönberger, J. L. and Frahm, J.-M. (2016). Structure-from-motion revisited. *CVPR*. [P] here, re-run in Ch. 33
- Mildenhall, B. et al. (2020). NeRF: Representing scenes as neural radiance fields for view synthesis. *ECCV*. [P]
- Kerbl, B. et al. (2023). 3D Gaussian splatting for real-time radiance field rendering. *ACM Transactions on Graphics* (SIGGRAPH). [P]
- Tao, Y. et al. (2025). The Oxford Spires Dataset: benchmarking large-scale LiDAR-visual localisation, reconstruction and radiance field methods. *International Journal of Robotics Research*. doi:10.1177/02783649251369905. Source of the sensor, survey and trajectory accuracies quoted in Section 1.6
- Reijgwart, V., Behley, J., Vidal-Calleja, T., Oleynikova, H., Ott, L., Stachniss, C. and Kim, A. (2026). Dense map representation. In Carlone, L., Kim, A., Barfoot, T., Cremers, D. and Dellaert, F. (eds.), *SLAM Handbook: From Localization and Mapping to Spatial Intelligence*, chapter 5. Cambridge University Press. Background to Section 1.4

## State of this chapter

| Item | Status |
|---|---|
| Text, derivations, exercises | written, exercise answers checked by hand |
| Chapter 1 data run (all 6,825 covered sweeps) | acceptance tests pass |
| Figures 1.1 and 1.3, measured values in 1.4 and 1.6 | from that run, acceptance tests pass |
| Figure 1.2 | published with one acceptance test **failed**, cause measured |
| Reproduction from a fresh copy and a new environment ("Run it yourself") | every number on the page reproduced to the digits shown |

The data run's first acceptance test, on the error of a single sweep against the survey, failed at 2.55 cm against a 2.5 cm limit. Single sweeps range from 1.2 to 14 cm, and the limit had been taken from a value pooled over 20 sweeps. The test was replaced by that 20-sweep form, which passes at 2.11 cm. Two sweeps at 13.5 and 14 cm are not yet explained. Chapter 11 examines them.

Figure 1.3 first failed a known-answer test that bounded each return's motion with one velocity for the whole sweep. On sweep 2818 the turning rate is 64°/s in the first 50 ms and 31°/s in the next, so 7 % of returns exceeded that bound. The test now uses the poses themselves, and every return stays within it.

Figure 1.2 requires its mesh to lie no further from the survey than the single returns it was built from. On one sweep in ten it passed (2.55 cm against 2.60 cm). On all sweeps it fails, at 3.58 cm against 2.57 cm, and a second run gave the same numbers to the last digit. The mesh is built by plain averaging, which keeps a surface wherever any return fell, even where later rays passed through empty space. The cause test splits the mesh vertices by the occupancy of their cell, counting distances up to 50 cm as the acceptance test does:

- 61 % of the vertices lie in cells the occupancy grid marks occupied, a median 2.07 cm from the survey
- 39 % lie in cells that rays passed through more often than they ended in, a median 10.9 cm from the survey, and 18 % of these have no survey point within 50 cm

Of all the vertices with no survey point within 50 cm, 82 % lie in front of the door between 0.3 and 2.2 m above the ground, where people walk, and 91 % lie in cells with free-space evidence. Removing them needs the free-space reasoning of Chapter 17, which this chapter's minimal fusion leaves out on purpose. Code: `labs/ch01/diag_facade.py`.
