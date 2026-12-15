# 4. Rotations, rigid motion and coordinate frames

The LiDAR of the Oxford Spires rig is mounted turned by half a turn about its vertical axis. The calibration file says so in four numbers, $q = (0, 0, 1, 0)$, stored with the scalar last. Leave that rotation out of the pipeline of Chapter 1 and the median return lands 8.1 m from where it belongs. The same returns are then a median of only 72 cm from the nearest survey point, because in a quadrangle a point thrown 8 m usually lands near some other wall. Read the same four numbers with the scalar first and the sensor is upside down instead.

This chapter is about not making those errors, and about recognising them when someone else has. Sections 4.1 to 4.4 give the algebra, implemented in `recon3d/se3.py` with property tests against SciPy. Sections 4.5 and 4.7 measure two things the algebra predicts: how well poses interpolate on the real trajectory, and when the first-order propagation of pose uncertainty stops being right. The lab at the end applies five realistic convention errors to 20 sweeps of Keble College 04.

## 4.1 Rotation matrices, axis–angle and unit quaternions

A rotation matrix $R$ is orthogonal with determinant $+1$. Its columns are the rotated axes, and $R^{-1} = R^\top$. Nine numbers describe three degrees of freedom, so most of the numbers are redundant.

A rotation by angle $\theta$ about the unit axis $\mathbf a$ can be written as the rotation vector $\boldsymbol\phi = \theta\mathbf a$. Rodrigues' formula turns it into a matrix:

$$R = I + \sin\theta\,[\mathbf a]_\times + (1-\cos\theta)\,[\mathbf a]_\times^2,$$

where $[\mathbf a]_\times$ is the matrix of the cross product, $[\mathbf a]_\times \mathbf v = \mathbf a \times \mathbf v$.

A unit quaternion stores the same rotation as $\mathbf q = (\sin\tfrac\theta2\,\mathbf a,\ \cos\tfrac\theta2)$, vector part first and scalar last in the course's storage order. The half angle has a consequence: $\mathbf q$ and $-\mathbf q$ describe the same rotation, because adding a full turn to $\theta$ flips the sign of both parts. The calibration quaternion $(0, 0, 1, 0)$ is therefore $\sin\tfrac\theta2 = 1$ about the $z$ axis, a half turn.

Composing rotations multiplies quaternions. The Hamilton product of $\mathbf q_a = (\mathbf v_a, w_a)$ and $\mathbf q_b = (\mathbf v_b, w_b)$ is

$$\mathbf q_a \otimes \mathbf q_b = \big(w_a\mathbf v_b + w_b\mathbf v_a + \mathbf v_a\times\mathbf v_b,\ \ w_a w_b - \mathbf v_a\cdot\mathbf v_b\big),$$

and $R(\mathbf q_a\otimes\mathbf q_b) = R(\mathbf q_a)\,R(\mathbf q_b)$. The test suite checks that identity on 500 random pairs. To go back from a matrix to a quaternion, `rot_to_quat` divides by the largest of four candidate expressions (Shepperd's method). The naive formula divides by $w$, which is zero for every half turn, including this rig's.

## 4.2 Quaternion conventions

Two independent choices hide behind the word "quaternion", and files rarely state either.

The first is the order of storage. TUM trajectories, ROS messages and SciPy put the scalar last, $(x, y, z, w)$. Eigen's constructor, many papers and some calibration tools put it first, $(w, x, y, z)$. The numbers do not tell you which, except when one of them is obviously the scalar. Read $(0, 0, 1, 0)$ scalar-first and it becomes $w = 0$, $y = 1$: a half turn about $y$, which turns the sensor upside down. The lab measures what that does to the map (variant V2).

The second is the multiplication rule. Hamilton's convention has $ij = k$. The JPL convention, common in aerospace and in some visual–inertial code, has $ij = -k$ and also stores the scalar last. For the same four numbers the JPL rotation matrix is the transpose of the Hamilton one. Code that takes a JPL quaternion as Hamilton therefore applies every rotation backwards (variant V5).

One combination is harmless, and it is the one this rig has. A half turn is its own inverse, so reading the calibration quaternion in the wrong multiplication convention changes nothing. The trajectory's quaternions describe general rotations and have no such luck.

The course stores Hamilton quaternions scalar-last everywhere, and `quat_to_rot` takes an explicit `order` argument. It does not guess.

## 4.3 Rigid transforms in SE(3)

A pose is a rotation and a translation, kept as a 4 × 4 matrix

$$T_{AB} = \begin{pmatrix} R_{AB} & \mathbf t_{AB} \\ \mathbf 0^\top & 1\end{pmatrix},\qquad \mathbf p^A = R_{AB}\,\mathbf p^B + \mathbf t_{AB}.$$

The subscripts read right to left: $T_{AB}$ takes coordinates in frame $B$ to frame $A$. Composition chains them, $T_{AC} = T_{AB}T_{BC}$, and the inverse is

$$T_{AB}^{-1} = T_{BA} = \begin{pmatrix} R_{AB}^\top & -R_{AB}^\top\mathbf t_{AB} \\ \mathbf 0^\top & 1\end{pmatrix}.$$

A direction, such as a surface normal or a ray, is rotated and never translated. `apply_dir` exists so that this is not done by hand.

For this rig, $T_{BL}$ has $R = R_z(\pi)$ and $\mathbf t = (0, 0, 0.124)$ m. Its inverse has the same rotation and $\mathbf t = -R_z(\pi)^\top(0, 0, 0.124) = (0, 0, -0.124)$ m. Using the inverse by mistake (variant V3) leaves every rotation correct and moves every return by exactly 0.248 m along the body's vertical axis. The rotation conceals the mistake, and only a check that looks at vertical position will find it.

## 4.4 Lie groups for practitioners

An optimiser needs to make small changes to a pose and stay on the set of valid poses. Adding a small matrix to $R$ breaks orthogonality, so the change is made in the tangent space instead: three numbers for a rotation, six for a pose, mapped onto the group by the exponential map. For rotations the exponential is Rodrigues' formula with $\boldsymbol\phi$ as the input, and the logarithm inverts it:

$$\theta = \arccos\frac{\operatorname{tr}R - 1}{2},\qquad \boldsymbol\phi = \frac{\theta}{2\sin\theta}\,(R - R^\top)^\vee.$$

That formula divides by $\sin\theta$, which vanishes at $\theta = \pi$, where $R - R^\top$ is zero as well. `log_so3` switches within $10^{-3}$ rad of a half turn to the symmetric part, $\tfrac12(R + R^\top) = \cos\theta\, I + (1-\cos\theta)\,\mathbf a\mathbf a^\top$, reads the axis from its largest column, and takes the sign from $R - R^\top$. A test checks that the logarithm recovers 200 rotation vectors at $\pi - 10^{-4}$ to $10^{-9}$.

For a pose, $\boldsymbol\xi = (\boldsymbol\rho, \boldsymbol\phi)$ and

$$\exp(\boldsymbol\xi) = \begin{pmatrix}\exp(\boldsymbol\phi) & J_l(\boldsymbol\phi)\,\boldsymbol\rho\\ \mathbf 0^\top & 1\end{pmatrix},\qquad J_l(\boldsymbol\phi) = I + \frac{1-\cos\theta}{\theta^2}[\boldsymbol\phi]_\times + \frac{\theta-\sin\theta}{\theta^3}[\boldsymbol\phi]_\times^2 .$$

The course perturbs poses on the right, $T\exp(\boldsymbol\xi)$, so $\boldsymbol\xi$ is expressed in the body's own frame. A point $\mathbf p$ seen from the perturbed pose moves, to first order, by

$$\frac{\partial\, T\exp(\boldsymbol\xi)\,\mathbf p}{\partial\boldsymbol\xi}\bigg|_{\boldsymbol\xi=0} = \big(R \quad -R\,[\mathbf p]_\times\big),$$

a 3 × 6 Jacobian with the translation columns first. Registration (Chapter 27) and the batch estimator of Chapter 23 are built from this matrix. `point_jacobian` matches central finite differences on 100 random poses and points.

## 4.5 Interpolating poses

Every return in Chapter 1 has its own time, and its pose comes from interpolating the reference trajectory between two recorded poses: spherical linear interpolation (slerp) for the rotation and a straight line for the position. Slerp moves at constant angular rate along the shorter arc:

$$\operatorname{slerp}(\mathbf q_0, \mathbf q_1, s) = \frac{\sin((1-s)\Omega)}{\sin\Omega}\,\mathbf q_0 + \frac{\sin(s\Omega)}{\sin\Omega}\,\mathbf q_1,\qquad \cos\Omega = \mathbf q_0\cdot\mathbf q_1 ,$$

with $\mathbf q_1$ negated first if $\mathbf q_0\cdot\mathbf q_1 < 0$. For a constant rotation rate and constant velocity it is exact, and on the time stamps of the real trajectory the course's routine reproduces such a motion to $2\times10^{-13}$ (check I2). A screw motion, rotating while translating along a helix, is already outside the model. With the same rates the position error reaches 8.5 mm at 0.1 s spacing.

The reference trajectory of Keble College 04 has 17,439 poses over 680.8 s. Their spacing has a median of 0.050 s, which makes it 20 Hz. The smallest gap is 18 μs and the largest 0.147 s. Thinning it to every $k$-th pose and interpolating the rest back measures how quickly the error grows with the spacing:

<!-- generated:interp-table -->
| Pose spacing | midpoint, position (mm) | midpoint, rotation (°) | all dropped, position median (mm) | position 95th pct (mm) | all dropped, rotation median (°) | rotation 95th pct (°) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 s | 0.77 | 0.178 | 0.77 | 3.13 | 0.178 | 0.779 |
| 0.2 s | 3.51 | 0.623 | 2.94 | 8.71 | 0.51 | 1.67 |
| 0.4 s | 13.2 | 1.51 | 9.1 | 23.2 | 1.07 | 3.14 |
| 0.8 s | 26.5 | 2.84 | 17.4 | 37.9 | 2.02 | 5.7 |
| 1.6 s | 31 | 4.35 | 26.8 | 79.2 | 3.15 | 8.37 |
<!-- /generated:interp-table -->

The check written before the run, I1, predicted that the median error would grow as the square of the spacing, with a log–log slope between 1.6 and 2.4 from 0.1 to 0.2 s. Position gave 1.93 and rotation 1.52, so I1 failed. The prediction was about the midpoint, and the median pooled poses at a quarter, half and three quarters of each gap. Linear interpolation errs by $s(1-s)\,a\,\Delta t^2/2$ at fraction $s$ of the gap, less away from the middle. Measured at midpoints only, the slopes are 2.19 and 1.80. Beyond 0.4 s the slope falls below 1: the walker's motion has turned within the gap, and the error stops growing with $\Delta t^2$.

At the file's own 0.05 s spacing the midpoint error cannot be measured, because there is no pose between two recorded ones. Extrapolating the midpoint values with the measured slopes gives 0.17 mm and 0.051°. That is a prediction, not a measurement. The rotation part matters more than the position part: 0.051° moves a return at 10 m by 9 mm, a large share of the 2.1 cm median of Chapter 1. Chapter 14 returns to it.

Continuous-time trajectories replace the pose list by a smooth function of time, for example a B-spline on the group, and fit it to all measurements together. They are not used before Part G.

## 4.6 Frame graphs

The course names frames with single letters and keeps one transform per edge:

<figure class="plate" markdown>

```mermaid
flowchart LR
  L["L: LiDAR"] -- "T_BL: half turn about z,<br/>0.124 m up (calibration)" --> B["B: body"]
  B -- "T_WB(t): reference trajectory,<br/>20 Hz, interpolated per return" --> W["W: survey frame"]
  W -- "subtract (−129.44, −133.29, −14.27) m<br/>before storing as float32" --> S["site frame (storage)"]
  W -- "Chapter 1, Figure 1.2" --> F["façade frame (a, b, h)"]
```

<figcaption><b>Figure 4.1.</b> The frames of Keble College 04 as the course uses them. An arrow points from the frame a transform takes coordinates from to the frame it takes them to. Cameras and the IMU join at B in Chapter 9.</figcaption>
</figure>

A return goes from $L$ to $W$ as $\mathbf p^W = T_{WB}(t)\,T_{BL}\,\mathbf p^L$, the equation of Chapter 1. When each transform is stored with its two frame letters and each product is checked for matching inner letters, a wrong product is caught where it is written. Products like $T_{BL}T_{WB}$ do not compose and should not appear.

The site frame exists only because of Section 3.6: survey coordinates reach 200 m, and the course subtracts a fixed offset before it stores anything as single precision.

## 4.7 Uncertainty on poses

A pose estimate with covariance $\Sigma_\xi$ on its tangent vector puts a covariance on every point it carries. To first order, with $J$ the Jacobian of Section 4.4,

$$\Sigma_p \approx J\,\Sigma_\xi\,J^\top .$$

For a point 20 m ahead and 1° of rotation uncertainty per axis, the across-ray standard deviation is $20 \times 0.01745 = 0.35$ m, and along the ray only the 1 cm of translation uncertainty remains. The lab `cov.py` compares this with 200,000 Monte Carlo samples of the perturbed pose:

<figure class="plate">
<!-- generated:fig4-2-chart -->
<svg class="chart" viewBox="0 0 640 330" role="img" aria-labelledby="f42t f42d">
<title id="f42t">A point 20 m ahead seen from a pose with rotation uncertainty, Monte Carlo against first order</title>
<desc id="f42d">Two panels, 10 and 30 degrees of rotation uncertainty, each with 600 Monte Carlo samples of the point in the sensor frame. The samples lie on an arc of radius 20 m around the sensor and their mean sits inside the arc. The first-order ellipse is a thin vertical bar at 20 m, with no extent along the ray.</desc>
<rect x="40.0" y="18" width="260.0" height="272.0" fill="none" class="grid"/>
<text class="tick" x="62.3" y="306.0" text-anchor="middle">0</text>
<text class="tick" x="108.7" y="306.0" text-anchor="middle">5</text>
<text class="tick" x="155.1" y="306.0" text-anchor="middle">10</text>
<text class="tick" x="201.6" y="306.0" text-anchor="middle">15</text>
<text class="tick" x="248.0" y="306.0" text-anchor="middle">20</text>
<text class="tick" x="294.4" y="306.0" text-anchor="middle">25</text>
<text class="tick" x="170.0" y="324" text-anchor="middle">along the ray (m), σ = 10°</text>
<polyline class="ref dotted" points="194.9,284.0 197.4,281.4 199.9,278.7 202.3,276.0 204.7,273.2 207.0,270.4 209.3,267.5 211.5,264.6 213.6,261.7 215.7,258.7 217.7,255.6 219.7,252.6 221.6,249.5 223.4,246.3 225.2,243.1 226.9,239.9 228.6,236.7 230.2,233.4 231.7,230.1 233.2,226.7 234.6,223.4 235.9,220.0 237.1,216.6 238.3,213.1 239.5,209.6 240.5,206.2 241.5,202.6 242.4,199.1 243.3,195.6 244.1,192.0 244.8,188.4 245.4,184.8 246.0,181.2 246.5,177.6 246.9,174.0 247.3,170.4 247.6,166.7 247.8,163.1 247.9,159.5 248.0,155.8 248.0,152.2 247.9,148.5 247.8,144.9 247.6,141.3 247.3,137.6 246.9,134.0 246.5,130.4 246.0,126.8 245.4,123.2 244.8,119.6 244.1,116.0 243.3,112.4 242.4,108.9 241.5,105.4 240.5,101.8 239.5,98.4 238.3,94.9 237.1,91.4 235.9,88.0 234.6,84.6 233.2,81.3 231.7,77.9 230.2,74.6 228.6,71.3 226.9,68.1 225.2,64.9 223.4,61.7 221.6,58.5 219.7,55.4 217.7,52.4 215.7,49.3 213.6,46.3 211.5,43.4 209.3,40.5 207.0,37.6 204.7,34.8 202.3,32.0 199.9,29.3 197.4,26.6 194.9,24.0"/>
<circle class="pt s1" cx="244.0" cy="126.0" r="1.5"/>
<circle class="pt s1" cx="245.1" cy="127.3" r="1.5"/>
<circle class="pt s1" cx="243.8" cy="130.9" r="1.5"/>
<circle class="pt s1" cx="244.3" cy="117.6" r="1.5"/>
<circle class="pt s1" cx="239.9" cy="185.5" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="149.2" r="1.5"/>
<circle class="pt s1" cx="243.3" cy="126.5" r="1.5"/>
<circle class="pt s1" cx="242.7" cy="133.6" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="155.9" r="1.5"/>
<circle class="pt s1" cx="241.5" cy="180.4" r="1.5"/>
<circle class="pt s1" cx="240.9" cy="166.0" r="1.5"/>
<circle class="pt s1" cx="242.1" cy="117.9" r="1.5"/>
<circle class="pt s1" cx="244.4" cy="157.7" r="1.5"/>
<circle class="pt s1" cx="238.9" cy="114.2" r="1.5"/>
<circle class="pt s1" cx="244.6" cy="182.8" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="160.9" r="1.5"/>
<circle class="pt s1" cx="245.4" cy="123.6" r="1.5"/>
<circle class="pt s1" cx="246.3" cy="158.7" r="1.5"/>
<circle class="pt s1" cx="235.2" cy="210.1" r="1.5"/>
<circle class="pt s1" cx="238.8" cy="121.7" r="1.5"/>
<circle class="pt s1" cx="245.6" cy="124.0" r="1.5"/>
<circle class="pt s1" cx="241.3" cy="158.7" r="1.5"/>
<circle class="pt s1" cx="243.6" cy="185.5" r="1.5"/>
<circle class="pt s1" cx="244.8" cy="120.8" r="1.5"/>
<circle class="pt s1" cx="232.4" cy="162.4" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="177.5" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="173.0" r="1.5"/>
<circle class="pt s1" cx="244.4" cy="120.0" r="1.5"/>
<circle class="pt s1" cx="239.9" cy="105.4" r="1.5"/>
<circle class="pt s1" cx="241.8" cy="201.9" r="1.5"/>
<circle class="pt s1" cx="246.7" cy="139.5" r="1.5"/>
<circle class="pt s1" cx="245.0" cy="122.1" r="1.5"/>
<circle class="pt s1" cx="234.7" cy="85.3" r="1.5"/>
<circle class="pt s1" cx="225.2" cy="70.9" r="1.5"/>
<circle class="pt s1" cx="238.2" cy="206.5" r="1.5"/>
<circle class="pt s1" cx="247.9" cy="155.9" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="143.3" r="1.5"/>
<circle class="pt s1" cx="238.6" cy="124.6" r="1.5"/>
<circle class="pt s1" cx="236.8" cy="209.3" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="157.7" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="167.6" r="1.5"/>
<circle class="pt s1" cx="235.8" cy="218.5" r="1.5"/>
<circle class="pt s1" cx="239.5" cy="99.3" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="159.9" r="1.5"/>
<circle class="pt s1" cx="238.7" cy="111.8" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="146.9" r="1.5"/>
<circle class="pt s1" cx="231.7" cy="112.9" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="163.5" r="1.5"/>
<circle class="pt s1" cx="247.8" cy="163.4" r="1.5"/>
<circle class="pt s1" cx="240.8" cy="127.6" r="1.5"/>
<circle class="pt s1" cx="246.1" cy="178.8" r="1.5"/>
<circle class="pt s1" cx="242.1" cy="122.3" r="1.5"/>
<circle class="pt s1" cx="237.2" cy="92.7" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="158.1" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="136.2" r="1.5"/>
<circle class="pt s1" cx="245.4" cy="177.2" r="1.5"/>
<circle class="pt s1" cx="235.9" cy="190.1" r="1.5"/>
<circle class="pt s1" cx="246.1" cy="180.1" r="1.5"/>
<circle class="pt s1" cx="238.8" cy="97.4" r="1.5"/>
<circle class="pt s1" cx="246.3" cy="172.3" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="162.4" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="132.6" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="158.6" r="1.5"/>
<circle class="pt s1" cx="238.5" cy="95.2" r="1.5"/>
<circle class="pt s1" cx="236.5" cy="172.0" r="1.5"/>
<circle class="pt s1" cx="238.7" cy="97.4" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="174.7" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="154.4" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="144.3" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="136.4" r="1.5"/>
<circle class="pt s1" cx="247.9" cy="151.0" r="1.5"/>
<circle class="pt s1" cx="239.6" cy="190.6" r="1.5"/>
<circle class="pt s1" cx="235.1" cy="116.6" r="1.5"/>
<circle class="pt s1" cx="245.2" cy="140.0" r="1.5"/>
<circle class="pt s1" cx="243.5" cy="156.8" r="1.5"/>
<circle class="pt s1" cx="244.5" cy="145.5" r="1.5"/>
<circle class="pt s1" cx="245.0" cy="172.6" r="1.5"/>
<circle class="pt s1" cx="246.0" cy="152.1" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="158.5" r="1.5"/>
<circle class="pt s1" cx="242.3" cy="164.8" r="1.5"/>
<circle class="pt s1" cx="244.3" cy="168.7" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="112.6" r="1.5"/>
<circle class="pt s1" cx="244.1" cy="117.6" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="170.3" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="144.1" r="1.5"/>
<circle class="pt s1" cx="244.9" cy="145.1" r="1.5"/>
<circle class="pt s1" cx="236.7" cy="169.1" r="1.5"/>
<circle class="pt s1" cx="240.6" cy="158.4" r="1.5"/>
<circle class="pt s1" cx="244.0" cy="118.5" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="171.1" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="163.2" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="166.6" r="1.5"/>
<circle class="pt s1" cx="239.9" cy="194.3" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="143.1" r="1.5"/>
<circle class="pt s1" cx="244.5" cy="160.4" r="1.5"/>
<circle class="pt s1" cx="244.8" cy="125.6" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="157.3" r="1.5"/>
<circle class="pt s1" cx="244.3" cy="149.1" r="1.5"/>
<circle class="pt s1" cx="245.7" cy="125.8" r="1.5"/>
<circle class="pt s1" cx="242.7" cy="159.1" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="156.1" r="1.5"/>
<circle class="pt s1" cx="224.2" cy="114.5" r="1.5"/>
<circle class="pt s1" cx="245.6" cy="169.5" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="142.4" r="1.5"/>
<circle class="pt s1" cx="233.1" cy="83.1" r="1.5"/>
<circle class="pt s1" cx="244.0" cy="178.5" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="165.0" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="170.5" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="154.0" r="1.5"/>
<circle class="pt s1" cx="244.6" cy="188.2" r="1.5"/>
<circle class="pt s1" cx="245.9" cy="181.1" r="1.5"/>
<circle class="pt s1" cx="236.8" cy="207.3" r="1.5"/>
<circle class="pt s1" cx="240.6" cy="199.7" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="148.7" r="1.5"/>
<circle class="pt s1" cx="232.4" cy="79.7" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="153.8" r="1.5"/>
<circle class="pt s1" cx="246.2" cy="156.1" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="169.7" r="1.5"/>
<circle class="pt s1" cx="244.6" cy="119.7" r="1.5"/>
<circle class="pt s1" cx="237.9" cy="101.4" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="153.0" r="1.5"/>
<circle class="pt s1" cx="245.3" cy="123.4" r="1.5"/>
<circle class="pt s1" cx="247.8" cy="148.2" r="1.5"/>
<circle class="pt s1" cx="242.1" cy="131.5" r="1.5"/>
<circle class="pt s1" cx="241.0" cy="195.8" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="154.6" r="1.5"/>
<circle class="pt s1" cx="242.4" cy="198.3" r="1.5"/>
<circle class="pt s1" cx="245.0" cy="130.2" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="177.1" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="116.4" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="177.5" r="1.5"/>
<circle class="pt s1" cx="232.6" cy="120.0" r="1.5"/>
<circle class="pt s1" cx="245.9" cy="167.2" r="1.5"/>
<circle class="pt s1" cx="246.1" cy="166.6" r="1.5"/>
<circle class="pt s1" cx="244.7" cy="118.6" r="1.5"/>
<circle class="pt s1" cx="243.0" cy="192.5" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="136.1" r="1.5"/>
<circle class="pt s1" cx="238.7" cy="186.3" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="144.7" r="1.5"/>
<circle class="pt s1" cx="242.6" cy="166.0" r="1.5"/>
<circle class="pt s1" cx="235.7" cy="217.2" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="175.6" r="1.5"/>
<circle class="pt s1" cx="244.7" cy="125.7" r="1.5"/>
<circle class="pt s1" cx="241.7" cy="196.7" r="1.5"/>
<circle class="pt s1" cx="246.2" cy="133.6" r="1.5"/>
<circle class="pt s1" cx="244.4" cy="122.9" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="134.0" r="1.5"/>
<circle class="pt s1" cx="245.6" cy="131.1" r="1.5"/>
<circle class="pt s1" cx="242.8" cy="172.6" r="1.5"/>
<circle class="pt s1" cx="242.1" cy="116.1" r="1.5"/>
<circle class="pt s1" cx="244.5" cy="118.2" r="1.5"/>
<circle class="pt s1" cx="235.6" cy="119.8" r="1.5"/>
<circle class="pt s1" cx="227.1" cy="236.6" r="1.5"/>
<circle class="pt s1" cx="243.0" cy="145.0" r="1.5"/>
<circle class="pt s1" cx="241.3" cy="104.8" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="168.8" r="1.5"/>
<circle class="pt s1" cx="241.0" cy="107.0" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="157.0" r="1.5"/>
<circle class="pt s1" cx="243.0" cy="194.5" r="1.5"/>
<circle class="pt s1" cx="243.3" cy="175.9" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="167.6" r="1.5"/>
<circle class="pt s1" cx="230.9" cy="165.1" r="1.5"/>
<circle class="pt s1" cx="242.4" cy="158.7" r="1.5"/>
<circle class="pt s1" cx="241.8" cy="189.0" r="1.5"/>
<circle class="pt s1" cx="241.9" cy="154.1" r="1.5"/>
<circle class="pt s1" cx="241.9" cy="107.9" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="150.1" r="1.5"/>
<circle class="pt s1" cx="245.3" cy="152.1" r="1.5"/>
<circle class="pt s1" cx="238.1" cy="184.6" r="1.5"/>
<circle class="pt s1" cx="243.6" cy="125.3" r="1.5"/>
<circle class="pt s1" cx="243.0" cy="144.6" r="1.5"/>
<circle class="pt s1" cx="246.2" cy="140.1" r="1.5"/>
<circle class="pt s1" cx="244.6" cy="171.0" r="1.5"/>
<circle class="pt s1" cx="245.5" cy="122.6" r="1.5"/>
<circle class="pt s1" cx="239.4" cy="208.0" r="1.5"/>
<circle class="pt s1" cx="245.0" cy="131.4" r="1.5"/>
<circle class="pt s1" cx="244.1" cy="122.5" r="1.5"/>
<circle class="pt s1" cx="240.5" cy="106.2" r="1.5"/>
<circle class="pt s1" cx="236.6" cy="99.3" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="169.3" r="1.5"/>
<circle class="pt s1" cx="245.5" cy="158.3" r="1.5"/>
<circle class="pt s1" cx="236.8" cy="142.7" r="1.5"/>
<circle class="pt s1" cx="241.9" cy="126.5" r="1.5"/>
<circle class="pt s1" cx="235.5" cy="122.8" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="167.6" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="161.2" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="156.6" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="151.8" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="146.4" r="1.5"/>
<circle class="pt s1" cx="243.3" cy="168.2" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="164.6" r="1.5"/>
<circle class="pt s1" cx="238.0" cy="184.8" r="1.5"/>
<circle class="pt s1" cx="245.1" cy="132.7" r="1.5"/>
<circle class="pt s1" cx="244.0" cy="181.1" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="171.8" r="1.5"/>
<circle class="pt s1" cx="245.8" cy="177.6" r="1.5"/>
<circle class="pt s1" cx="236.0" cy="131.1" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="165.3" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="147.1" r="1.5"/>
<circle class="pt s1" cx="240.0" cy="124.8" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="143.6" r="1.5"/>
<circle class="pt s1" cx="230.2" cy="74.8" r="1.5"/>
<circle class="pt s1" cx="243.6" cy="176.3" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="178.7" r="1.5"/>
<circle class="pt s1" cx="244.3" cy="188.2" r="1.5"/>
<circle class="pt s1" cx="231.7" cy="168.5" r="1.5"/>
<circle class="pt s1" cx="245.7" cy="166.9" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="184.5" r="1.5"/>
<circle class="pt s1" cx="242.0" cy="135.7" r="1.5"/>
<circle class="pt s1" cx="242.8" cy="181.0" r="1.5"/>
<circle class="pt s1" cx="239.8" cy="192.4" r="1.5"/>
<circle class="pt s1" cx="246.2" cy="179.0" r="1.5"/>
<circle class="pt s1" cx="242.9" cy="197.3" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="163.2" r="1.5"/>
<circle class="pt s1" cx="239.8" cy="207.3" r="1.5"/>
<circle class="pt s1" cx="242.2" cy="109.2" r="1.5"/>
<circle class="pt s1" cx="246.2" cy="130.4" r="1.5"/>
<circle class="pt s1" cx="243.5" cy="114.1" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="140.7" r="1.5"/>
<circle class="pt s1" cx="238.9" cy="168.1" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="144.7" r="1.5"/>
<circle class="pt s1" cx="233.8" cy="82.9" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="144.2" r="1.5"/>
<circle class="pt s1" cx="241.9" cy="157.6" r="1.5"/>
<circle class="pt s1" cx="241.2" cy="197.5" r="1.5"/>
<circle class="pt s1" cx="234.5" cy="140.3" r="1.5"/>
<circle class="pt s1" cx="245.9" cy="155.4" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="151.4" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="158.4" r="1.5"/>
<circle class="pt s1" cx="247.9" cy="158.7" r="1.5"/>
<circle class="pt s1" cx="242.1" cy="197.4" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="140.8" r="1.5"/>
<circle class="pt s1" cx="245.6" cy="145.2" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="168.7" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="170.0" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="149.8" r="1.5"/>
<circle class="pt s1" cx="244.6" cy="156.1" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="134.5" r="1.5"/>
<circle class="pt s1" cx="245.9" cy="137.7" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="165.8" r="1.5"/>
<circle class="pt s1" cx="242.3" cy="199.0" r="1.5"/>
<circle class="pt s1" cx="236.8" cy="115.7" r="1.5"/>
<circle class="pt s1" cx="230.8" cy="124.5" r="1.5"/>
<circle class="pt s1" cx="243.5" cy="163.0" r="1.5"/>
<circle class="pt s1" cx="246.2" cy="168.6" r="1.5"/>
<circle class="pt s1" cx="236.3" cy="191.2" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="146.9" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="166.4" r="1.5"/>
<circle class="pt s1" cx="242.5" cy="124.9" r="1.5"/>
<circle class="pt s1" cx="242.8" cy="173.4" r="1.5"/>
<circle class="pt s1" cx="243.8" cy="160.6" r="1.5"/>
<circle class="pt s1" cx="239.4" cy="116.0" r="1.5"/>
<circle class="pt s1" cx="240.9" cy="188.0" r="1.5"/>
<circle class="pt s1" cx="244.1" cy="116.8" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="153.5" r="1.5"/>
<circle class="pt s1" cx="241.3" cy="106.3" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="139.7" r="1.5"/>
<circle class="pt s1" cx="245.2" cy="132.4" r="1.5"/>
<circle class="pt s1" cx="246.3" cy="135.2" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="174.4" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="166.7" r="1.5"/>
<circle class="pt s1" cx="247.8" cy="150.3" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="167.8" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="132.7" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="137.0" r="1.5"/>
<circle class="pt s1" cx="242.0" cy="156.8" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="158.6" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="155.0" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="163.3" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="155.4" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="170.8" r="1.5"/>
<circle class="pt s1" cx="245.9" cy="181.5" r="1.5"/>
<circle class="pt s1" cx="239.1" cy="109.7" r="1.5"/>
<circle class="pt s1" cx="239.1" cy="99.7" r="1.5"/>
<circle class="pt s1" cx="243.8" cy="142.9" r="1.5"/>
<circle class="pt s1" cx="246.3" cy="131.0" r="1.5"/>
<circle class="pt s1" cx="240.8" cy="120.0" r="1.5"/>
<circle class="pt s1" cx="239.8" cy="191.4" r="1.5"/>
<circle class="pt s1" cx="237.6" cy="179.7" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="157.4" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="142.7" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="162.4" r="1.5"/>
<circle class="pt s1" cx="238.1" cy="154.1" r="1.5"/>
<circle class="pt s1" cx="244.5" cy="124.2" r="1.5"/>
<circle class="pt s1" cx="239.8" cy="206.7" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="138.9" r="1.5"/>
<circle class="pt s1" cx="240.7" cy="179.3" r="1.5"/>
<circle class="pt s1" cx="242.2" cy="146.7" r="1.5"/>
<circle class="pt s1" cx="237.7" cy="189.3" r="1.5"/>
<circle class="pt s1" cx="239.7" cy="206.0" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="138.8" r="1.5"/>
<circle class="pt s1" cx="232.0" cy="227.7" r="1.5"/>
<circle class="pt s1" cx="247.8" cy="155.6" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="188.6" r="1.5"/>
<circle class="pt s1" cx="225.5" cy="234.7" r="1.5"/>
<circle class="pt s1" cx="231.2" cy="121.4" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="177.9" r="1.5"/>
<circle class="pt s1" cx="234.0" cy="212.9" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="159.6" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="165.1" r="1.5"/>
<circle class="pt s1" cx="244.9" cy="188.1" r="1.5"/>
<circle class="pt s1" cx="241.4" cy="107.4" r="1.5"/>
<circle class="pt s1" cx="244.4" cy="185.4" r="1.5"/>
<circle class="pt s1" cx="241.6" cy="154.3" r="1.5"/>
<circle class="pt s1" cx="241.4" cy="150.2" r="1.5"/>
<circle class="pt s1" cx="236.7" cy="91.3" r="1.5"/>
<circle class="pt s1" cx="244.1" cy="171.4" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="147.3" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="151.1" r="1.5"/>
<circle class="pt s1" cx="238.6" cy="211.7" r="1.5"/>
<circle class="pt s1" cx="240.1" cy="194.1" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="139.0" r="1.5"/>
<circle class="pt s1" cx="241.6" cy="178.8" r="1.5"/>
<circle class="pt s1" cx="246.1" cy="128.4" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="174.9" r="1.5"/>
<circle class="pt s1" cx="234.9" cy="189.5" r="1.5"/>
<circle class="pt s1" cx="243.1" cy="193.7" r="1.5"/>
<circle class="pt s1" cx="243.5" cy="120.3" r="1.5"/>
<circle class="pt s1" cx="246.1" cy="160.3" r="1.5"/>
<circle class="pt s1" cx="244.8" cy="186.6" r="1.5"/>
<circle class="pt s1" cx="245.1" cy="127.1" r="1.5"/>
<circle class="pt s1" cx="238.8" cy="97.0" r="1.5"/>
<circle class="pt s1" cx="247.9" cy="151.5" r="1.5"/>
<circle class="pt s1" cx="241.7" cy="108.1" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="133.4" r="1.5"/>
<circle class="pt s1" cx="245.1" cy="166.5" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="147.2" r="1.5"/>
<circle class="pt s1" cx="241.8" cy="112.2" r="1.5"/>
<circle class="pt s1" cx="245.6" cy="177.6" r="1.5"/>
<circle class="pt s1" cx="240.5" cy="101.6" r="1.5"/>
<circle class="pt s1" cx="244.0" cy="175.0" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="147.1" r="1.5"/>
<circle class="pt s1" cx="220.0" cy="227.2" r="1.5"/>
<circle class="pt s1" cx="246.3" cy="165.0" r="1.5"/>
<circle class="pt s1" cx="245.4" cy="148.2" r="1.5"/>
<circle class="pt s1" cx="245.3" cy="171.4" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="141.2" r="1.5"/>
<circle class="pt s1" cx="241.9" cy="179.5" r="1.5"/>
<circle class="pt s1" cx="246.3" cy="175.2" r="1.5"/>
<circle class="pt s1" cx="245.8" cy="157.3" r="1.5"/>
<circle class="pt s1" cx="244.4" cy="171.1" r="1.5"/>
<circle class="pt s1" cx="240.3" cy="168.3" r="1.5"/>
<circle class="pt s1" cx="243.8" cy="115.6" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="146.1" r="1.5"/>
<circle class="pt s1" cx="245.6" cy="130.5" r="1.5"/>
<circle class="pt s1" cx="237.0" cy="95.1" r="1.5"/>
<circle class="pt s1" cx="244.8" cy="188.1" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="169.5" r="1.5"/>
<circle class="pt s1" cx="244.2" cy="167.0" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="129.7" r="1.5"/>
<circle class="pt s1" cx="245.4" cy="141.1" r="1.5"/>
<circle class="pt s1" cx="245.7" cy="184.0" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="168.3" r="1.5"/>
<circle class="pt s1" cx="236.6" cy="102.5" r="1.5"/>
<circle class="pt s1" cx="243.5" cy="113.9" r="1.5"/>
<circle class="pt s1" cx="246.0" cy="179.2" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="114.7" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="141.7" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="143.8" r="1.5"/>
<circle class="pt s1" cx="244.6" cy="124.9" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="176.9" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="136.7" r="1.5"/>
<circle class="pt s1" cx="242.5" cy="168.9" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="153.6" r="1.5"/>
<circle class="pt s1" cx="232.8" cy="108.4" r="1.5"/>
<circle class="pt s1" cx="232.7" cy="79.8" r="1.5"/>
<circle class="pt s1" cx="242.4" cy="109.6" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="150.3" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="134.7" r="1.5"/>
<circle class="pt s1" cx="232.1" cy="115.7" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="147.4" r="1.5"/>
<circle class="pt s1" cx="245.4" cy="126.7" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="167.3" r="1.5"/>
<circle class="pt s1" cx="242.7" cy="165.2" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="147.1" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="135.2" r="1.5"/>
<circle class="pt s1" cx="234.2" cy="104.8" r="1.5"/>
<circle class="pt s1" cx="241.8" cy="164.7" r="1.5"/>
<circle class="pt s1" cx="238.7" cy="119.4" r="1.5"/>
<circle class="pt s1" cx="245.6" cy="159.0" r="1.5"/>
<circle class="pt s1" cx="242.7" cy="146.8" r="1.5"/>
<circle class="pt s1" cx="237.2" cy="171.8" r="1.5"/>
<circle class="pt s1" cx="242.9" cy="154.3" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="164.2" r="1.5"/>
<circle class="pt s1" cx="237.8" cy="177.6" r="1.5"/>
<circle class="pt s1" cx="243.4" cy="179.6" r="1.5"/>
<circle class="pt s1" cx="240.7" cy="121.2" r="1.5"/>
<circle class="pt s1" cx="242.8" cy="126.3" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="174.9" r="1.5"/>
<circle class="pt s1" cx="238.9" cy="111.5" r="1.5"/>
<circle class="pt s1" cx="240.0" cy="206.4" r="1.5"/>
<circle class="pt s1" cx="239.8" cy="205.9" r="1.5"/>
<circle class="pt s1" cx="239.1" cy="185.2" r="1.5"/>
<circle class="pt s1" cx="245.2" cy="173.5" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="145.2" r="1.5"/>
<circle class="pt s1" cx="241.2" cy="166.2" r="1.5"/>
<circle class="pt s1" cx="243.6" cy="137.4" r="1.5"/>
<circle class="pt s1" cx="242.6" cy="184.1" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="145.5" r="1.5"/>
<circle class="pt s1" cx="237.9" cy="175.8" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="157.2" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="140.1" r="1.5"/>
<circle class="pt s1" cx="244.4" cy="176.9" r="1.5"/>
<circle class="pt s1" cx="239.6" cy="155.7" r="1.5"/>
<circle class="pt s1" cx="246.2" cy="129.0" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="157.9" r="1.5"/>
<circle class="pt s1" cx="240.0" cy="189.6" r="1.5"/>
<circle class="pt s1" cx="237.1" cy="107.8" r="1.5"/>
<circle class="pt s1" cx="239.2" cy="186.2" r="1.5"/>
<circle class="pt s1" cx="242.5" cy="111.6" r="1.5"/>
<circle class="pt s1" cx="216.6" cy="243.8" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="165.4" r="1.5"/>
<circle class="pt s1" cx="245.3" cy="155.9" r="1.5"/>
<circle class="pt s1" cx="236.5" cy="114.4" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="141.6" r="1.5"/>
<circle class="pt s1" cx="243.0" cy="181.2" r="1.5"/>
<circle class="pt s1" cx="244.2" cy="152.7" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="172.9" r="1.5"/>
<circle class="pt s1" cx="241.8" cy="148.2" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="146.8" r="1.5"/>
<circle class="pt s1" cx="240.5" cy="191.4" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="141.0" r="1.5"/>
<circle class="pt s1" cx="237.8" cy="177.5" r="1.5"/>
<circle class="pt s1" cx="243.3" cy="150.8" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="153.3" r="1.5"/>
<circle class="pt s1" cx="243.4" cy="114.1" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="133.3" r="1.5"/>
<circle class="pt s1" cx="240.4" cy="155.6" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="160.3" r="1.5"/>
<circle class="pt s1" cx="246.0" cy="180.9" r="1.5"/>
<circle class="pt s1" cx="238.6" cy="95.9" r="1.5"/>
<circle class="pt s1" cx="237.9" cy="104.7" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="167.9" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="169.6" r="1.5"/>
<circle class="pt s1" cx="244.3" cy="191.0" r="1.5"/>
<circle class="pt s1" cx="243.3" cy="187.3" r="1.5"/>
<circle class="pt s1" cx="243.1" cy="195.5" r="1.5"/>
<circle class="pt s1" cx="234.6" cy="174.8" r="1.5"/>
<circle class="pt s1" cx="240.2" cy="200.9" r="1.5"/>
<circle class="pt s1" cx="243.5" cy="118.5" r="1.5"/>
<circle class="pt s1" cx="244.2" cy="180.5" r="1.5"/>
<circle class="pt s1" cx="234.7" cy="120.2" r="1.5"/>
<circle class="pt s1" cx="242.7" cy="198.0" r="1.5"/>
<circle class="pt s1" cx="243.4" cy="161.4" r="1.5"/>
<circle class="pt s1" cx="240.9" cy="128.4" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="185.9" r="1.5"/>
<circle class="pt s1" cx="244.9" cy="121.6" r="1.5"/>
<circle class="pt s1" cx="245.3" cy="184.6" r="1.5"/>
<circle class="pt s1" cx="241.2" cy="117.6" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="136.3" r="1.5"/>
<circle class="pt s1" cx="243.0" cy="117.4" r="1.5"/>
<circle class="pt s1" cx="245.8" cy="170.5" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="145.8" r="1.5"/>
<circle class="pt s1" cx="243.8" cy="163.7" r="1.5"/>
<circle class="pt s1" cx="244.1" cy="160.6" r="1.5"/>
<circle class="pt s1" cx="241.6" cy="120.5" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="151.8" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="162.0" r="1.5"/>
<circle class="pt s1" cx="240.9" cy="165.7" r="1.5"/>
<circle class="pt s1" cx="235.6" cy="188.1" r="1.5"/>
<circle class="pt s1" cx="244.8" cy="125.0" r="1.5"/>
<circle class="pt s1" cx="237.8" cy="184.5" r="1.5"/>
<circle class="pt s1" cx="242.3" cy="183.3" r="1.5"/>
<circle class="pt s1" cx="244.4" cy="184.5" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="147.1" r="1.5"/>
<circle class="pt s1" cx="231.3" cy="180.0" r="1.5"/>
<circle class="pt s1" cx="236.1" cy="135.7" r="1.5"/>
<circle class="pt s1" cx="246.1" cy="175.6" r="1.5"/>
<circle class="pt s1" cx="245.5" cy="160.5" r="1.5"/>
<circle class="pt s1" cx="231.6" cy="156.8" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="174.3" r="1.5"/>
<circle class="pt s1" cx="239.0" cy="171.6" r="1.5"/>
<circle class="pt s1" cx="245.7" cy="127.1" r="1.5"/>
<circle class="pt s1" cx="245.2" cy="126.6" r="1.5"/>
<circle class="pt s1" cx="241.9" cy="112.7" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="174.6" r="1.5"/>
<circle class="pt s1" cx="244.7" cy="124.1" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="161.3" r="1.5"/>
<circle class="pt s1" cx="242.4" cy="169.2" r="1.5"/>
<circle class="pt s1" cx="245.2" cy="131.9" r="1.5"/>
<circle class="pt s1" cx="237.7" cy="102.3" r="1.5"/>
<circle class="pt s1" cx="242.3" cy="200.0" r="1.5"/>
<circle class="pt s1" cx="239.4" cy="180.4" r="1.5"/>
<circle class="pt s1" cx="239.0" cy="167.5" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="143.6" r="1.5"/>
<circle class="pt s1" cx="234.5" cy="105.1" r="1.5"/>
<circle class="pt s1" cx="239.4" cy="194.8" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="177.2" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="160.9" r="1.5"/>
<circle class="pt s1" cx="235.5" cy="185.3" r="1.5"/>
<circle class="pt s1" cx="245.7" cy="171.0" r="1.5"/>
<circle class="pt s1" cx="244.1" cy="116.3" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="170.8" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="170.4" r="1.5"/>
<circle class="pt s1" cx="240.3" cy="127.5" r="1.5"/>
<circle class="pt s1" cx="246.7" cy="146.7" r="1.5"/>
<circle class="pt s1" cx="245.8" cy="146.9" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="162.1" r="1.5"/>
<circle class="pt s1" cx="232.8" cy="150.6" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="156.8" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="177.5" r="1.5"/>
<circle class="pt s1" cx="233.1" cy="131.8" r="1.5"/>
<circle class="pt s1" cx="247.4" cy="165.2" r="1.5"/>
<circle class="pt s1" cx="237.4" cy="128.6" r="1.5"/>
<circle class="pt s1" cx="245.3" cy="151.4" r="1.5"/>
<circle class="pt s1" cx="244.4" cy="173.5" r="1.5"/>
<circle class="pt s1" cx="228.5" cy="210.8" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="196.1" r="1.5"/>
<circle class="pt s1" cx="245.6" cy="173.0" r="1.5"/>
<circle class="pt s1" cx="246.1" cy="173.8" r="1.5"/>
<circle class="pt s1" cx="242.7" cy="187.9" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="144.1" r="1.5"/>
<circle class="pt s1" cx="247.6" cy="162.2" r="1.5"/>
<circle class="pt s1" cx="242.2" cy="182.5" r="1.5"/>
<circle class="pt s1" cx="231.1" cy="114.5" r="1.5"/>
<circle class="pt s1" cx="243.0" cy="194.2" r="1.5"/>
<circle class="pt s1" cx="244.6" cy="128.8" r="1.5"/>
<circle class="pt s1" cx="239.5" cy="165.7" r="1.5"/>
<circle class="pt s1" cx="230.6" cy="104.7" r="1.5"/>
<circle class="pt s1" cx="241.5" cy="190.3" r="1.5"/>
<circle class="pt s1" cx="245.0" cy="182.8" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="153.7" r="1.5"/>
<circle class="pt s1" cx="244.2" cy="186.3" r="1.5"/>
<circle class="pt s1" cx="230.8" cy="186.4" r="1.5"/>
<circle class="pt s1" cx="236.8" cy="213.2" r="1.5"/>
<circle class="pt s1" cx="247.8" cy="164.0" r="1.5"/>
<circle class="pt s1" cx="239.9" cy="113.9" r="1.5"/>
<circle class="pt s1" cx="247.7" cy="154.9" r="1.5"/>
<circle class="pt s1" cx="244.8" cy="176.7" r="1.5"/>
<circle class="pt s1" cx="248.0" cy="153.2" r="1.5"/>
<circle class="pt s1" cx="244.3" cy="189.2" r="1.5"/>
<circle class="pt s1" cx="238.4" cy="202.5" r="1.5"/>
<circle class="pt s1" cx="241.2" cy="186.3" r="1.5"/>
<circle class="pt s1" cx="220.8" cy="116.0" r="1.5"/>
<circle class="pt s1" cx="230.3" cy="211.6" r="1.5"/>
<circle class="pt s1" cx="247.0" cy="156.3" r="1.5"/>
<circle class="pt s1" cx="232.9" cy="105.9" r="1.5"/>
<circle class="pt s1" cx="233.7" cy="133.2" r="1.5"/>
<circle class="pt s1" cx="240.8" cy="141.8" r="1.5"/>
<circle class="pt s1" cx="246.0" cy="163.4" r="1.5"/>
<circle class="pt s1" cx="244.2" cy="189.3" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="137.5" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="137.7" r="1.5"/>
<circle class="pt s1" cx="227.1" cy="197.8" r="1.5"/>
<circle class="pt s1" cx="242.6" cy="109.2" r="1.5"/>
<circle class="pt s1" cx="242.7" cy="191.7" r="1.5"/>
<circle class="pt s1" cx="231.5" cy="217.8" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="136.5" r="1.5"/>
<circle class="pt s1" cx="237.5" cy="115.6" r="1.5"/>
<circle class="pt s1" cx="244.7" cy="119.5" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="136.8" r="1.5"/>
<circle class="pt s1" cx="244.7" cy="167.1" r="1.5"/>
<circle class="pt s1" cx="243.2" cy="192.8" r="1.5"/>
<circle class="pt s1" cx="246.5" cy="135.1" r="1.5"/>
<circle class="pt s1" cx="236.1" cy="134.3" r="1.5"/>
<circle class="pt s1" cx="241.0" cy="145.3" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="174.4" r="1.5"/>
<circle class="pt s1" cx="247.5" cy="140.9" r="1.5"/>
<circle class="pt s1" cx="235.6" cy="209.8" r="1.5"/>
<circle class="pt s1" cx="244.0" cy="129.2" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="165.7" r="1.5"/>
<circle class="pt s1" cx="237.4" cy="205.8" r="1.5"/>
<circle class="pt s1" cx="241.6" cy="117.8" r="1.5"/>
<circle class="pt s1" cx="241.1" cy="202.1" r="1.5"/>
<circle class="pt s1" cx="246.6" cy="159.5" r="1.5"/>
<circle class="pt s1" cx="244.8" cy="121.0" r="1.5"/>
<circle class="pt s1" cx="241.3" cy="116.1" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="189.1" r="1.5"/>
<circle class="pt s1" cx="243.7" cy="190.0" r="1.5"/>
<circle class="pt s1" cx="243.4" cy="157.0" r="1.5"/>
<circle class="pt s1" cx="247.2" cy="168.5" r="1.5"/>
<circle class="pt s1" cx="243.4" cy="194.0" r="1.5"/>
<circle class="pt s1" cx="246.9" cy="175.8" r="1.5"/>
<circle class="pt s1" cx="239.3" cy="167.4" r="1.5"/>
<circle class="pt s1" cx="245.1" cy="124.6" r="1.5"/>
<circle class="pt s1" cx="235.7" cy="167.0" r="1.5"/>
<circle class="pt s1" cx="246.8" cy="162.2" r="1.5"/>
<circle class="pt s1" cx="246.1" cy="144.6" r="1.5"/>
<circle class="pt s1" cx="241.4" cy="148.6" r="1.5"/>
<circle class="pt s1" cx="241.2" cy="177.2" r="1.5"/>
<circle class="pt s1" cx="245.9" cy="130.2" r="1.5"/>
<circle class="pt s1" cx="246.7" cy="139.5" r="1.5"/>
<circle class="pt s1" cx="244.7" cy="138.9" r="1.5"/>
<circle class="pt s1" cx="245.7" cy="129.3" r="1.5"/>
<circle class="pt s1" cx="244.2" cy="189.8" r="1.5"/>
<circle class="pt s1" cx="241.3" cy="109.6" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="165.5" r="1.5"/>
<circle class="pt s1" cx="246.7" cy="174.6" r="1.5"/>
<circle class="pt s1" cx="242.1" cy="119.0" r="1.5"/>
<circle class="pt s1" cx="237.0" cy="172.5" r="1.5"/>
<circle class="pt s1" cx="243.6" cy="118.2" r="1.5"/>
<circle class="pt s1" cx="246.7" cy="148.7" r="1.5"/>
<circle class="pt s1" cx="237.5" cy="215.2" r="1.5"/>
<circle class="pt s1" cx="229.0" cy="120.3" r="1.5"/>
<circle class="pt s1" cx="245.9" cy="130.7" r="1.5"/>
<circle class="pt s1" cx="224.0" cy="63.1" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="163.3" r="1.5"/>
<circle class="pt s1" cx="246.4" cy="176.2" r="1.5"/>
<circle class="pt s1" cx="247.1" cy="166.9" r="1.5"/>
<circle class="pt s1" cx="247.3" cy="138.5" r="1.5"/>
<ellipse class="line s2" cx="248.0" cy="154.0" rx="1.2" ry="64.8" fill="none"/>
<circle class="dot s2" cx="242.4" cy="154.0" r="4.5"><title>Monte Carlo mean, 0.60 m inside the arc</title></circle>
<circle class="dot s1" cx="248.0" cy="154.0" r="3"><title>the point without noise, 20 m ahead</title></circle>
<rect x="340.0" y="18" width="260.0" height="272.0" fill="none" class="grid"/>
<text class="tick" x="353.0" y="306.0" text-anchor="middle">-25</text>
<text class="tick" x="396.3" y="306.0" text-anchor="middle">-15</text>
<text class="tick" x="439.7" y="306.0" text-anchor="middle">-5</text>
<text class="tick" x="483.0" y="306.0" text-anchor="middle">5</text>
<text class="tick" x="526.3" y="306.0" text-anchor="middle">15</text>
<text class="tick" x="569.7" y="306.0" text-anchor="middle">25</text>
<text class="tick" x="470.0" y="324" text-anchor="middle">along the ray (m), σ = 30°</text>
<polyline class="ref dotted" points="461.3,240.7 464.8,240.6 468.2,240.4 471.6,240.1 475.1,239.6 478.5,239.0 481.8,238.2 485.1,237.3 488.4,236.3 491.7,235.2 494.9,233.9 498.0,232.5 501.1,231.0 504.2,229.3 507.1,227.6 510.0,225.7 512.8,223.7 515.6,221.6 518.2,219.4 520.8,217.1 523.2,214.7 525.6,212.2 527.8,209.6 530.0,206.9 532.1,204.1 534.0,201.3 535.8,198.3 537.5,195.3 539.1,192.3 540.6,189.1 541.9,186.0 543.1,182.7 544.2,179.5 545.1,176.2 545.9,172.8 546.6,169.4 547.2,166.0 547.6,162.6 547.8,159.2 548.0,155.7 548.0,152.3 547.8,148.8 547.6,145.4 547.2,142.0 546.6,138.6 545.9,135.2 545.1,131.8 544.2,128.5 543.1,125.3 541.9,122.0 540.6,118.9 539.1,115.7 537.5,112.7 535.8,109.7 534.0,106.7 532.1,103.9 530.0,101.1 527.8,98.4 525.6,95.8 523.2,93.3 520.8,90.9 518.2,88.6 515.6,86.4 512.8,84.3 510.0,82.3 507.1,80.4 504.2,78.7 501.1,77.0 498.0,75.5 494.9,74.1 491.7,72.8 488.4,71.7 485.1,70.7 481.8,69.8 478.5,69.0 475.1,68.4 471.6,67.9 468.2,67.6 464.8,67.4 461.3,67.3"/>
<circle class="pt s1" cx="542.1" cy="163.8" r="1.5"/>
<circle class="pt s1" cx="525.7" cy="212.0" r="1.5"/>
<circle class="pt s1" cx="468.5" cy="151.9" r="1.5"/>
<circle class="pt s1" cx="507.2" cy="82.6" r="1.5"/>
<circle class="pt s1" cx="545.8" cy="159.1" r="1.5"/>
<circle class="pt s1" cx="495.3" cy="228.8" r="1.5"/>
<circle class="pt s1" cx="544.2" cy="146.6" r="1.5"/>
<circle class="pt s1" cx="541.9" cy="132.2" r="1.5"/>
<circle class="pt s1" cx="440.6" cy="161.3" r="1.5"/>
<circle class="pt s1" cx="538.3" cy="171.6" r="1.5"/>
<circle class="pt s1" cx="472.0" cy="197.5" r="1.5"/>
<circle class="pt s1" cx="479.5" cy="238.3" r="1.5"/>
<circle class="pt s1" cx="449.6" cy="145.7" r="1.5"/>
<circle class="pt s1" cx="510.6" cy="121.2" r="1.5"/>
<circle class="pt s1" cx="536.5" cy="186.2" r="1.5"/>
<circle class="pt s1" cx="546.8" cy="155.2" r="1.5"/>
<circle class="pt s1" cx="545.7" cy="139.3" r="1.5"/>
<circle class="pt s1" cx="524.9" cy="129.1" r="1.5"/>
<circle class="pt s1" cx="541.9" cy="135.8" r="1.5"/>
<circle class="pt s1" cx="504.3" cy="92.3" r="1.5"/>
<circle class="pt s1" cx="540.9" cy="157.9" r="1.5"/>
<circle class="pt s1" cx="540.6" cy="169.7" r="1.5"/>
<circle class="pt s1" cx="532.5" cy="187.7" r="1.5"/>
<circle class="pt s1" cx="540.5" cy="156.5" r="1.5"/>
<circle class="pt s1" cx="547.2" cy="144.3" r="1.5"/>
<circle class="pt s1" cx="533.5" cy="191.8" r="1.5"/>
<circle class="pt s1" cx="536.9" cy="112.4" r="1.5"/>
<circle class="pt s1" cx="470.7" cy="86.1" r="1.5"/>
<circle class="pt s1" cx="535.4" cy="194.8" r="1.5"/>
<circle class="pt s1" cx="528.2" cy="204.2" r="1.5"/>
<circle class="pt s1" cx="531.9" cy="129.5" r="1.5"/>
<circle class="pt s1" cx="538.6" cy="116.9" r="1.5"/>
<circle class="pt s1" cx="537.1" cy="135.7" r="1.5"/>
<circle class="pt s1" cx="546.0" cy="154.3" r="1.5"/>
<circle class="pt s1" cx="524.4" cy="104.5" r="1.5"/>
<circle class="pt s1" cx="543.8" cy="160.6" r="1.5"/>
<circle class="pt s1" cx="539.4" cy="185.9" r="1.5"/>
<circle class="pt s1" cx="532.6" cy="201.4" r="1.5"/>
<circle class="pt s1" cx="527.0" cy="99.0" r="1.5"/>
<circle class="pt s1" cx="537.8" cy="113.4" r="1.5"/>
<circle class="pt s1" cx="502.4" cy="77.7" r="1.5"/>
<circle class="pt s1" cx="515.4" cy="195.8" r="1.5"/>
<circle class="pt s1" cx="527.9" cy="171.2" r="1.5"/>
<circle class="pt s1" cx="529.5" cy="116.3" r="1.5"/>
<circle class="pt s1" cx="545.1" cy="153.9" r="1.5"/>
<circle class="pt s1" cx="541.9" cy="153.7" r="1.5"/>
<circle class="pt s1" cx="546.2" cy="144.1" r="1.5"/>
<circle class="pt s1" cx="529.1" cy="99.9" r="1.5"/>
<circle class="pt s1" cx="485.6" cy="78.7" r="1.5"/>
<circle class="pt s1" cx="527.4" cy="176.6" r="1.5"/>
<circle class="pt s1" cx="541.5" cy="152.9" r="1.5"/>
<circle class="pt s1" cx="503.6" cy="229.7" r="1.5"/>
<circle class="pt s1" cx="531.3" cy="204.2" r="1.5"/>
<circle class="pt s1" cx="514.4" cy="215.6" r="1.5"/>
<circle class="pt s1" cx="507.4" cy="85.6" r="1.5"/>
<circle class="pt s1" cx="547.4" cy="164.3" r="1.5"/>
<circle class="pt s1" cx="519.0" cy="104.4" r="1.5"/>
<circle class="pt s1" cx="528.1" cy="129.7" r="1.5"/>
<circle class="pt s1" cx="545.1" cy="132.0" r="1.5"/>
<circle class="pt s1" cx="543.9" cy="138.8" r="1.5"/>
<circle class="pt s1" cx="545.7" cy="160.9" r="1.5"/>
<circle class="pt s1" cx="518.3" cy="90.6" r="1.5"/>
<circle class="pt s1" cx="543.1" cy="125.4" r="1.5"/>
<circle class="pt s1" cx="533.9" cy="170.7" r="1.5"/>
<circle class="pt s1" cx="530.2" cy="179.6" r="1.5"/>
<circle class="pt s1" cx="544.3" cy="130.8" r="1.5"/>
<circle class="pt s1" cx="521.9" cy="131.8" r="1.5"/>
<circle class="pt s1" cx="515.6" cy="136.2" r="1.5"/>
<circle class="pt s1" cx="543.9" cy="140.8" r="1.5"/>
<circle class="pt s1" cx="545.5" cy="136.6" r="1.5"/>
<circle class="pt s1" cx="535.0" cy="109.8" r="1.5"/>
<circle class="pt s1" cx="535.5" cy="168.0" r="1.5"/>
<circle class="pt s1" cx="502.6" cy="167.7" r="1.5"/>
<circle class="pt s1" cx="484.3" cy="77.9" r="1.5"/>
<circle class="pt s1" cx="505.5" cy="141.9" r="1.5"/>
<circle class="pt s1" cx="547.7" cy="146.8" r="1.5"/>
<circle class="pt s1" cx="534.2" cy="189.9" r="1.5"/>
<circle class="pt s1" cx="546.8" cy="145.1" r="1.5"/>
<circle class="pt s1" cx="521.7" cy="215.9" r="1.5"/>
<circle class="pt s1" cx="535.0" cy="191.9" r="1.5"/>
<circle class="pt s1" cx="508.6" cy="161.4" r="1.5"/>
<circle class="pt s1" cx="541.2" cy="129.2" r="1.5"/>
<circle class="pt s1" cx="546.0" cy="160.9" r="1.5"/>
<circle class="pt s1" cx="542.3" cy="132.1" r="1.5"/>
<circle class="pt s1" cx="521.4" cy="111.3" r="1.5"/>
<circle class="pt s1" cx="516.1" cy="201.0" r="1.5"/>
<circle class="pt s1" cx="533.4" cy="194.2" r="1.5"/>
<circle class="pt s1" cx="520.4" cy="98.6" r="1.5"/>
<circle class="pt s1" cx="511.2" cy="215.0" r="1.5"/>
<circle class="pt s1" cx="517.4" cy="199.3" r="1.5"/>
<circle class="pt s1" cx="522.0" cy="209.1" r="1.5"/>
<circle class="pt s1" cx="541.0" cy="188.0" r="1.5"/>
<circle class="pt s1" cx="543.2" cy="151.0" r="1.5"/>
<circle class="pt s1" cx="536.7" cy="123.1" r="1.5"/>
<circle class="pt s1" cx="537.7" cy="162.1" r="1.5"/>
<circle class="pt s1" cx="543.0" cy="170.5" r="1.5"/>
<circle class="pt s1" cx="538.7" cy="189.3" r="1.5"/>
<circle class="pt s1" cx="533.1" cy="142.5" r="1.5"/>
<circle class="pt s1" cx="531.4" cy="177.2" r="1.5"/>
<circle class="pt s1" cx="526.0" cy="201.5" r="1.5"/>
<circle class="pt s1" cx="533.8" cy="130.0" r="1.5"/>
<circle class="pt s1" cx="540.9" cy="133.1" r="1.5"/>
<circle class="pt s1" cx="545.7" cy="143.9" r="1.5"/>
<circle class="pt s1" cx="536.2" cy="133.3" r="1.5"/>
<circle class="pt s1" cx="532.9" cy="202.6" r="1.5"/>
<circle class="pt s1" cx="534.2" cy="200.6" r="1.5"/>
<circle class="pt s1" cx="541.6" cy="165.1" r="1.5"/>
<circle class="pt s1" cx="546.1" cy="165.9" r="1.5"/>
<circle class="pt s1" cx="542.0" cy="134.9" r="1.5"/>
<circle class="pt s1" cx="521.7" cy="100.7" r="1.5"/>
<circle class="pt s1" cx="520.6" cy="168.5" r="1.5"/>
<circle class="pt s1" cx="526.6" cy="104.8" r="1.5"/>
<circle class="pt s1" cx="450.7" cy="204.0" r="1.5"/>
<circle class="pt s1" cx="512.9" cy="172.1" r="1.5"/>
<circle class="pt s1" cx="545.7" cy="153.1" r="1.5"/>
<circle class="pt s1" cx="547.1" cy="141.4" r="1.5"/>
<circle class="pt s1" cx="530.7" cy="107.7" r="1.5"/>
<circle class="pt s1" cx="543.2" cy="128.5" r="1.5"/>
<circle class="pt s1" cx="502.4" cy="85.1" r="1.5"/>
<circle class="pt s1" cx="524.3" cy="155.6" r="1.5"/>
<circle class="pt s1" cx="534.8" cy="134.1" r="1.5"/>
<circle class="pt s1" cx="535.2" cy="199.2" r="1.5"/>
<circle class="pt s1" cx="520.7" cy="213.9" r="1.5"/>
<circle class="pt s1" cx="538.3" cy="185.5" r="1.5"/>
<circle class="pt s1" cx="540.5" cy="174.8" r="1.5"/>
<circle class="pt s1" cx="544.5" cy="177.4" r="1.5"/>
<circle class="pt s1" cx="510.3" cy="225.3" r="1.5"/>
<circle class="pt s1" cx="537.2" cy="164.6" r="1.5"/>
<circle class="pt s1" cx="534.8" cy="193.2" r="1.5"/>
<circle class="pt s1" cx="516.7" cy="168.6" r="1.5"/>
<circle class="pt s1" cx="543.9" cy="173.1" r="1.5"/>
<circle class="pt s1" cx="544.9" cy="142.0" r="1.5"/>
<circle class="pt s1" cx="544.7" cy="175.7" r="1.5"/>
<circle class="pt s1" cx="542.6" cy="179.2" r="1.5"/>
<circle class="pt s1" cx="545.5" cy="151.4" r="1.5"/>
<circle class="pt s1" cx="510.4" cy="182.7" r="1.5"/>
<circle class="pt s1" cx="547.5" cy="150.2" r="1.5"/>
<circle class="pt s1" cx="520.3" cy="207.2" r="1.5"/>
<circle class="pt s1" cx="534.6" cy="112.5" r="1.5"/>
<circle class="pt s1" cx="547.0" cy="157.5" r="1.5"/>
<circle class="pt s1" cx="464.8" cy="68.5" r="1.5"/>
<circle class="pt s1" cx="513.8" cy="194.2" r="1.5"/>
<circle class="pt s1" cx="541.4" cy="186.5" r="1.5"/>
<circle class="pt s1" cx="526.8" cy="179.3" r="1.5"/>
<circle class="pt s1" cx="471.5" cy="239.9" r="1.5"/>
<circle class="pt s1" cx="514.0" cy="216.7" r="1.5"/>
<circle class="pt s1" cx="521.0" cy="145.0" r="1.5"/>
<circle class="pt s1" cx="536.5" cy="180.8" r="1.5"/>
<circle class="pt s1" cx="505.2" cy="186.4" r="1.5"/>
<circle class="pt s1" cx="547.0" cy="166.2" r="1.5"/>
<circle class="pt s1" cx="536.2" cy="111.0" r="1.5"/>
<circle class="pt s1" cx="513.3" cy="214.6" r="1.5"/>
<circle class="pt s1" cx="538.5" cy="141.2" r="1.5"/>
<circle class="pt s1" cx="511.2" cy="224.0" r="1.5"/>
<circle class="pt s1" cx="530.7" cy="169.6" r="1.5"/>
<circle class="pt s1" cx="498.6" cy="102.7" r="1.5"/>
<circle class="pt s1" cx="524.6" cy="94.9" r="1.5"/>
<circle class="pt s1" cx="520.5" cy="124.2" r="1.5"/>
<circle class="pt s1" cx="542.4" cy="161.9" r="1.5"/>
<circle class="pt s1" cx="508.4" cy="193.1" r="1.5"/>
<circle class="pt s1" cx="537.8" cy="125.7" r="1.5"/>
<circle class="pt s1" cx="524.8" cy="206.1" r="1.5"/>
<circle class="pt s1" cx="540.0" cy="183.9" r="1.5"/>
<circle class="pt s1" cx="526.8" cy="176.0" r="1.5"/>
<circle class="pt s1" cx="532.5" cy="176.5" r="1.5"/>
<circle class="pt s1" cx="535.1" cy="123.0" r="1.5"/>
<circle class="pt s1" cx="533.4" cy="108.1" r="1.5"/>
<circle class="pt s1" cx="497.0" cy="79.2" r="1.5"/>
<circle class="pt s1" cx="497.6" cy="220.7" r="1.5"/>
<circle class="pt s1" cx="544.2" cy="179.2" r="1.5"/>
<circle class="pt s1" cx="534.0" cy="200.6" r="1.5"/>
<circle class="pt s1" cx="527.5" cy="159.2" r="1.5"/>
<circle class="pt s1" cx="487.9" cy="96.9" r="1.5"/>
<circle class="pt s1" cx="522.1" cy="105.2" r="1.5"/>
<circle class="pt s1" cx="465.1" cy="223.0" r="1.5"/>
<circle class="pt s1" cx="512.1" cy="85.3" r="1.5"/>
<circle class="pt s1" cx="501.0" cy="151.7" r="1.5"/>
<circle class="pt s1" cx="526.2" cy="144.2" r="1.5"/>
<circle class="pt s1" cx="477.7" cy="139.0" r="1.5"/>
<circle class="pt s1" cx="509.6" cy="222.6" r="1.5"/>
<circle class="pt s1" cx="495.0" cy="169.0" r="1.5"/>
<circle class="pt s1" cx="545.5" cy="174.5" r="1.5"/>
<circle class="pt s1" cx="542.0" cy="123.9" r="1.5"/>
<circle class="pt s1" cx="516.7" cy="93.0" r="1.5"/>
<circle class="pt s1" cx="499.5" cy="224.6" r="1.5"/>
<circle class="pt s1" cx="489.7" cy="109.6" r="1.5"/>
<circle class="pt s1" cx="524.2" cy="98.5" r="1.5"/>
<circle class="pt s1" cx="536.8" cy="121.8" r="1.5"/>
<circle class="pt s1" cx="538.3" cy="192.9" r="1.5"/>
<circle class="pt s1" cx="517.4" cy="197.7" r="1.5"/>
<circle class="pt s1" cx="546.3" cy="147.1" r="1.5"/>
<circle class="pt s1" cx="526.5" cy="100.8" r="1.5"/>
<circle class="pt s1" cx="543.9" cy="132.1" r="1.5"/>
<circle class="pt s1" cx="534.6" cy="151.1" r="1.5"/>
<circle class="pt s1" cx="547.9" cy="153.8" r="1.5"/>
<circle class="pt s1" cx="522.5" cy="114.5" r="1.5"/>
<circle class="pt s1" cx="547.9" cy="154.9" r="1.5"/>
<circle class="pt s1" cx="491.3" cy="232.8" r="1.5"/>
<circle class="pt s1" cx="537.8" cy="184.7" r="1.5"/>
<circle class="pt s1" cx="547.8" cy="157.4" r="1.5"/>
<circle class="pt s1" cx="541.9" cy="158.4" r="1.5"/>
<circle class="pt s1" cx="540.9" cy="154.7" r="1.5"/>
<circle class="pt s1" cx="503.1" cy="108.0" r="1.5"/>
<circle class="pt s1" cx="529.9" cy="183.4" r="1.5"/>
<circle class="pt s1" cx="546.5" cy="139.9" r="1.5"/>
<circle class="pt s1" cx="534.4" cy="160.8" r="1.5"/>
<circle class="pt s1" cx="513.7" cy="133.6" r="1.5"/>
<circle class="pt s1" cx="530.2" cy="137.6" r="1.5"/>
<circle class="pt s1" cx="539.6" cy="120.2" r="1.5"/>
<circle class="pt s1" cx="536.0" cy="193.5" r="1.5"/>
<circle class="pt s1" cx="541.2" cy="186.6" r="1.5"/>
<circle class="pt s1" cx="534.9" cy="143.9" r="1.5"/>
<circle class="pt s1" cx="528.6" cy="105.0" r="1.5"/>
<circle class="pt s1" cx="547.8" cy="155.0" r="1.5"/>
<circle class="pt s1" cx="522.6" cy="173.3" r="1.5"/>
<circle class="pt s1" cx="517.7" cy="219.1" r="1.5"/>
<circle class="pt s1" cx="526.2" cy="188.1" r="1.5"/>
<circle class="pt s1" cx="536.7" cy="150.1" r="1.5"/>
<circle class="pt s1" cx="542.1" cy="182.1" r="1.5"/>
<circle class="pt s1" cx="529.9" cy="101.2" r="1.5"/>
<circle class="pt s1" cx="514.7" cy="168.1" r="1.5"/>
<circle class="pt s1" cx="530.2" cy="171.5" r="1.5"/>
<circle class="pt s1" cx="501.9" cy="197.5" r="1.5"/>
<circle class="pt s1" cx="533.8" cy="170.3" r="1.5"/>
<circle class="pt s1" cx="520.0" cy="207.7" r="1.5"/>
<circle class="pt s1" cx="546.3" cy="170.6" r="1.5"/>
<circle class="pt s1" cx="546.5" cy="140.0" r="1.5"/>
<circle class="pt s1" cx="493.5" cy="139.9" r="1.5"/>
<circle class="pt s1" cx="487.2" cy="84.4" r="1.5"/>
<circle class="pt s1" cx="519.2" cy="215.9" r="1.5"/>
<circle class="pt s1" cx="547.1" cy="154.9" r="1.5"/>
<circle class="pt s1" cx="548.0" cy="155.6" r="1.5"/>
<circle class="pt s1" cx="532.3" cy="104.2" r="1.5"/>
<circle class="pt s1" cx="540.0" cy="189.6" r="1.5"/>
<circle class="pt s1" cx="524.5" cy="95.0" r="1.5"/>
<circle class="pt s1" cx="547.3" cy="149.9" r="1.5"/>
<circle class="pt s1" cx="523.3" cy="211.4" r="1.5"/>
<circle class="pt s1" cx="518.3" cy="182.0" r="1.5"/>
<circle class="pt s1" cx="494.4" cy="232.8" r="1.5"/>
<circle class="pt s1" cx="546.1" cy="136.3" r="1.5"/>
<circle class="pt s1" cx="524.6" cy="199.1" r="1.5"/>
<circle class="pt s1" cx="460.7" cy="127.8" r="1.5"/>
<circle class="pt s1" cx="525.9" cy="115.4" r="1.5"/>
<circle class="pt s1" cx="505.5" cy="97.8" r="1.5"/>
<circle class="pt s1" cx="547.5" cy="157.0" r="1.5"/>
<circle class="pt s1" cx="538.4" cy="114.8" r="1.5"/>
<circle class="pt s1" cx="547.2" cy="142.1" r="1.5"/>
<circle class="pt s1" cx="523.0" cy="125.0" r="1.5"/>
<circle class="pt s1" cx="541.6" cy="174.4" r="1.5"/>
<circle class="pt s1" cx="495.6" cy="131.9" r="1.5"/>
<circle class="pt s1" cx="536.9" cy="195.0" r="1.5"/>
<circle class="pt s1" cx="525.1" cy="196.1" r="1.5"/>
<circle class="pt s1" cx="523.5" cy="193.8" r="1.5"/>
<circle class="pt s1" cx="504.7" cy="80.0" r="1.5"/>
<circle class="pt s1" cx="473.2" cy="128.4" r="1.5"/>
<circle class="pt s1" cx="524.2" cy="123.5" r="1.5"/>
<circle class="pt s1" cx="529.8" cy="178.9" r="1.5"/>
<circle class="pt s1" cx="521.4" cy="124.1" r="1.5"/>
<circle class="pt s1" cx="516.9" cy="200.0" r="1.5"/>
<circle class="pt s1" cx="542.0" cy="181.6" r="1.5"/>
<circle class="pt s1" cx="541.0" cy="129.4" r="1.5"/>
<circle class="pt s1" cx="505.3" cy="160.6" r="1.5"/>
<circle class="pt s1" cx="525.0" cy="207.7" r="1.5"/>
<circle class="pt s1" cx="532.4" cy="104.6" r="1.5"/>
<circle class="pt s1" cx="512.2" cy="126.9" r="1.5"/>
<circle class="pt s1" cx="522.8" cy="200.2" r="1.5"/>
<circle class="pt s1" cx="537.6" cy="192.6" r="1.5"/>
<circle class="pt s1" cx="535.6" cy="149.7" r="1.5"/>
<circle class="pt s1" cx="541.4" cy="121.2" r="1.5"/>
<circle class="pt s1" cx="520.3" cy="93.6" r="1.5"/>
<circle class="pt s1" cx="497.7" cy="90.4" r="1.5"/>
<circle class="pt s1" cx="449.3" cy="227.2" r="1.5"/>
<circle class="pt s1" cx="540.8" cy="157.8" r="1.5"/>
<circle class="pt s1" cx="532.1" cy="138.5" r="1.5"/>
<circle class="pt s1" cx="527.8" cy="115.2" r="1.5"/>
<circle class="pt s1" cx="532.1" cy="182.5" r="1.5"/>
<circle class="pt s1" cx="502.8" cy="120.4" r="1.5"/>
<circle class="pt s1" cx="547.1" cy="166.2" r="1.5"/>
<circle class="pt s1" cx="542.6" cy="180.7" r="1.5"/>
<circle class="pt s1" cx="546.6" cy="162.3" r="1.5"/>
<circle class="pt s1" cx="543.4" cy="178.6" r="1.5"/>
<circle class="pt s1" cx="524.1" cy="116.9" r="1.5"/>
<circle class="pt s1" cx="501.9" cy="97.6" r="1.5"/>
<circle class="pt s1" cx="544.2" cy="131.3" r="1.5"/>
<circle class="pt s1" cx="536.2" cy="193.5" r="1.5"/>
<circle class="pt s1" cx="538.7" cy="146.9" r="1.5"/>
<circle class="pt s1" cx="545.4" cy="144.9" r="1.5"/>
<circle class="pt s1" cx="526.0" cy="97.3" r="1.5"/>
<circle class="pt s1" cx="527.9" cy="103.4" r="1.5"/>
<circle class="pt s1" cx="525.7" cy="143.6" r="1.5"/>
<circle class="pt s1" cx="535.4" cy="198.9" r="1.5"/>
<circle class="pt s1" cx="540.1" cy="179.8" r="1.5"/>
<circle class="pt s1" cx="536.6" cy="159.0" r="1.5"/>
<circle class="pt s1" cx="533.6" cy="194.9" r="1.5"/>
<circle class="pt s1" cx="542.1" cy="134.3" r="1.5"/>
<circle class="pt s1" cx="497.7" cy="183.8" r="1.5"/>
<circle class="pt s1" cx="541.9" cy="122.2" r="1.5"/>
<circle class="pt s1" cx="515.0" cy="118.4" r="1.5"/>
<circle class="pt s1" cx="520.3" cy="117.6" r="1.5"/>
<circle class="pt s1" cx="519.4" cy="159.5" r="1.5"/>
<circle class="pt s1" cx="528.2" cy="99.5" r="1.5"/>
<circle class="pt s1" cx="527.8" cy="169.8" r="1.5"/>
<circle class="pt s1" cx="516.7" cy="218.6" r="1.5"/>
<circle class="pt s1" cx="536.5" cy="112.8" r="1.5"/>
<circle class="pt s1" cx="509.0" cy="87.1" r="1.5"/>
<circle class="pt s1" cx="531.7" cy="139.9" r="1.5"/>
<circle class="pt s1" cx="532.2" cy="183.2" r="1.5"/>
<circle class="pt s1" cx="543.6" cy="180.5" r="1.5"/>
<circle class="pt s1" cx="547.4" cy="144.4" r="1.5"/>
<circle class="pt s1" cx="528.7" cy="208.2" r="1.5"/>
<circle class="pt s1" cx="533.0" cy="134.7" r="1.5"/>
<circle class="pt s1" cx="507.2" cy="95.9" r="1.5"/>
<circle class="pt s1" cx="512.9" cy="184.1" r="1.5"/>
<circle class="pt s1" cx="521.1" cy="113.8" r="1.5"/>
<circle class="pt s1" cx="534.9" cy="183.6" r="1.5"/>
<circle class="pt s1" cx="493.9" cy="104.9" r="1.5"/>
<circle class="pt s1" cx="547.0" cy="166.5" r="1.5"/>
<circle class="pt s1" cx="529.2" cy="183.8" r="1.5"/>
<circle class="pt s1" cx="534.8" cy="189.6" r="1.5"/>
<circle class="pt s1" cx="543.7" cy="156.0" r="1.5"/>
<circle class="pt s1" cx="543.4" cy="153.8" r="1.5"/>
<circle class="pt s1" cx="524.4" cy="99.6" r="1.5"/>
<circle class="pt s1" cx="493.4" cy="158.4" r="1.5"/>
<circle class="pt s1" cx="524.7" cy="98.1" r="1.5"/>
<circle class="pt s1" cx="443.3" cy="224.0" r="1.5"/>
<circle class="pt s1" cx="516.3" cy="92.7" r="1.5"/>
<circle class="pt s1" cx="505.7" cy="205.2" r="1.5"/>
<circle class="pt s1" cx="528.4" cy="100.4" r="1.5"/>
<circle class="pt s1" cx="540.6" cy="120.9" r="1.5"/>
<circle class="pt s1" cx="543.6" cy="178.3" r="1.5"/>
<circle class="pt s1" cx="499.8" cy="224.8" r="1.5"/>
<circle class="pt s1" cx="511.4" cy="85.3" r="1.5"/>
<circle class="pt s1" cx="535.1" cy="108.6" r="1.5"/>
<circle class="pt s1" cx="537.1" cy="195.2" r="1.5"/>
<circle class="pt s1" cx="538.0" cy="115.2" r="1.5"/>
<circle class="pt s1" cx="545.2" cy="154.4" r="1.5"/>
<circle class="pt s1" cx="535.3" cy="121.0" r="1.5"/>
<circle class="pt s1" cx="541.1" cy="133.4" r="1.5"/>
<circle class="pt s1" cx="528.4" cy="208.0" r="1.5"/>
<circle class="pt s1" cx="543.7" cy="166.2" r="1.5"/>
<circle class="pt s1" cx="541.8" cy="122.8" r="1.5"/>
<circle class="pt s1" cx="543.6" cy="180.9" r="1.5"/>
<circle class="pt s1" cx="521.0" cy="132.2" r="1.5"/>
<circle class="pt s1" cx="515.7" cy="90.7" r="1.5"/>
<circle class="pt s1" cx="492.2" cy="234.2" r="1.5"/>
<circle class="pt s1" cx="534.2" cy="111.9" r="1.5"/>
<circle class="pt s1" cx="501.0" cy="99.3" r="1.5"/>
<circle class="pt s1" cx="547.1" cy="150.9" r="1.5"/>
<circle class="pt s1" cx="515.5" cy="86.8" r="1.5"/>
<circle class="pt s1" cx="546.4" cy="160.3" r="1.5"/>
<circle class="pt s1" cx="525.4" cy="211.4" r="1.5"/>
<circle class="pt s1" cx="528.1" cy="194.0" r="1.5"/>
<circle class="pt s1" cx="541.7" cy="182.7" r="1.5"/>
<circle class="pt s1" cx="543.4" cy="126.9" r="1.5"/>
<circle class="pt s1" cx="545.1" cy="166.2" r="1.5"/>
<circle class="pt s1" cx="544.9" cy="173.0" r="1.5"/>
<circle class="pt s1" cx="543.9" cy="178.6" r="1.5"/>
<circle class="pt s1" cx="535.1" cy="197.7" r="1.5"/>
<circle class="pt s1" cx="510.4" cy="222.5" r="1.5"/>
<circle class="pt s1" cx="527.2" cy="206.7" r="1.5"/>
<circle class="pt s1" cx="547.1" cy="141.7" r="1.5"/>
<circle class="pt s1" cx="526.8" cy="127.8" r="1.5"/>
<circle class="pt s1" cx="545.4" cy="170.2" r="1.5"/>
<circle class="pt s1" cx="485.2" cy="75.3" r="1.5"/>
<circle class="pt s1" cx="546.3" cy="167.6" r="1.5"/>
<circle class="pt s1" cx="514.5" cy="147.9" r="1.5"/>
<circle class="pt s1" cx="530.2" cy="104.2" r="1.5"/>
<circle class="pt s1" cx="533.0" cy="116.0" r="1.5"/>
<circle class="pt s1" cx="533.5" cy="200.7" r="1.5"/>
<circle class="pt s1" cx="545.6" cy="143.3" r="1.5"/>
<circle class="pt s1" cx="544.7" cy="138.8" r="1.5"/>
<circle class="pt s1" cx="517.6" cy="101.9" r="1.5"/>
<circle class="pt s1" cx="543.3" cy="127.0" r="1.5"/>
<circle class="pt s1" cx="533.6" cy="191.8" r="1.5"/>
<circle class="pt s1" cx="516.0" cy="207.2" r="1.5"/>
<circle class="pt s1" cx="513.4" cy="88.1" r="1.5"/>
<circle class="pt s1" cx="499.7" cy="76.5" r="1.5"/>
<circle class="pt s1" cx="545.6" cy="133.5" r="1.5"/>
<circle class="pt s1" cx="531.2" cy="126.9" r="1.5"/>
<circle class="pt s1" cx="537.8" cy="194.7" r="1.5"/>
<circle class="pt s1" cx="547.1" cy="151.8" r="1.5"/>
<circle class="pt s1" cx="546.3" cy="149.3" r="1.5"/>
<circle class="pt s1" cx="541.2" cy="149.1" r="1.5"/>
<circle class="pt s1" cx="523.4" cy="159.6" r="1.5"/>
<circle class="pt s1" cx="532.6" cy="164.3" r="1.5"/>
<circle class="pt s1" cx="507.3" cy="177.0" r="1.5"/>
<circle class="pt s1" cx="519.7" cy="187.8" r="1.5"/>
<circle class="pt s1" cx="534.9" cy="186.7" r="1.5"/>
<circle class="pt s1" cx="545.0" cy="174.1" r="1.5"/>
<circle class="pt s1" cx="520.5" cy="205.8" r="1.5"/>
<circle class="pt s1" cx="539.8" cy="168.5" r="1.5"/>
<circle class="pt s1" cx="544.2" cy="145.9" r="1.5"/>
<circle class="pt s1" cx="542.2" cy="179.1" r="1.5"/>
<circle class="pt s1" cx="516.6" cy="129.3" r="1.5"/>
<circle class="pt s1" cx="532.2" cy="118.1" r="1.5"/>
<circle class="pt s1" cx="541.0" cy="137.2" r="1.5"/>
<circle class="pt s1" cx="545.3" cy="154.8" r="1.5"/>
<circle class="pt s1" cx="536.9" cy="124.4" r="1.5"/>
<circle class="pt s1" cx="541.2" cy="156.1" r="1.5"/>
<circle class="pt s1" cx="528.6" cy="208.6" r="1.5"/>
<circle class="pt s1" cx="545.7" cy="155.3" r="1.5"/>
<circle class="pt s1" cx="535.4" cy="158.1" r="1.5"/>
<circle class="pt s1" cx="514.1" cy="116.8" r="1.5"/>
<circle class="pt s1" cx="510.7" cy="197.2" r="1.5"/>
<circle class="pt s1" cx="543.2" cy="160.9" r="1.5"/>
<circle class="pt s1" cx="531.4" cy="201.8" r="1.5"/>
<circle class="pt s1" cx="546.8" cy="152.9" r="1.5"/>
<circle class="pt s1" cx="525.1" cy="95.8" r="1.5"/>
<circle class="pt s1" cx="543.8" cy="172.0" r="1.5"/>
<circle class="pt s1" cx="511.7" cy="92.5" r="1.5"/>
<circle class="pt s1" cx="538.8" cy="127.7" r="1.5"/>
<circle class="pt s1" cx="530.9" cy="189.2" r="1.5"/>
<circle class="pt s1" cx="546.2" cy="141.6" r="1.5"/>
<circle class="pt s1" cx="538.1" cy="120.2" r="1.5"/>
<circle class="pt s1" cx="545.3" cy="175.4" r="1.5"/>
<circle class="pt s1" cx="503.9" cy="117.9" r="1.5"/>
<circle class="pt s1" cx="536.3" cy="125.1" r="1.5"/>
<circle class="pt s1" cx="454.5" cy="75.1" r="1.5"/>
<circle class="pt s1" cx="481.3" cy="224.7" r="1.5"/>
<circle class="pt s1" cx="516.9" cy="108.8" r="1.5"/>
<circle class="pt s1" cx="547.9" cy="153.5" r="1.5"/>
<circle class="pt s1" cx="501.4" cy="209.9" r="1.5"/>
<circle class="pt s1" cx="505.9" cy="108.7" r="1.5"/>
<circle class="pt s1" cx="543.7" cy="127.8" r="1.5"/>
<circle class="pt s1" cx="538.7" cy="155.0" r="1.5"/>
<circle class="pt s1" cx="524.8" cy="106.9" r="1.5"/>
<circle class="pt s1" cx="536.0" cy="166.8" r="1.5"/>
<circle class="pt s1" cx="539.0" cy="192.2" r="1.5"/>
<circle class="pt s1" cx="475.7" cy="76.6" r="1.5"/>
<circle class="pt s1" cx="535.5" cy="195.7" r="1.5"/>
<circle class="pt s1" cx="547.7" cy="147.1" r="1.5"/>
<circle class="pt s1" cx="472.9" cy="238.4" r="1.5"/>
<circle class="pt s1" cx="545.1" cy="169.6" r="1.5"/>
<circle class="pt s1" cx="539.5" cy="117.0" r="1.5"/>
<circle class="pt s1" cx="545.5" cy="143.0" r="1.5"/>
<circle class="pt s1" cx="475.4" cy="98.2" r="1.5"/>
<circle class="pt s1" cx="538.4" cy="143.7" r="1.5"/>
<circle class="pt s1" cx="541.1" cy="154.0" r="1.5"/>
<circle class="pt s1" cx="517.4" cy="95.2" r="1.5"/>
<circle class="pt s1" cx="514.0" cy="202.1" r="1.5"/>
<circle class="pt s1" cx="537.0" cy="121.4" r="1.5"/>
<circle class="pt s1" cx="542.1" cy="185.4" r="1.5"/>
<circle class="pt s1" cx="533.2" cy="105.6" r="1.5"/>
<circle class="pt s1" cx="539.2" cy="173.4" r="1.5"/>
<circle class="pt s1" cx="544.5" cy="145.8" r="1.5"/>
<circle class="pt s1" cx="515.2" cy="220.8" r="1.5"/>
<circle class="pt s1" cx="528.3" cy="105.5" r="1.5"/>
<circle class="pt s1" cx="540.0" cy="183.4" r="1.5"/>
<circle class="pt s1" cx="491.1" cy="228.1" r="1.5"/>
<circle class="pt s1" cx="535.9" cy="151.3" r="1.5"/>
<circle class="pt s1" cx="539.3" cy="142.3" r="1.5"/>
<circle class="pt s1" cx="539.7" cy="166.3" r="1.5"/>
<circle class="pt s1" cx="502.9" cy="127.7" r="1.5"/>
<circle class="pt s1" cx="543.9" cy="127.8" r="1.5"/>
<circle class="pt s1" cx="545.4" cy="138.9" r="1.5"/>
<circle class="pt s1" cx="537.2" cy="192.6" r="1.5"/>
<circle class="pt s1" cx="505.5" cy="152.0" r="1.5"/>
<circle class="pt s1" cx="533.1" cy="107.2" r="1.5"/>
<circle class="pt s1" cx="538.9" cy="140.9" r="1.5"/>
<circle class="pt s1" cx="532.5" cy="198.5" r="1.5"/>
<circle class="pt s1" cx="543.8" cy="155.5" r="1.5"/>
<circle class="pt s1" cx="516.4" cy="110.7" r="1.5"/>
<circle class="pt s1" cx="540.0" cy="139.8" r="1.5"/>
<circle class="pt s1" cx="506.5" cy="202.2" r="1.5"/>
<circle class="pt s1" cx="510.2" cy="84.8" r="1.5"/>
<circle class="pt s1" cx="538.8" cy="160.8" r="1.5"/>
<circle class="pt s1" cx="520.1" cy="204.2" r="1.5"/>
<circle class="pt s1" cx="528.0" cy="207.7" r="1.5"/>
<circle class="pt s1" cx="450.6" cy="199.4" r="1.5"/>
<circle class="pt s1" cx="493.1" cy="225.6" r="1.5"/>
<circle class="pt s1" cx="526.5" cy="110.7" r="1.5"/>
<circle class="pt s1" cx="538.4" cy="177.1" r="1.5"/>
<circle class="pt s1" cx="509.4" cy="104.4" r="1.5"/>
<circle class="pt s1" cx="528.3" cy="99.7" r="1.5"/>
<circle class="pt s1" cx="534.8" cy="110.3" r="1.5"/>
<circle class="pt s1" cx="530.2" cy="146.1" r="1.5"/>
<circle class="pt s1" cx="526.8" cy="178.4" r="1.5"/>
<circle class="pt s1" cx="525.5" cy="132.5" r="1.5"/>
<circle class="pt s1" cx="472.2" cy="172.8" r="1.5"/>
<circle class="pt s1" cx="544.9" cy="152.7" r="1.5"/>
<circle class="pt s1" cx="494.1" cy="224.3" r="1.5"/>
<circle class="pt s1" cx="502.4" cy="114.6" r="1.5"/>
<circle class="pt s1" cx="486.0" cy="110.7" r="1.5"/>
<circle class="pt s1" cx="508.4" cy="214.5" r="1.5"/>
<circle class="pt s1" cx="528.5" cy="123.4" r="1.5"/>
<circle class="pt s1" cx="538.9" cy="132.2" r="1.5"/>
<circle class="pt s1" cx="534.0" cy="108.8" r="1.5"/>
<circle class="pt s1" cx="543.4" cy="128.1" r="1.5"/>
<circle class="pt s1" cx="533.4" cy="187.3" r="1.5"/>
<circle class="pt s1" cx="520.9" cy="94.4" r="1.5"/>
<circle class="pt s1" cx="543.3" cy="159.9" r="1.5"/>
<circle class="pt s1" cx="530.0" cy="120.4" r="1.5"/>
<circle class="pt s1" cx="546.9" cy="143.4" r="1.5"/>
<circle class="pt s1" cx="542.3" cy="137.6" r="1.5"/>
<circle class="pt s1" cx="515.1" cy="171.6" r="1.5"/>
<circle class="pt s1" cx="544.8" cy="134.7" r="1.5"/>
<circle class="pt s1" cx="511.0" cy="144.1" r="1.5"/>
<circle class="pt s1" cx="542.3" cy="132.8" r="1.5"/>
<circle class="pt s1" cx="520.1" cy="96.1" r="1.5"/>
<circle class="pt s1" cx="531.5" cy="133.2" r="1.5"/>
<circle class="pt s1" cx="493.7" cy="79.0" r="1.5"/>
<circle class="pt s1" cx="529.2" cy="123.7" r="1.5"/>
<circle class="pt s1" cx="522.6" cy="193.8" r="1.5"/>
<circle class="pt s1" cx="530.7" cy="176.4" r="1.5"/>
<circle class="pt s1" cx="518.0" cy="213.8" r="1.5"/>
<circle class="pt s1" cx="537.3" cy="112.9" r="1.5"/>
<circle class="pt s1" cx="534.2" cy="129.6" r="1.5"/>
<circle class="pt s1" cx="539.9" cy="117.3" r="1.5"/>
<circle class="pt s1" cx="509.2" cy="125.2" r="1.5"/>
<circle class="pt s1" cx="543.4" cy="140.4" r="1.5"/>
<circle class="pt s1" cx="493.4" cy="181.8" r="1.5"/>
<circle class="pt s1" cx="535.6" cy="131.4" r="1.5"/>
<circle class="pt s1" cx="528.2" cy="109.5" r="1.5"/>
<circle class="pt s1" cx="546.8" cy="141.7" r="1.5"/>
<circle class="pt s1" cx="543.4" cy="181.8" r="1.5"/>
<circle class="pt s1" cx="538.9" cy="192.7" r="1.5"/>
<circle class="pt s1" cx="539.4" cy="170.7" r="1.5"/>
<circle class="pt s1" cx="536.3" cy="185.9" r="1.5"/>
<circle class="pt s1" cx="527.6" cy="143.1" r="1.5"/>
<circle class="pt s1" cx="515.8" cy="123.9" r="1.5"/>
<circle class="pt s1" cx="540.3" cy="171.5" r="1.5"/>
<circle class="pt s1" cx="469.6" cy="119.8" r="1.5"/>
<circle class="pt s1" cx="544.6" cy="129.8" r="1.5"/>
<circle class="pt s1" cx="543.9" cy="134.7" r="1.5"/>
<circle class="pt s1" cx="480.3" cy="203.2" r="1.5"/>
<circle class="pt s1" cx="501.6" cy="228.3" r="1.5"/>
<circle class="pt s1" cx="531.0" cy="189.9" r="1.5"/>
<circle class="pt s1" cx="537.8" cy="191.7" r="1.5"/>
<circle class="pt s1" cx="523.4" cy="98.6" r="1.5"/>
<circle class="pt s1" cx="542.3" cy="131.2" r="1.5"/>
<circle class="pt s1" cx="538.2" cy="114.2" r="1.5"/>
<circle class="pt s1" cx="502.1" cy="93.7" r="1.5"/>
<circle class="pt s1" cx="510.0" cy="104.3" r="1.5"/>
<circle class="pt s1" cx="543.0" cy="130.9" r="1.5"/>
<circle class="pt s1" cx="429.3" cy="233.6" r="1.5"/>
<circle class="pt s1" cx="466.4" cy="141.5" r="1.5"/>
<circle class="pt s1" cx="477.7" cy="161.1" r="1.5"/>
<circle class="pt s1" cx="541.2" cy="174.0" r="1.5"/>
<circle class="pt s1" cx="541.3" cy="187.3" r="1.5"/>
<circle class="pt s1" cx="503.5" cy="88.0" r="1.5"/>
<circle class="pt s1" cx="519.2" cy="157.5" r="1.5"/>
<circle class="pt s1" cx="515.6" cy="128.2" r="1.5"/>
<circle class="pt s1" cx="448.4" cy="208.4" r="1.5"/>
<circle class="pt s1" cx="527.8" cy="166.3" r="1.5"/>
<circle class="pt s1" cx="521.8" cy="110.5" r="1.5"/>
<circle class="pt s1" cx="531.3" cy="119.3" r="1.5"/>
<circle class="pt s1" cx="476.8" cy="158.7" r="1.5"/>
<circle class="pt s1" cx="515.2" cy="130.4" r="1.5"/>
<circle class="pt s1" cx="526.3" cy="97.0" r="1.5"/>
<circle class="pt s1" cx="544.3" cy="135.7" r="1.5"/>
<circle class="pt s1" cx="546.4" cy="161.0" r="1.5"/>
<circle class="pt s1" cx="518.2" cy="98.8" r="1.5"/>
<circle class="pt s1" cx="523.8" cy="100.8" r="1.5"/>
<circle class="pt s1" cx="533.6" cy="193.7" r="1.5"/>
<circle class="pt s1" cx="526.7" cy="104.8" r="1.5"/>
<circle class="pt s1" cx="542.1" cy="125.4" r="1.5"/>
<circle class="pt s1" cx="519.8" cy="101.5" r="1.5"/>
<circle class="pt s1" cx="535.2" cy="142.3" r="1.5"/>
<circle class="pt s1" cx="544.3" cy="167.6" r="1.5"/>
<circle class="pt s1" cx="509.4" cy="105.9" r="1.5"/>
<circle class="pt s1" cx="519.0" cy="93.3" r="1.5"/>
<circle class="pt s1" cx="527.8" cy="131.6" r="1.5"/>
<circle class="pt s1" cx="536.1" cy="110.3" r="1.5"/>
<circle class="pt s1" cx="452.3" cy="127.8" r="1.5"/>
<circle class="pt s1" cx="516.2" cy="105.3" r="1.5"/>
<circle class="pt s1" cx="532.1" cy="125.5" r="1.5"/>
<circle class="pt s1" cx="542.7" cy="183.4" r="1.5"/>
<circle class="pt s1" cx="539.5" cy="188.2" r="1.5"/>
<circle class="pt s1" cx="511.4" cy="221.8" r="1.5"/>
<circle class="pt s1" cx="485.5" cy="90.1" r="1.5"/>
<circle class="pt s1" cx="536.4" cy="120.5" r="1.5"/>
<circle class="pt s1" cx="536.1" cy="171.6" r="1.5"/>
<circle class="pt s1" cx="543.3" cy="179.1" r="1.5"/>
<circle class="pt s1" cx="546.9" cy="140.2" r="1.5"/>
<circle class="pt s1" cx="515.4" cy="160.7" r="1.5"/>
<circle class="pt s1" cx="500.4" cy="90.4" r="1.5"/>
<circle class="pt s1" cx="524.0" cy="97.6" r="1.5"/>
<circle class="pt s1" cx="524.6" cy="209.8" r="1.5"/>
<circle class="pt s1" cx="537.8" cy="118.3" r="1.5"/>
<circle class="pt s1" cx="523.1" cy="132.6" r="1.5"/>
<circle class="pt s1" cx="533.9" cy="190.1" r="1.5"/>
<circle class="pt s1" cx="509.5" cy="225.3" r="1.5"/>
<circle class="pt s1" cx="496.3" cy="93.0" r="1.5"/>
<circle class="pt s1" cx="524.0" cy="118.7" r="1.5"/>
<circle class="pt s1" cx="543.6" cy="159.0" r="1.5"/>
<circle class="pt s1" cx="523.3" cy="189.1" r="1.5"/>
<circle class="pt s1" cx="540.9" cy="152.6" r="1.5"/>
<circle class="pt s1" cx="505.5" cy="79.5" r="1.5"/>
<circle class="pt s1" cx="518.7" cy="211.0" r="1.5"/>
<circle class="pt s1" cx="540.2" cy="175.6" r="1.5"/>
<circle class="pt s1" cx="547.5" cy="146.4" r="1.5"/>
<circle class="pt s1" cx="537.4" cy="116.7" r="1.5"/>
<circle class="pt s1" cx="543.8" cy="127.4" r="1.5"/>
<circle class="pt s1" cx="547.1" cy="143.8" r="1.5"/>
<circle class="pt s1" cx="529.8" cy="102.9" r="1.5"/>
<circle class="pt s1" cx="523.7" cy="200.9" r="1.5"/>
<circle class="pt s1" cx="526.8" cy="151.4" r="1.5"/>
<circle class="pt s1" cx="547.2" cy="155.2" r="1.5"/>
<circle class="pt s1" cx="486.7" cy="72.0" r="1.5"/>
<circle class="pt s1" cx="544.8" cy="135.0" r="1.5"/>
<ellipse class="line s2" cx="548.0" cy="154.0" rx="1.2" ry="90.8" fill="none"/>
<circle class="dot s2" cx="526.8" cy="154.0" r="4.5"><title>Monte Carlo mean, 4.89 m inside the arc</title></circle>
<circle class="dot s1" cx="548.0" cy="154.0" r="3"><title>the point without noise, 20 m ahead</title></circle>
</svg>
<!-- /generated:fig4-2-chart -->
<figcaption><b>Figure 4.2.</b> 600 Monte Carlo samples of a point 20 m ahead, in the sensor frame, for 10° (left) and 30° (right) of rotation uncertainty per axis. The samples lie on the dotted arc of radius 20 m. Orange: the first-order 2σ ellipse, a thin bar, and the Monte Carlo mean. Code: <code>labs/ch04/cov.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig4-2-table -->
| Rotation σ | across the ray, first order (m) | across, Monte Carlo (m) | along the ray, first order (cm) | along, Monte Carlo (cm) | mean shift, closed form (cm) | mean shift, Monte Carlo (cm) | covariance difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1° | 0.349 | 0.349 | 1 | 1.17 | 0.609 | 0.609 | 0.24 % |
| 10° | 3.49 | 3.41 | 1 | 59.3 | 60.2 | 59.8 | 5.1 % |
| 30° | 10.5 | 8.71 | 1 | 449 | 490 | 489 | 33 % |
<!-- /generated:fig4-2-table -->

At 1° the first-order covariance is within 0.24 % of the Monte Carlo one (check P1). Even there, the spread along the ray is 17 % larger than first order says, because a rotation moves a point along an arc and every arc bends inwards.

The bending has a closed form, and it is the second check. For a rotation vector with isotropic Gaussian noise of standard deviation $\sigma$ per axis,

$$\mathbb E[\exp(\boldsymbol\phi)] = c\,I,\qquad c = \frac{1 + 2(1-\sigma^2)\,e^{-\sigma^2/2}}{3},$$

so the mean of the point sits at $c$ times its range. At 30° that is 4.90 m short of 20 m; the Monte Carlo mean is 4.89 m short (check P2 holds within 1.2 standard errors at all three levels). First-order propagation keeps the mean where it was at every level of uncertainty. Chapter 24 reports covariances with every estimate, and this is where they stop meaning what they appear to.

## Lab: wrong frames in a real map

The lab `labs/ch04/extrinsic.py` builds the 20 sweeps of Chapter 1's check S3 six ways. V0 is correct. V1 to V5 each contain one of the errors from the sections above:

| | What is wrong | Where it comes from |
|---|---|---|
| V1 | the rotation of $T_{BL}$ left out | a calibration file with only a translation, or a default identity |
| V2 | the calibration quaternion read scalar-first | an Eigen-style constructor fed TUM-ordered numbers |
| V3 | $T_{LB}$ used as $T_{BL}$ | the direction of a calibration not stated |
| V4 | the trajectory's quaternions read scalar-first | the same as V2, for the poses |
| V5 | the trajectory's quaternions taken as JPL | code from a JPL-convention filter |

Three checks were written before the run. V0 had to reproduce Chapter 1's pooled median of 2.1086 cm over 439,962 returns at 2 to 10 m, and it did to the last digit. That is a consistency check, the same code twice. The independent check is closed-form: for a return at $(x, y, z)$ in the sensor frame, V1 moves it by exactly $2\sqrt{x^2+y^2}$, V2 by $2\sqrt{y^2+z^2}$, and V3 by 0.248 m. All 439,962 returns met these within $6\times10^{-14}$ m. A yaw error of 180° applied on top of V0 reproduced V1 to $3\times10^{-14}$ m.

<figure class="plate">
<img src="../assets/ch04/frames.webp" alt="Six top-down maps of the same 20 sweeps over the survey of Keble College. The correct map is light blue along every wall. The maps with the extrinsic rotation left out, the quaternion read scalar-first, and the trajectory quaternions misread are covered in orange where no surface exists, with dark blue rosettes around each sensor position. The map with the inverted extrinsic has the right walls but dark ground." loading="lazy">
<figcaption><b>Figure 4.3.</b> The 20 sweeps, seen from above over the survey (pale grey), for each variant. Colour: distance to the nearest survey point, light blue at 0 to dark blue at 20 cm and beyond; orange, no survey point within 2 m. 400,000 returns per panel. Code: <code>labs/ch04/extrinsic.py</code>, <code>figure.py</code>.</figcaption>
</figure>

Figure 4.3 shows three kinds of failure. V1, V2 and V4 throw a quarter to a half of the returns more than 2 m from any surveyed surface. Around each sensor position a dark rosette remains: nearby returns still land within 2 m of a surface, but more than 20 cm from it. V5 looks better than it is. Its median of 42 cm hides that each pose is rotated backwards, and only 19 % of its returns are within 10 cm of a surface.

V3 is the dangerous one. Its walls are light blue, its median is 23 cm, and it has no more returns beyond 2 m than the correct map (0.14 % against 0.13 %). A reader who checks a façade sees nothing wrong. The ground, 24.8 cm too low, is where the error is.

A smaller error is harder still. Figure 4.4 rotates the extrinsic by a yaw error from 0.1° to 180° and compares two numbers: how far the median return moved, and how far it ended up from the survey.

<figure class="plate">
<!-- generated:fig4-4-chart -->
<svg class="chart" viewBox="0 0 640 320" role="img" aria-labelledby="f44t f44d">
<title id="f44t">Median displacement and median distance to the survey against an extrinsic yaw error</title>
<desc id="f44d">Both axes logarithmic. The displacement of the median return grows in proportion to the error, from 0.7 cm at 0.1 degrees to 8.1 m at 180 degrees. The median distance to the survey stays at the correct map's 2.1 cm up to about 0.25 degrees, reaches 2.7 cm at 1 degree and only 72 cm at 180 degrees. Values in the table below.</desc>
<line class="grid" x1="56" x2="470" y1="230.0" y2="230.0"/><text class="tick" x="48" y="234.0" text-anchor="end">1</text>
<line class="grid" x1="56" x2="470" y1="160.0" y2="160.0"/><text class="tick" x="48" y="164.0" text-anchor="end">10</text>
<line class="grid" x1="56" x2="470" y1="90.0" y2="90.0"/><text class="tick" x="48" y="94.0" text-anchor="end">100</text>
<line class="grid" x1="56" x2="470" y1="20.0" y2="20.0"/><text class="tick" x="48" y="24.0" text-anchor="end">1,000</text>
<text class="tick" x="48" y="14" text-anchor="end">cm</text>
<text class="tick" x="74.1" y="290" text-anchor="middle">0.1°</text>
<text class="tick" x="190.6" y="290" text-anchor="middle">1°</text>
<text class="tick" x="307.1" y="290" text-anchor="middle">10°</text>
<text class="tick" x="423.6" y="290" text-anchor="middle">100°</text>
<text class="tick" x="263.0" y="312" text-anchor="middle">yaw error of the extrinsic</text>
<line class="ref" x1="56" x2="470" y1="207.3" y2="207.3"/>
<polyline class="line s2" points="74.1,240.4 120.4,212.5 155.5,191.5 190.6,170.4 225.7,149.3 272.0,121.5 307.1,100.4 342.2,79.5 383.2,55.5 418.3,36.8 453.4,26.2"/>
<circle class="dot s2" cx="74.1" cy="240.4" r="4"><title>0.1°, displacement: 0.711 cm</title></circle>
<circle class="dot s2" cx="120.4" cy="212.5" r="4"><title>0.25°, displacement: 1.78 cm</title></circle>
<circle class="dot s2" cx="155.5" cy="191.5" r="4"><title>0.5°, displacement: 3.55 cm</title></circle>
<circle class="dot s2" cx="190.6" cy="170.4" r="4"><title>1°, displacement: 7.11 cm</title></circle>
<circle class="dot s2" cx="225.7" cy="149.3" r="4"><title>2°, displacement: 14.2 cm</title></circle>
<circle class="dot s2" cx="272.0" cy="121.5" r="4"><title>5°, displacement: 35.5 cm</title></circle>
<circle class="dot s2" cx="307.1" cy="100.4" r="4"><title>10°, displacement: 71 cm</title></circle>
<circle class="dot s2" cx="342.2" cy="79.5" r="4"><title>20°, displacement: 141 cm</title></circle>
<circle class="dot s2" cx="383.2" cy="55.5" r="4"><title>45°, displacement: 312 cm</title></circle>
<circle class="dot s2" cx="418.3" cy="36.8" r="4"><title>90°, displacement: 576 cm</title></circle>
<circle class="dot s2" cx="453.4" cy="26.2" r="4"><title>180°, displacement: 814 cm</title></circle>
<polyline class="line s1" points="74.1,207.4 120.4,206.6 155.5,204.2 190.6,199.6 225.7,193.6 272.0,180.6 307.1,166.0 342.2,148.3 383.2,125.8 418.3,107.4 453.4,99.9"/>
<circle class="dot s1" cx="74.1" cy="207.4" r="4"><title>0.1°, distance to survey: 2.1 cm</title></circle>
<circle class="dot s1" cx="120.4" cy="206.6" r="4"><title>0.25°, distance to survey: 2.16 cm</title></circle>
<circle class="dot s1" cx="155.5" cy="204.2" r="4"><title>0.5°, distance to survey: 2.34 cm</title></circle>
<circle class="dot s1" cx="190.6" cy="199.6" r="4"><title>1°, distance to survey: 2.72 cm</title></circle>
<circle class="dot s1" cx="225.7" cy="193.6" r="4"><title>2°, distance to survey: 3.31 cm</title></circle>
<circle class="dot s1" cx="272.0" cy="180.6" r="4"><title>5°, distance to survey: 5.08 cm</title></circle>
<circle class="dot s1" cx="307.1" cy="166.0" r="4"><title>10°, distance to survey: 8.2 cm</title></circle>
<circle class="dot s1" cx="342.2" cy="148.3" r="4"><title>20°, distance to survey: 14.7 cm</title></circle>
<circle class="dot s1" cx="383.2" cy="125.8" r="4"><title>45°, distance to survey: 30.8 cm</title></circle>
<circle class="dot s1" cx="418.3" cy="107.4" r="4"><title>90°, distance to survey: 56.4 cm</title></circle>
<circle class="dot s1" cx="453.4" cy="99.9" r="4"><title>180°, distance to survey: 72.1 cm</title></circle>
<line class="line s2" x1="478" x2="492" y1="26.2" y2="26.2"/><text class="lab" x="498" y="30.2">displacement</text>
<line class="line s1" x1="478" x2="492" y1="99.9" y2="99.9"/><text class="lab" x="498" y="103.9">distance to survey</text>
<line class="ref" x1="478" x2="492" y1="207.3" y2="207.3"/><text class="lab" x="498" y="211.3">correct map</text>
</svg>
<!-- /generated:fig4-4-chart -->
<figcaption><b>Figure 4.4.</b> Median displacement of the 2–10 m returns (orange) and their median distance to the survey (blue), against a yaw error added to the extrinsic. Dashed: the correct map, 2.1 cm. Code: <code>labs/ch04/extrinsic.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig4-4-table -->
| Yaw error | median displacement (cm) | median distance to survey (cm) | within 10 cm | beyond 2 m |
|---:|---:|---:|---:|---:|
| 0.1° | 0.711 | 2.1 | 93.6 % | 0.13 % |
| 0.25° | 1.78 | 2.16 | 93.5 % | 0.13 % |
| 0.5° | 3.55 | 2.34 | 93.2 % | 0.14 % |
| 1° | 7.11 | 2.72 | 90.3 % | 0.14 % |
| 2° | 14.2 | 3.31 | 80.8 % | 0.14 % |
| 5° | 35.5 | 5.08 | 66.7 % | 0.14 % |
| 10° | 71 | 8.2 | 55.2 % | 0.13 % |
| 20° | 141 | 14.7 | 38.7 % | 1.38 % |
| 45° | 312 | 30.8 | 20.4 % | 8.07 % |
| 90° | 576 | 56.4 | 11.3 % | 18.13 % |
| 180° | 814 | 72.1 | 7.8 % | 23.87 % |
<!-- /generated:fig4-4-table -->

The displacement is exactly $2\rho\sin(\theta/2)$ at the median horizontal range $\rho = 4.07$ m, by construction. The distance to the survey is another matter. Up to 0.25° it does not move, as the answerability calculation in the lab's docstring predicted: at 4 m a quarter of a degree shifts a return by 1.8 cm, less than the map's own 2.1 cm. At 1° the median has risen by only 0.6 cm for a displacement of 7.1 cm, because a return pushed along a wall stays close to the wall. Distance to a reference surface measures error across surfaces, not along them, and every check in this course that uses it inherits the blind spot.

## Run it yourself

The extrinsic lab needs Chapter 1's run directory and reads the raw sweeps and the full survey, about 6 GB from disk. It took about 3 minutes with all cores of the course's compute server in use. The other labs take under half a minute.

```bash
python -m pytest tests/test_ch04.py
SPIRES_ROOT=<dataset root> python -W error -m labs.ch04.extrinsic runs/ch01 runs/ch04/extrinsic --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch04.extrinsic runs/ch01 runs/ch04/extrinsic
SPIRES_ROOT=<dataset root> python -W error -m labs.ch04.interp runs/ch04/interp
python -W error -m labs.ch04.cov runs/ch04/cov
python -m labs.ch04.figure runs/ch04/extrinsic/full runs/ch04/frames.webp
python labs/ch04/chart.py runs/ch04
```

`extrinsic` and `cov` end with `"PASS": true`, `interp` with `"PASS": false`, the I1 failure above. Published outputs are in `results/ch04/`. Values to compare:

| File and key | Value |
|---|---|
| `extrinsic/full/extrinsic.json`, `variants.V1.median_all_m` | 0.72116 |
| `extrinsic/full/extrinsic.json`, `variants.V3.median_all_m` | 0.22957 |
| `interp/interp.json`, `I1.rot` | 1.5155 |
| `cov/cov.json`, `rows[2].mean_shift_m` | 4.8931 |

## Exercises

1. **Read a calibration.** What rotation is $(0, 0, 1, 0)$ when stored $(x, y, z, w)$, and what when stored $(w, x, y, z)$? Write both matrices.
   *Answer: a half turn about $z$, $\operatorname{diag}(-1, -1, 1)$; a half turn about $y$, $\operatorname{diag}(-1, 1, -1)$*
2. **One return by hand.** The body is at $\mathbf t_{WB} = (1, 2, 0)$, turned 90° about $z$. A return is at $\mathbf p^L = (1, 0, 0)$. Where is it in $W$?
   *Answer: $T_{BL}\mathbf p^L = (-1, 0, 0.124)$; rotating by 90° about $z$ gives $(0, -1, 0.124)$; adding $\mathbf t_{WB}$ gives $(1, 1, 0.124)$*
3. **Why 0.248 m.** Show that V3 moves every return by the same vector in the body frame, and find it.
   *Answer: $T_{BL}^{-1}$ has the same rotation and translation $(0, 0, -0.124)$, so $T_{BL}^{-1}\mathbf p - T_{BL}\mathbf p = (0, 0, -0.248)$ for every $\mathbf p$*
4. **The logarithm at a half turn.** Evaluate $\frac{\theta}{2\sin\theta}(R - R^\top)$ for $R = \operatorname{diag}(-1, -1, 1)$. What goes wrong, and which part of $R$ still carries the axis?
   *Answer: $R - R^\top = 0$ and $\sin\theta = 0$, so the formula is 0/0. The symmetric part $\tfrac12(R + R^\top) + I = 2\,\mathbf a\mathbf a^\top$ gives $\mathbf a = (0, 0, \pm1)$; at exactly $\pi$ both signs are the same rotation*
5. **A midpoint estimate.** A walker accelerates at 2 m/s² across a 0.1 s gap. What midpoint position error does linear interpolation make? Compare with the measured median at 0.1 s spacing.
   *Answer: $a\Delta t^2/8 = 2 \times 0.01/8 = 2.5$ mm. The measured median is 0.77 mm, so the typical acceleration in the gaps is nearer 0.6 m/s²*
6. **Far points.** With 1° of rotation uncertainty per axis, what are the across-ray standard deviation and the shift of the mean for a point 40 m away?
   *Answer: $40 \times 0.01745 = 0.70$ m across. $1 - c \approx \sigma^2 = 3.05\times10^{-4}$ for small $\sigma$, so the mean moves 1.2 cm towards the sensor*
7. **Harmless and harmful.** Show that taking the calibration quaternion as JPL changes nothing, while taking the trajectory's as JPL does (V5).
   *Answer: the JPL matrix for the same numbers is the transpose of the Hamilton one. $R_z(\pi)^\top = R_z(\pi)$, so the extrinsic is unchanged. A general rotation is not symmetric*
8. **The smallest visible error.** From the table under Figure 4.4, at which yaw error does the median distance to the survey first rise by more than 10 %? What displacement does that correspond to?
   *Answer: 0.5°, where it rises from 2.11 to 2.34 cm; the median return has moved 3.6 cm*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Shoemake, K. (1985). Animating rotation with quaternion curves. *ACM SIGGRAPH Computer Graphics* 19(3), 245–254. Slerp. [I]
- Shepperd, S. W. (1978). Quaternion from rotation matrix. *Journal of Guidance and Control* 1(3), 223–224. [I]
- Trawny, N. and Roumeliotis, S. I. (2005). Indirect Kalman filter for 3D attitude estimation. Technical report 2005-002, University of Minnesota. The JPL convention. [P]
- Solà, J. (2017). Quaternion kinematics for the error-state Kalman filter. arXiv:1711.02508. Hamilton and JPL side by side. [P]
- Solà, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state estimation in robotics. arXiv:1812.01537. [I]
- Barfoot, T. D. (2017). *State Estimation for Robotics*. Cambridge University Press. [I]
- Barfoot, T. D. and Furgale, P. T. (2014). Associating uncertainty with three-dimensional poses for use in estimation problems. *IEEE Transactions on Robotics* 30(3), 679–693. First-order propagation on SE(3) and its limits. [P]
- Furgale, P., Barfoot, T. D. and Sibley, G. (2012). Continuous-time batch estimation using temporal basis functions. *IEEE International Conference on Robotics and Automation*, 2088–2095. [P]

## State of this chapter

| Item | Status |
|---|---|
| 4.1–4.4 rotations, conventions, SE(3), Lie groups | written; `recon3d/se3.py` with 12 property tests against SciPy |
| 4.5 interpolation | written, I2 passes, **I1 fails**, cause measured (midpoint slopes 2.19 and 1.80); continuous-time trajectories described, not implemented |
| 4.6 frame graphs | written |
| 4.7 uncertainty | written, P1 and P2 pass |
| Lab, wrong frames | run, K0–K2 pass |
| Exercises | answers checked by hand or read from the runs |
| Re-run from a clean clone of commit `0650649` | all four result files byte-identical; 35 tests pass |
