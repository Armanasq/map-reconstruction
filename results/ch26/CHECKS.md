# Chapter 26: run records

The hands-on page computes its numbers from the raw IMU file of Keble College 04 and from 42 turns between two visits, `revisits.csv`. `labs/ch26/revisits.py` measures those turns from the LiDAR sweeps with the registration of Chapter 27. Until 23 December 2026 the page ran these lines itself. Exercises 6, 7 and 10 also rest on `labs/ch26/heading_changes.py` and `labs/ch26/heading_jitter.py`, which run the page's own cells.

- `tests/test_estimate.py`: the corridor against its solution by hand, the filter against the graph, a free direction is refused, a bias is learned from a position, each kind of measurement against its own expected sum of squares. All pass
- The formula for the heading rate agrees with the rotations of the reference trajectory to 0.007 degrees over the whole walk
- N1, noise model, squared errors of 679 headings with their full covariance: **failed**, 4,254 where 679 +- 37 is expected. Without the two largest squares about 3,400. Correlation of successive changes -0.33. Cause below
- Cause of the change over one second (`labs/ch26/heading_jitter.py`, `heading_jitter.json`): 0.245 degrees on the page, 0.200 with the up direction of the reference, 0.143 compared at the poses of the reference, 0.020 with both. The noise of the gyroscope itself is 0.013 degrees over a second. A clock offset between the two is refuted, the best one is 0 ms
- By hand, a straight line between poses 50 ms apart misses 0.147 degrees (RMS) at the rig's angular acceleration of 466 degrees/s^2. 0.138 was removed, the limit was 20 %: passes
- Compared at the poses the sum of 679 squares is 1,467, still **failed**, and 533 without the five largest, which are the seconds 402 to 407 where the rig is tipped over
- The first run of `heading_jitter` failed its comparison with `heading_changes.json`, because it read the headings at other moments than the page and kept the constant drift. Its docstring has the numbers
- Whole curve inside the band of two standard deviations: happens in 36 % of 2,000 simulated walks of the model, so it is no test of the band
- Signs: a gyroscope without bias gives 42 equal signs in 4.3 % of 4,000 simulated walks. The measured rate is 3.6 standard deviations of such walks and is reached by 4 of 4,000
- Noise levels: pairs (step, revisit) from (0.02, 0.49) to (0.10, 0.16) degrees all give a total of 41.0. Tested by kind, (0.02, 0.49) is refuted, (0.05, 0.27) and (0.10, 0.16) are not
- Three-axis bias: expected to explain an unsteady drift, no better than one axis (40.6 against 41.2). The drift came from the first definition of the heading and disappeared with the present one
- Not blind: 0.16 degrees was set after the errors of the revisits had been compared with the reference once, 0.1 degrees was known to fit a run with 83 revisits
- Executed again on 23 December 2026 after changes to the registration of Chapter 27: all numbers unchanged. The gate of Chapter 27, in its new form, passes all 42 revisits
- `revisits.py`: a real sweep against itself turned by 40 degrees gives 40.00 (K1), all 42 registrations pass the gate of Chapter 27 with an overlap of at least 95 % and a residual of at most 10.4 cm (K2), the turns agree with the reference trajectory to 0.16 degrees RMS, at most 0.37 (K3, limit 0.5). All pass. The page printed the same numbers from the stored turns as before
- The pairs of places are Chapter 30's

## Corrected statements (23 December 2026, after an outside review)
- The page had called the band too wide because the error never leaves it
- It had taken a total of 41.2 against 41 as a test of two noise levels
- It had treated 42 overlapping intervals as independent
- "Residuals four times too large" was the sum of their squares. The residuals are about twice as large
- The errors from second to second were called the gyroscope's. They come from the up direction and from reading the reference between its poses
- "Turns 12 degrees too far": the heading drifts by up to 13 degrees to the left, in a walk that turns by -310 degrees
- The pairs of places are not from the LiDAR alone. The submaps of Chapter 30 are put together with the LiDAR-inertial trajectory
- "The error is inside the band in 100 % of the seconds" was rounded. It is outside in 3 of 680 seconds (199, 404 and 405 s). Of the simulated walks, zeroed like the real one, 54 % have at most 3 seconds outside. The 36 % above are walks with none outside
- "14 degrees within one second" for the compass direction of the x axis and "46 degrees within a second" while the rig is tipped over could not be reproduced (1.1 degrees against the reference, at most 28 degrees of net turn). Both are removed
- The solver does not refuse four relative measurements without a fixed point: `np.linalg.inv` returns wrong positions. It raises an error only without the tape measurement as well
