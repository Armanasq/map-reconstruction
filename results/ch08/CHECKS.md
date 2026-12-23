# Chapter 8: run records

| Check | Demand | Outcome |
|---|---|---|
| X1 | rotation between gyroscope and trajectory within 1° of the calibration | passes, 0.91° |
| N1 | noise densities from second differences within a factor of 3 of `imu.yaml` | passes, ratios 0.53 to 1.18 |
| D1 | slope of the median position error between 2 and 10 s in 1.5 to 3.5, biases removed | fails with 1.28 (`imu.py`). Cause tested: 2.17 with the velocity error of the first second removed. Passes unchanged with 1.78 when the velocity comes from the inertial data before each start (`fix_velocity.py`) |

- Records: `imu/{smoke,full}/imu.json`, `fix_velocity/{smoke,full}/fix_velocity.json`
- `imu.py` run again from a clean clone of commit `90b160d`: both result files byte-identical, 48 tests passed
- `fix_velocity.py` run again from a clean clone of commit `907af8f`: outputs match, 66 tests passed
- Statement corrected on 23 Dec: the sensor was called quieter than `imu.yaml`. The low densities come from the device's low-pass filter (Section 8.2)
- Statement corrected on 23 Dec: the horizontal accelerometer bias was said to be possibly the misalignment of X1. With the fitted rotation it is still 0.14 m/s², because that rotation is about the vertical
- `labs/ch08/diag_axes.py` (23 Dec), rules in its docstring, written before the full run. A1 (planted axis error of 0.27° comes back) passes. A2 passes: the residual of the gyroscope's y axis follows the yaw rate with a slope of −0.27 ± 0.03° (halves of the walk −0.26 ± 0.03 and −0.23 ± 0.04), and the spread of the minute means falls from 0.286 to 0.094 mrad/s. A3 fails: correcting the axis about x and y with the angle from the other half leaves the median after 10 s at 0.95 m (0.954 before), 30 of 60 starts better. With the 0.86° about z corrected as well 0.82 m, 36 of 60. Records: `diag_axes/{smoke,full}/diag_axes.json`
- Same record: quietest second 39 mrad/s RMS against 7.8 of noise; median 3-D distance from white noise alone 0.187 m after 10 s (0.158 m was the error of one axis); 2 % of the Earth's horizontal rate stays in the mean bias (an independent count that includes the vertical rate leaning into the horizontal axes gives 10 to 12 %)
- Statements corrected on 23 Dec: the minute-to-minute change of the y bias (0.29 mrad/s) is mostly an axis error; the Earth's horizontal rotation is not inside the measured bias; the error left after 10 s is five times the noise, not six; the rig "never stands still for longer than 0.2 s" had no stated threshold
