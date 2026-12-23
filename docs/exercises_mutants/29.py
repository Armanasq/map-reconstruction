"""Mistakes that the tests of Chapter 29's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch29-still": {
        "world to IMU": [("np.stack([side, np.cross(up, side), up])", "np.stack([side, np.cross(up, side), up], axis=1)")],
        "z along gravity, downwards": [("up = force / size", "up = -force / size")],
        "a mirror image": [("np.cross(up, side), up", "np.cross(side, up), up")],
        "side not of length 1": [("    side /= np.linalg.norm(side)\n", "")],
        "the shortest turn, undefined upside down": [("    side = np.cross(up, np.eye(3)[np.argmin(np.abs(up))])", "    side = np.cross(up, [0, 0, 1.0])")],
        "roll and pitch from x and y alone": [("up = force / size", "up = np.r_[force[:2] / size, np.sqrt(max(1 - np.sum(force[:2] ** 2) / size**2, 0))]")],
        "no bias": [("side), up]), bias", "side), up]), 0 * bias")],
        "bias with the wrong sign": [("side), up]), bias", "side), up]), -bias")],
        "accepts any size of the force": [("abs(size - 9.81) > 0.5", "False")],
        "does not look at the scatter of the force": [("a.std(axis=0).max() > 0.1", "False")],
        "does not look at the scatter of the rate": [("w.std(axis=0).max() > 0.01", "False")],
        "takes any steady rate for a bias": [("np.linalg.norm(bias) > 0.03", "False")],
        "limits below the sensor's noise": [("a.std(axis=0).max() > 0.1", "a.std(axis=0).max() > 0.01")],
    },
    "ch29-midpoint": {
        "holds the first sample": [("(w[k] + w[k + 1]) / 2", "w[k]"), ("(R @ a[k] + R_next @ a[k + 1]) / 2", "R @ a[k]")],
        "mean rate, but the force held": [("(R @ a[k] + R_next @ a[k + 1]) / 2", "R @ a[k]")],
        "forces averaged before they are turned": [("(R @ a[k] + R_next @ a[k + 1]) / 2", "R @ (a[k] + a[k + 1]) / 2")],
        "a straight line between forces in their own axes": [
            ("        f = (R @ a[k] + R_next @ a[k + 1]) / 2\n", "        f, g = R @ (a[k] + a[k + 1]) / 2, R @ (2 * a[k] + a[k + 1]) / 3\n"),
            ("p + v * h + f * h * h / 2", "p + v * h + g * h * h / 2")],
        "both forces turned with the later rotation": [("(R @ a[k] + ", "(R_next @ a[k] + ")],
        "the rate held": [("(w[k] + w[k + 1]) / 2", "w[k]")],
        "velocity updated before position": [("        p = p + v * h + f * h * h / 2\n        v = v + f * h\n", "        v = v + f * h\n        p = p + v * h + f * h * h / 2\n")],
        "position without the acceleration": [(" + f * h * h / 2", "")],
        "the mean without the half": [("R_next @ a[k + 1]) / 2", "R_next @ a[k + 1])")],
        "turns multiplied on the left": [("R @ exp_so3((w[k] + w[k + 1]) / 2 * h)", "exp_so3((w[k] + w[k + 1]) / 2 * h) @ R")],
    },
}
