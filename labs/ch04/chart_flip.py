"""Section 4.5: the angle turned across one 50 ms gap of the trajectory whose two quaternions have opposite signs.

    SPIRES_ROOT=<dataset root> python -m labs.ch04.chart_flip
"""
import numpy as np
from recon3d import spires as S
from labs.plate import BLUE, ORANGE, plate, plt

raw = np.loadtxt(S.seq_dir("kb04") / "processed/trajectory/gt-tum.txt", ndmin=2); t, q = raw[:, 0], raw[:, 4:8]
i = np.nonzero((q[1:] * q[:-1]).sum(1) < 0)[0]
assert len(i) == 9                                                            # the nine flips the pose library page lists
i = max(i, key=lambda k: np.arccos(abs(q[k] @ q[k + 1]))); q0, q1 = q[i], q[i + 1]
s = np.linspace(0, 1, 4001)[:, None]


def turned(b):
    """Angle from q0 in degrees along the normalised blend towards b, counted on past half a turn."""
    m = (1 - s) * q0 + s * b; return np.degrees(2 * np.arccos(np.clip(m @ q0 / np.linalg.norm(m, axis=1), -1, 1)))


good, bad = turned(-q1), turned(q1); ms = s[:, 0] * (t[i + 1] - t[i]) * 1000
assert abs(good[-1] + bad[-1] - 360) < 1e-3                                    # the same attitude, reached the other way round
print(f"pose {i}, {ms[-1]:.1f} ms, checked {good[-1]:.2f} deg, unchecked {bad[-1]:.2f} deg")
inside = (bad > 10) & (bad < 350); print(f"unchecked between 10 and 350 deg for {np.ptp(ms[inside]):.1f} ms")
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.plot(ms, bad, color=ORANGE, lw=2, ls="--"); ax.plot(ms, good, color=BLUE, lw=2)
ax.annotate("sign not checked", (ms[-1] * .98, 338), ha="right", va="top", color=ORANGE); ax.annotate(f"sign checked: {good[-1]:.1f}°", (ms[-1] * .98, 12), ha="right", color=BLUE)
ax.set(xlabel="time since the first pose (ms)", ylabel="angle turned (°)", yticks=[0, 90, 180, 270, 360], xticks=[0, 10, 20, 30, 40, 50], xlim=(0, 50.5), ylim=(-8, 372))
plate(fig, "04-rotations-and-frames", "flip",
      "Angle turned since the first of two poses against time over 50 ms. With the sign checked the line rises to 3.5 degrees. Without the check the angle leaps from near 0 to near 360 degrees in the middle of the gap.")
