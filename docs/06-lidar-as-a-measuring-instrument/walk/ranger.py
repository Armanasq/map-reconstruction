TITLE = "Build bench: a range finder in six steps"
INTRO = "You get what the detector gets: a list of brightness samples, one per nanosecond, and noise. You return a distance. Each step is one to four lines, and it runs here in the page."
FILE = "recon3d/lidar.py"
SETUP = '''import numpy as np
C = 0.299792458                                  # metres per nanosecond
t = np.arange(0.0, 60.0)                         # the detector's clock: one sample every nanosecond
def plot(*rows, x='time (ns)', y='brightness'):
    return dict(layers=[dict(xy=[[round(float(a), 3), round(float(b), 4)] for a, b in xy], name=name, colour=colour, line=True) for xy, name, colour in rows], x=x, y=y)
def exact(samples, start):
    g = pulse_(t, start); d = g * (t - start)
    a = samples @ g / (g @ g)
    return start + (samples - a * g) @ d / (a * d @ d)
def pulse_(t, delay): return np.exp(-0.5 * (t - delay) ** 2)
'''
F1 = '''"""One laser pulse and its echo: from detector samples to a range. Written in Chapter 6.

Times in nanoseconds.
"""
import numpy as np

C = 0.299792458                                  # metres per nanosecond


def pulse(t, delay, amplitude=1.0, width=1.0):
    """The brightness at times t of an echo that arrives at `delay`."""
    return amplitude * np.exp(-0.5 * ((t - delay) / width) ** 2)
'''
F2 = F1 + '''

def fit(t, samples, width=1.0, rounds=5):
    """The arrival time of the strongest echo, by least squares on delay and amplitude."""
    delay = t[np.argmax(samples)]
    for _ in range(rounds):
        shape = pulse(t, delay, 1.0, width)
        slope = shape * (t - delay) / width ** 2      # its change if the echo comes later
        a = samples @ shape / (shape @ shape)
        leftover = samples - a * shape
        shift = leftover @ slope / (a * slope @ slope)
        # the slope is a straight line only within about a width
        delay = delay + np.clip(shift, -width, width)
    return delay
'''
STEPS = [
 dict(title="How long does light take?", say="<p>A wall stands 6 m away. The light goes there <em>and back</em>. When does it arrive, in nanoseconds?</p>", start="distance = 6.0\ndelay = ...", solution="distance = 6.0\ndelay = 2 * distance / C", look=["delay"],
  checks=[("np.isclose(delay, 40.0277, atol=1e-3)", "Light covers C = 0.2998 metres in a nanosecond.")], hints=[("np.isclose(delay, 20.0138, atol=1e-3)", "That is one way only. The detector sits next to the laser.")], wrong=[("distance = 6.0\ndelay = distance / C", "one way only")],
  show="print(f'{delay:.3f} ns; one centimetre further away: {1000 * 0.02 / C:.1f} ps later')", done="40 ns. A centimetre changes that by 67 picoseconds, and the detector only looks once every 1000."),
 dict(title="Draw the echo", say="<p>The echo has a shape. Take a bell of height <code>amplitude</code> around <code>delay</code>: \\(a\\,e^{-(t-\\tau)^2/2w^2}\\), with <code>width</code> \\(w\\) in nanoseconds.</p>", start="def pulse(t, delay, amplitude=1.0, width=1.0):\n    return ...\n\nclean = pulse(t, delay)", solution="def pulse(t, delay, amplitude=1.0, width=1.0):\n    x = (t - delay) / width\n    return amplitude * np.exp(-0.5 * x ** 2)\n\nclean = pulse(t, delay)", look=["clean"],
  checks=[("np.shape(clean) == (60,)", "One brightness for each of the 60 samples."), ("np.isclose(pulse(5.0, 5.0, 3.0, 2.0), 3.0)", "At its centre the bell should be as high as the amplitude."), ("np.isclose(pulse(7.0, 5.0, 1.0, 2.0), np.exp(-0.5))", "One width away from the centre it should have dropped to exp(-1/2) = 0.61.")], hints=[("np.shape(clean) == (60,) and pulse(7.0, 5.0, 1.0, 2.0) > 1", "The bell grows away from its centre. The exponent needs a minus sign.")], wrong=[("def pulse(t, delay, amplitude=1.0, width=1.0):\n    return amplitude * np.exp(0.5 * ((t - delay) / width) ** 2)\n\nclean = pulse(t, delay)", "minus sign"), ("def pulse(t, delay, amplitude=1.0, width=1.0):\n    return amplitude * np.exp(-0.5 * (t - delay) ** 2 / width)\n\nclean = pulse(t, delay)", "One width away")],
  show="print(clean[37:44].round(3))", draw="plot((np.c_[t, clean][30:51], 'samples', 'source'))", done="Seven samples carry nearly all of the echo. That is everything the detector will ever know about this wall.", file=F1),
 dict(title="Take the brightest sample", say="<p>Real samples are noisy. Here is one echo with noise a tenth of its height. The simplest answer is the time of the brightest sample. Turn it into metres.</p>", start="# the wall is 4.5 cm further away now\nnoise = np.random.default_rng(3).normal(0, 0.1, len(t))\nnoisy = pulse(t, delay + 0.3) + noise\nbrightest = ...\nmetres = ...", solution="# the wall is 4.5 cm further away now\nnoise = np.random.default_rng(3).normal(0, 0.1, len(t))\nnoisy = pulse(t, delay + 0.3) + noise\nbrightest = t[np.argmax(noisy)]\nmetres = brightest * C / 2", look=["noisy", "brightest", "metres"],
  ask=("The clock ticks every nanosecond. How far apart are two neighbouring answers?", ["1.5 cm", "15 cm", "30 cm"], 1, "One tick is 30 cm of light path, there and back, so 15 cm of range."),
  checks=[("np.isclose(brightest, 40.0)", "Use np.argmax to find where the brightest sample is, then look up its time."), ("np.asarray(brightest).dtype.kind == 'f'", "The number is right, and only because this clock starts at 0 and ticks once a nanosecond. That is the sample's place in the list. Its time is what <code>t</code> holds at that place."), ("np.isclose(metres, 40 * C / 2)", "The time is right. Half of the way travelled is the range.")], hints=[("np.isclose(metres, 40 * C)", "That is the way there and back.")], wrong=[("noisy = pulse(t, delay + 0.3) + np.random.default_rng(3).normal(0, 0.1, len(t))\nbrightest = t[np.argmax(noisy)]\nmetres = brightest * C", "there and back"), ("noisy = pulse(t, delay + 0.3) + np.random.default_rng(3).normal(0, 0.1, len(t))\nbrightest = np.argmax(noisy)\nmetres = brightest * C / 2", "place in the list")],
  show="print(f'{metres:.3f} m, and the wall is at {(delay + 0.3) * C / 2:.3f} m')", draw="plot((np.c_[t, noisy][30:51], 'samples', 'source'), ([[brightest, 0], [brightest, 1.1]], 'answer', 'target'))", done="Five centimetres off, and it cannot do better: the next possible answers are 5.846 and 6.146 m. The sensor in this course is good to about one centimetre, so it must do something else."),
 dict(title="Ask how the shape would change", say="<p>The neighbours of the brightest sample know more. If the echo came a little later, samples on its right side would rise and those on its left would fall. Write that change: the derivative of the bell with respect to <code>delay</code>, for a guess of 40 ns.</p>", start="guess = 40.0\nshape = pulse(t, guess)\nslope = ...", solution="guess = 40.0\nshape = pulse(t, guess)\nslope = shape * (t - guess)", look=["shape", "slope"],
  checks=[("np.shape(slope) == (60,) and np.allclose(slope, (pulse(t, guess + 1e-6) - shape) / 1e-6, atol=1e-5)", "Compare with a small step: (pulse(t, guess + 1e-6) - shape) / 1e-6 should give the same numbers.")], hints=[("np.shape(slope) == (60,) and np.allclose(slope, -shape * (t - guess), atol=1e-6)", "The sign. That is the derivative along t. A later echo raises the samples on the right.")], wrong=[("guess = 40.0\nshape = pulse(t, guess)\nslope = -shape * (t - guess)", "The sign")],
  show="print('time ', t[37:44].astype(int)); print('slope', slope[37:44].round(2))", draw="plot((np.c_[t, shape][30:51], 'shape', 'target'), (np.c_[t, slope][30:51], 'change if later', 'source'))", done="Zero at the top. The brightest sample says nothing about small delays; the flanks say it all."),
 dict(title="Let the samples vote", say="<p>First the height: <code>a</code> is how much of <code>shape</code> is in the samples. What is left over, <code>samples - a * shape</code>, should look like <code>slope</code> times a small shift. Least squares gives the shift: \\(\\delta = \\dfrac{r \\cdot s}{a\\, s \\cdot s}\\), with \\(r\\) the leftover and \\(s\\) the slope.</p>", start="a = noisy @ shape / (shape @ shape)\nleftover = ...\nshift = ...", solution="a = noisy @ shape / (shape @ shape)\nleftover = noisy - a * shape\nshift = leftover @ slope / (a * slope @ slope)", look=["a", "leftover", "shift"],
  checks=[("np.shape(leftover) == (60,)", "The leftover is one number per sample."), ("np.allclose(leftover, noisy - a * shape)", "The leftover is what remains of the samples when <code>a * shape</code> is taken away."), ("np.isclose(guess + shift, exact(noisy, guess))", "Divide the dot product of leftover and slope by a times the dot product of slope with itself.")], hints=[("np.shape(leftover) == (60,) and np.allclose(leftover, noisy - shape)", "The shape was subtracted at full height. This echo has height a.")], wrong=[("a = noisy @ shape / (shape @ shape)\nleftover = noisy - a * shape\nshift = leftover @ slope", "Divide the dot product"), ("a = noisy @ shape / (shape @ shape)\nleftover = noisy - shape\nshift = leftover @ slope / (a * slope @ slope)", "full height")],
  show="print(f'height {a:.2f}, shift {shift:+.2f} ns, so {(guess + shift) * C / 2:.3f} m; the wall is at {(delay + 0.3) * C / 2:.3f} m')", draw="plot((np.c_[t, leftover][30:51], 'left over', 'source'), (np.c_[t, a * shift * slope][30:51], 'explained by the shift', 'target'))", done="One division, and the answer lies between two ticks of the clock. It is still 3 cm off, on the other side now."),
 dict(title="Repeat, and judge it on a thousand walls", say="<p>The first guess was rough, so do it again from the new one, five times. Put your lines into <code>fit</code>. One line is new: a round may not move further than one width, because the slope is a straight line only near the guess. Then a thousand walls judge it, at distances it has not seen.</p>", start="def fit(t, samples, width=1.0, rounds=5):\n    delay = t[np.argmax(samples)]\n    for _ in range(rounds):\n        shape = pulse(t, delay, 1.0, width)\n        slope = shape * (t - delay) / width ** 2\n        a = ...\n        leftover = ...\n        shift = ...\n        delay = delay + np.clip(shift, -width, width)\n    return delay\n\nrng = np.random.default_rng(7)\ntruth = rng.uniform(20, 40, 1000)\necho = [pulse(t, d) + rng.normal(0, 0.1, len(t))\n        for d in truth]\nerror = np.array([fit(t, e) for e in echo]) - truth\nbright = np.array([t[np.argmax(e)] for e in echo]) - truth",
  solution="def fit(t, samples, width=1.0, rounds=5):\n    delay = t[np.argmax(samples)]\n    for _ in range(rounds):\n        shape = pulse(t, delay, 1.0, width)\n        slope = shape * (t - delay) / width ** 2\n        a = samples @ shape / (shape @ shape)\n        leftover = samples - a * shape\n        shift = leftover @ slope / (a * slope @ slope)\n        delay = delay + np.clip(shift, -width, width)\n    return delay\n\nrng = np.random.default_rng(7)\ntruth = rng.uniform(20, 40, 1000)\necho = [pulse(t, d) + rng.normal(0, 0.1, len(t))\n        for d in truth]\nerror = np.array([fit(t, e) for e in echo]) - truth\nbright = np.array([t[np.argmax(e)] for e in echo]) - truth",
  ask=("Noise is a tenth of the height. The brightest sample is good to about 5 cm. And the fit?", ["about 4 cm", "about 1.5 cm", "about 0.1 cm"], 1, "The next section derives the number before measuring it: 1.6 cm."),
  checks=[("np.isclose(fit(t, pulse(t, 25.3, 2.0)), 25.3, atol=1e-6)", "Without noise the fit should find the delay exactly, here 25.3 ns."), ("100 * C / 2 * error.std() < 1.8", "The spread should be below 1.8 cm.")], hints=[("abs(fit(t, pulse(t, 25.3, 2.0), rounds=1)) < 3", "What came back is only the last shift. Add it to the delay you had.")], wrong=[("def fit(t, samples, width=1.0, rounds=5):\n    delay = t[np.argmax(samples)]\n    for _ in range(rounds):\n        shape = pulse(t, delay, 1.0, width)\n        slope = shape * (t - delay) / width ** 2\n        a = samples @ shape / (shape @ shape)\n        shift = (samples - a * shape) @ slope / (a * slope @ slope)\n        delay = np.clip(shift, -width, width)\n    return delay\n\nrng = np.random.default_rng(7)\ntruth = rng.uniform(20, 40, 1000)\necho = [pulse(t, d) + rng.normal(0, 0.1, len(t))\n        for d in truth]\nerror = np.array([fit(t, e) for e in echo]) - truth\nbright = np.array([t[np.argmax(e)] for e in echo]) - truth", "only the last shift")],
  show="print(f'brightest sample {100 * C / 2 * bright.std():.1f} cm, fit {100 * C / 2 * error.std():.2f} cm')", draw="plot((np.c_[np.arange(-14.5, 15), np.histogram(100 * C / 2 * bright, np.arange(-15, 16))[0]], 'brightest sample', 'target'), (np.c_[np.arange(-14.5, 15), np.histogram(100 * C / 2 * error, np.arange(-15, 16))[0]], 'fit', 'source'), x='error (cm)', y='walls per cm')", done="A clock that ticks every 15 cm, and a range good to 1.6. Save the file: the next sections put a second wall into the same samples.", file=F2),
]
