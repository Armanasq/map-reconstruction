"""One laser pulse and its echo: from detector samples to a range. Written in Chapter 6. Times in nanoseconds."""
import numpy as np

C = 0.299792458                                  # metres per nanosecond


def pulse(t, delay, amplitude=1.0, width=1.0):
    """The brightness at times t of an echo that arrives at `delay`."""
    return amplitude * np.exp(-0.5 * ((t - delay) / width) ** 2)


def fit(t, samples, width=1.0, rounds=5):
    """The arrival time of the strongest echo, by least squares on its delay and amplitude."""
    delay = t[np.argmax(samples)]
    for _ in range(rounds):
        shape = pulse(t, delay, 1.0, width)
        slope = shape * (t - delay) / width ** 2                      # how the shape changes if the echo comes later
        a = samples @ shape / (shape @ shape)
        shift = (samples - a * shape) @ slope / (a * slope @ slope)
        delay = delay + np.clip(shift, -width, width)                  # the slope is a straight line only within about a width
    return delay


def edge(t, near, gap, share=0.5, width=1.0):
    """The samples of a beam that lies with `share` of its light on a surface at `near` and the rest `gap` metres behind."""
    return pulse(t, 2 * near / C, share, width) + pulse(t, 2 * (near + gap) / C, 1 - share, width)


def peaks(t, samples, level=0.05):
    """The times of all local maxima above `level`."""
    middle = samples[1:-1]
    top = (middle > samples[:-2]) & (middle >= samples[2:]) & (middle > level)
    return t[1:-1][top]


def first_last(t, samples, level=0.05):
    """The ranges of the first and the last echo in metres; the same number twice if there is only one, none if nothing came back."""
    found = peaks(t, samples, level) * C / 2
    return None if len(found) == 0 else (found[0], found[-1])
