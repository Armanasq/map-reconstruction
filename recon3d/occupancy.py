"""Is a cell of space occupied? Evidence added up as log-odds. Written in Chapter 17."""
import numpy as np


def logodds(p):
    return np.log(p / (1 - p))


def chance(L):
    return 1 / (1 + np.exp(-L))


HIT, CROSS = logodds(0.7), logodds(0.4)          # a beam ended in the cell; a beam passed through it


def tally(events, low=-np.inf, high=np.inf):
    """The log-odds after each event (True: a beam ended here, False: it passed), kept between low and high."""
    L, path = 0.0, []
    for hit in events:
        L = min(max(L + (HIT if hit else CROSS), low), high)
        path.append(L)
    return np.array(path)
