TITLE = "Build bench: make up a cell's mind"
INTRO = "One cell of space, 10 cm wide. Beams end in it or pass through it. Is something there? Six steps from Bayes' rule to the update that mapping programs run a billion times, and to the moment a person who left disappears."
FILE = "recon3d/occupancy.py"
SETUP = '''import numpy as np
def curve(*rows):
    return dict(layers=[dict(xy=[[i, round(float(v), 3)] for i, v in enumerate(r, 1)], name=n, colour=c, line=True) for r, n, c in rows], x='beam', y='log-odds')
'''
G1 = '''"""Is a cell of space occupied? Evidence added up as log-odds. Written in Chapter 17."""
import numpy as np


def logodds(p):
    return np.log(p / (1 - p))


def chance(L):
    return 1 / (1 + np.exp(-L))


# a beam ended in the cell; a beam passed through it
HIT, CROSS = logodds(0.7), logodds(0.4)
'''
G2 = G1 + '''

def tally(events, low=-np.inf, high=np.inf):
    """The log-odds after each event, kept between low and high.

    An event is True if a beam ended here and False if it passed.
    """
    L, path = 0.0, []
    for hit in events:
        L = L + (HIT if hit else CROSS)
        L = min(max(L, low), high)
        path.append(L)
    return np.array(path)
'''
STEPS = [
 dict(title="One beam ends here", say="<p>You know nothing: the cell is occupied with probability 0.5. A beam ends in it. If something is there, that happens with probability 0.7. If the cell is free, it still happens with probability 0.3, because ranges and poses are not perfect. Bayes' rule: \\(P = \\dfrac{0.7\\,p}{0.7\\,p + 0.3\\,(1-p)}\\).</p>", start="p = 0.5\np = ...", solution="p = 0.5\np = 0.7 * p / (0.7 * p + 0.3 * (1 - p))", look=["p"],
  checks=[("np.isclose(p, 0.7)", "Above the line: occupied, and a beam ends. Below: both ways a beam can end here.")], hints=[("np.isclose(p, 0.35)", "That is the numerator alone. It has to be divided by the total chance of a beam ending here.")], wrong=[("p = 0.5\np = 0.7 * p", "numerator alone")], show="print(f'{p:.3f}')", done="From one half to 0.7."),
 dict(title="Three beams end here", say="<p>Use the answer as the new starting point, and do it three times in all.</p>", start="p = 0.5\nfor _ in range(3):\n    p = ...", solution="p = 0.5\nfor _ in range(3):\n    p = 0.7 * p / (0.7 * p + 0.3 * (1 - p))", look=["p"], ask=("Where do three hits take you?", ["0.70", "about 0.93", "above 1"], 1, "Each hit helps, and each helps less, because less doubt is left."),
  checks=[("np.isclose(p, 0.343 / 0.37)", "After three hits it should be 0.927.")], hints=[("np.isclose(p, 0.7)", "Every round starts from 0.5 again. It has to start from the last answer.")], wrong=[("p = 0.5\nfor _ in range(3):\n    p = 0.7 * 0.5 / (0.7 * 0.5 + 0.3 * (1 - 0.5))", "from 0.5 again")], show="print(f'{p:.3f}')", done="It works, with two multiplications, an addition and a division per beam and cell, and it gets stuck when p rounds to exactly 1."),
 dict(title="The same thing as a sum", say="<p>Look at the odds, \\(p/(1-p)\\), instead of p. Each hit multiplies them by 0.7/0.3, whatever they were. A product becomes a sum when you take logarithms. Write both directions: probability to log-odds, and back.</p>", start="def logodds(p):\n    return ...\n\ndef chance(L):\n    return ...\n\nHIT, CROSS = logodds(0.7), logodds(0.4)\np = chance(3 * HIT)", solution="def logodds(p):\n    return np.log(p / (1 - p))\n\ndef chance(L):\n    return 1 / (1 + np.exp(-L))\n\nHIT, CROSS = logodds(0.7), logodds(0.4)\np = chance(3 * HIT)", look=["HIT", "CROSS", "p"],
  checks=[("np.isclose(logodds(0.5), 0) and np.isclose(logodds(0.7), np.log(7 / 3))", "Log-odds is the logarithm of p over one minus p. One half gives 0."), ("np.isclose(chance(logodds(0.2)), 0.2)", "Going there and back should return the same probability. Solve L = log(p / (1 - p)) for p."), ("np.isclose(p, 0.343 / 0.37)", "Three hits should give 0.927 again.")], hints=[("np.isclose(logodds(0.7), np.log(7 / 3)) and np.isclose(chance(logodds(0.2)), 0.25)", "That gives the odds back, not the probability. Odds of 1 to 4 are a probability of 1 in 5.")], wrong=[("def logodds(p):\n    return np.log(p / (1 - p))\n\ndef chance(L):\n    return np.exp(L)\n\nHIT, CROSS = logodds(0.7), logodds(0.4)\np = chance(3 * HIT)", "not the probability"), ("def logodds(p):\n    return np.log(p)\n\ndef chance(L):\n    return np.exp(L)\n\nHIT, CROSS = logodds(0.7), logodds(0.4)\np = chance(3 * HIT)", "One half gives 0")],
  show="print(f'a hit adds {HIT:+.3f}, a crossing adds {CROSS:+.3f}; three hits: {p:.3f}')", done="The same 0.927, and all that is left per beam is one addition. A crossing counts half as much as a hit, because a beam that grazes a corner also passes through the cell.", file=G1),
 dict(title="A list of beams", say="<p>Beams end (<code>True</code>) or pass (<code>False</code>). Keep the running sum, with a floor and a ceiling: after each event push <code>L</code> back between <code>low</code> and <code>high</code>.</p>", start="def tally(events, low=-np.inf, high=np.inf):\n    L, path = 0.0, []\n    for hit in events:\n        L = L + (HIT if hit else CROSS)\n        L = ...\n        path.append(L)\n    return np.array(path)\n\nbeams = [True, True, False, True] + [False] * 4\npath = tally(beams)", solution="def tally(events, low=-np.inf, high=np.inf):\n    L, path = 0.0, []\n    for hit in events:\n        L = L + (HIT if hit else CROSS)\n        L = min(max(L, low), high)\n        path.append(L)\n    return np.array(path)\n\nbeams = [True, True, False, True] + [False] * 4\npath = tally(beams)", look=["path"],
  checks=[("np.shape(path) == (8,) and np.isclose(path[-1], 3 * HIT + 5 * CROSS)", "Without limits the last value is 3 hits plus 5 crossings."), ("np.isclose(tally([True] * 10, high=3.5)[-1], 3.5)", "Ten hits with a ceiling of 3.5 should stop at 3.5."), ("np.isclose(tally([False] * 10, low=-2.0)[-1], -2.0)", "Ten crossings with a floor of -2 should stop at -2.")], hints=[("np.isclose(tally([True] * 10, high=3.5)[-1], 10 * HIT)", "The ceiling has no effect. Use min with high and max with low.")], wrong=[("def tally(events, low=-np.inf, high=np.inf):\n    L, path = 0.0, []\n    for hit in events:\n        L = L + (HIT if hit else CROSS)\n        L = max(L, low)\n        path.append(L)\n    return np.array(path)\n\nbeams = [True, True, False, True] + [False] * 4\npath = tally(beams)", "no effect")],
  show="print(path.round(2))", draw="curve((0 * path, 'undecided', 'target'), (path, 'log-odds', 'source'))", done="Above the line the cell counts as occupied, below as free. Three hits and five crossings end at +0.5: still occupied.", file=G2),
 dict(title="Someone stands here and leaves", say="<p>A person stands in the cell for a minute, 600 sweeps. Then they walk on, and every beam passes. After how many crossings does the cell read free? Try it without limits, and with the limits OctoMap uses, −2 and 3.51.</p>", start="events = [True] * 600 + [False] * 2000\n\ndef forget(path):\n    # crossings until the sum is below zero\n    return int(np.argmax(path[600:] < 0)) + 1\n\nplain = forget(tally(events))\nlimited = ...", solution="events = [True] * 600 + [False] * 2000\n\ndef forget(path):\n    # crossings until the sum is below zero\n    return int(np.argmax(path[600:] < 0)) + 1\n\nplain = forget(tally(events))\nlimited = forget(tally(events, -2.0, 3.51))", look=["plain", "limited"],
  ask=("Ten sweeps a second. How long does the person haunt the map without limits?", ["a second", "about a minute", "about two minutes"], 2, "A crossing weighs half a hit, so it takes twice as long to forget as it took to learn."),
  checks=[("plain == 1254", "Without limits it should take 1254 crossings."), ("limited == 9", "With the limits it should take 9.")], hints=[("limited == 1254", "The limits were not passed on to tally.")], wrong=[("events = [True] * 600 + [False] * 2000\ndef forget(path):\n    return int(np.argmax(path[600:] < 0)) + 1\n\nplain = forget(tally(events))\nlimited = forget(tally(events))", "not passed on")],
  show="print(f'without limits {plain / 10:.0f} s, with limits {limited / 10:.1f} s')", done="Two minutes against one second. The limits make the map forget. They also mean that nine crossings in a row delete a cell of a wall that was seen a thousand times."),
 dict(title="How often may a wall be crossed?", say="<p>Beams do pass through the cells of a real wall, when it is seen at a slant. Say a share <code>h</code> of the beams end in the cell and the rest pass. On average the sum changes by \\(h \\cdot \\text{HIT} + (1 - h) \\cdot \\text{CROSS}\\) per beam. At which share does it stand still?</p>", start="h = ...", solution="h = -CROSS / (HIT - CROSS)", look=["h"], ask=("A wall cell is hit once for every three times it is crossed. Does it survive?", ["yes, a hit counts double", "no"], 1, "One hit adds 0.85, three crossings take 1.22."),
  checks=[("np.isclose(h * HIT + (1 - h) * CROSS, 0)", "Put your h back into the formula: the change should be zero.")], hints=[("np.isclose(h, CROSS / (HIT - CROSS)) or h < 0", "A share cannot be negative. CROSS is a negative number, so its sign has to go.")], wrong=[("h = CROSS / (HIT - CROSS)", "cannot be negative")],
  show="print(f'{h:.3f}')", done="About a third. A cell in which fewer than a third of the beams end is erased, wall or not. The next section turns this into a prediction for a whole college."),
]
