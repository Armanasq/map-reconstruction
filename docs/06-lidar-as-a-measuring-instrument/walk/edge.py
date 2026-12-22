import importlib.util
from pathlib import Path
_s = importlib.util.spec_from_file_location("r", Path(__file__).with_name("ranger.py")); _r = importlib.util.module_from_spec(_s); _s.loader.exec_module(_r)
TITLE = "Build bench: one beam, two walls"
INTRO = "The beam is half on a door frame and half on the wall behind it. Two echoes arrive in the same samples. Five steps to a function that reports the first and the last, and to the point it reports where there is nothing."
FILE = "recon3d/lidar.py"
SETUP = _r.SETUP.replace("t = np.arange(0.0, 60.0)                         # the detector's clock: one sample every nanosecond", "t = np.arange(0.0, 60.0, 0.05)                  # a finer clock than the detector's, to see the shape itself") + '''
def pulse(t, delay, amplitude=1.0, width=1.0):
    return amplitude * np.exp(-0.5 * ((t - delay) / width) ** 2)
def view(s, marks=()):
    k = (t > 34) & (t < 52)
    return plot(*([(np.c_[t[k], s[k]][::3], 'what arrives', 'source')] + [([[2 * m / C, 0], [2 * m / C, 1.1]], f'{m:.2f} m', 'target') for m in marks]))
'''
F3 = _r.F2 + '''

def edge(t, near, gap, share=0.5, width=1.0):
    """The samples of a beam that lies with `share` of its light on a surface at `near` and the rest `gap` metres behind."""
    return pulse(t, 2 * near / C, share, width) + pulse(t, 2 * (near + gap) / C, 1 - share, width)
'''
F4 = F3 + '''

def peaks(t, samples, level=0.05):
    """The times of all local maxima above `level`."""
    middle = samples[1:-1]
    top = (middle > samples[:-2]) & (middle >= samples[2:]) & (middle > level)
    return t[1:-1][top]
'''
F5 = F4 + '''

def first_last(t, samples, level=0.05):
    """The ranges of the first and the last echo in metres; the same number twice if there is only one, none if nothing came back."""
    found = peaks(t, samples, level) * C / 2
    return None if len(found) == 0 else (found[0], found[-1])
'''
EDGE = "def edge(t, near, gap, share=0.5, width=1.0):\n    return pulse(t, 2 * near / C, share, width) + "
STEPS = [
 dict(title="Two echoes in one list", say="<p>The door frame is at <code>near</code>, the wall <code>gap</code> metres behind it. The frame gets <code>share</code> of the light, the wall the rest. Light adds up, so add the two pulses.</p>", start=EDGE + "...\n\ns = edge(t, 6.0, 1.0)", solution=EDGE + "pulse(t, 2 * (near + gap) / C, 1 - share, width)\n\ns = edge(t, 6.0, 1.0)", look=["s"],
  checks=[("np.shape(s) == np.shape(t) and np.allclose(edge(t, 6.0, 1.0, 0.3), pulse(t, 12 / C, 0.3) + pulse(t, 14 / C, 0.7))", "With a share of 0.3 the second pulse should be 0.7 high and arrive after 2 × 7 m of light path.")], hints=[("np.shape(s) == np.shape(t) and np.allclose(edge(t, 6.0, 1.0, 0.3), pulse(t, 12 / C, 0.3) + pulse(t, 2 / C, 0.7))", "The second wall is at near + gap, not at gap."), ("np.shape(s) == np.shape(t) and np.allclose(edge(t, 6.0, 1.0, 0.3), pulse(t, 12 / C, 0.3) + pulse(t, 14 / C, 0.3))", "Both surfaces got the same share. The wall gets what the frame leaves over.")],
  wrong=[(EDGE + "pulse(t, 2 * gap / C, 1 - share, width)\n\ns = edge(t, 6.0, 1.0)", "not at gap"), (EDGE + "pulse(t, 2 * (near + gap) / C, share, width)\n\ns = edge(t, 6.0, 1.0)", "leaves over")], draw="view(s, (6, 7))", done="Two clear bumps, a metre apart. The detector has no idea that there were two walls. It has to find that out.", file=F3),
 dict(title="Find the tops", say="<p>A top is a sample higher than the one before and at least as high as the one after. Compare the list with itself, shifted. <code>middle</code> leaves out both ends, so that each sample has two neighbours.</p>", start="def peaks(t, samples, level=0.05):\n    middle = samples[1:-1]\n    top = (middle > samples[:-2]) & ... & (middle > level)\n    return t[1:-1][top]\n\nfound = peaks(t, s) * C / 2", solution="def peaks(t, samples, level=0.05):\n    middle = samples[1:-1]\n    top = (middle > samples[:-2]) & (middle >= samples[2:]) & (middle > level)\n    return t[1:-1][top]\n\nfound = peaks(t, s) * C / 2", look=["found"],
  checks=[("peaks(np.arange(7.0), np.array([0, 1, 3, 1, 0, 2, 0.0])).tolist() == [2.0, 5.0]", "Try it by hand: in 0 1 3 1 0 2 0 the tops are at positions 2 and 5.")], hints=[("peaks(np.arange(7.0), np.array([0, 1, 3, 1, 0, 2, 0.0])).tolist() == [1.0, 2.0, 5.0]", "That also finds samples on the way up. The second neighbour is samples[2:].")], wrong=[("def peaks(t, samples, level=0.05):\n    middle = samples[1:-1]\n    top = (middle > samples[:-2]) & (middle > level)\n    return t[1:-1][top]\n\nfound = peaks(t, s) * C / 2", "on the way up")],
  show="print('echoes at', found.round(2), 'm')", draw="view(s, found)", done="6 and 7 metres. Three comparisons, all samples at once.", file=F4),
 dict(title="Push the walls together", say="<p>Now make the gap smaller, centimetre by centimetre, and count the tops. <code>two</code> holds the gaps at which there are still two. What is the smallest?</p>", start="gaps = np.arange(0.05, 1.0, 0.01)\ncount = np.array([len(peaks(t, edge(t, 6.0, g))) for g in gaps])\ntwo = gaps[...]\nsmallest = ...", solution="gaps = np.arange(0.05, 1.0, 0.01)\ncount = np.array([len(peaks(t, edge(t, 6.0, g))) for g in gaps])\ntwo = gaps[count == 2]\nsmallest = two.min()", look=["count", "smallest"],
  ask=("The pulse has a width of 1 ns, which light covers in 30 cm. When do the two tops become one?", ["never, there are always two", "at about 30 cm", "at about 3 cm"], 1, "For two equal bells the tops merge when they are two widths apart. Two nanoseconds, there and back, are 30 cm. Exercise 6 asks you to show it."),
  checks=[("np.isclose(smallest, 0.30)", "Select the gaps where the count is 2 and take the smallest of them.")], hints=[("np.isclose(smallest, 0.05)", "That is the smallest gap tried, not the smallest with two tops.")], wrong=[("gaps = np.arange(0.05, 1.0, 0.01)\ncount = np.array([len(peaks(t, edge(t, 6.0, g))) for g in gaps])\ntwo = gaps[count > 0]\nsmallest = two.min()", "smallest gap tried")],
  show="print(f'two echoes down to {100 * smallest:.0f} cm')", draw="view(edge(t, 6.0, smallest), peaks(t, edge(t, 6.0, smallest)) * C / 2)", done="Two surfaces closer than this cannot be told apart by looking for tops, however good the clock."),
 dict(title="What does it report then?", say="<p>Put the walls 20 cm apart: one at 6.00 m, one at 6.20 m. Where is the top?</p>", start="s = edge(t, 6.0, 0.20)\nghost = ...", solution="s = edge(t, 6.0, 0.20)\nghost = peaks(t, s)[0] * C / 2", look=["ghost"], ask=("The beam is half on each. Which range is reported?", ["6.00 m", "6.10 m", "6.20 m"], 1, "The two bells melt into one, and its top is in the middle."),
  checks=[("np.shape(ghost) == () and np.isclose(ghost, 6.10, atol=0.005)", "Take the first (and only) peak and turn its time into a range.")], hints=[("np.shape(ghost) == () and np.isclose(ghost, 12.2, atol=0.02)", "There and back again: halve the way.")], wrong=[("s = edge(t, 6.0, 0.20)\nghost = peaks(t, s)[0] * C", "halve the way")], show="print(f'{ghost:.2f} m')", draw="view(s, (6, 6.2, ghost))", done="6.10 m. There is nothing at 6.10 m. A point of the cloud hangs in the air between the frame and the wall: a mixed pixel."),
 dict(title="First and last", say="<p>The sensor of this course reports two ranges per firing, the first echo and the last. If there is only one it reports it twice, if there is none it reports nothing. Write that.</p>", start="def first_last(t, samples, level=0.05):\n    found = peaks(t, samples, level) * C / 2\n    if len(found) == 0:\n        return None\n    return ...\n\npairs = [first_last(t, edge(t, 6.0, g)) for g in (1.0, 0.2)]", solution="def first_last(t, samples, level=0.05):\n    found = peaks(t, samples, level) * C / 2\n    if len(found) == 0:\n        return None\n    return found[0], found[-1]\n\npairs = [first_last(t, edge(t, 6.0, g)) for g in (1.0, 0.2)]", look=[],
  checks=[("len(pairs[0]) == 2 and np.allclose(pairs[0], (6, 7), atol=0.01)", "With walls a metre apart it should report 6 and 7 m."), ("np.allclose(pairs[1], (6.1, 6.1), atol=0.01)", "With one top it should report the same range twice."), ("np.allclose(first_last(t, edge(t, 6.0, 1.0) + pulse(t, 13 / C)), (6, 7), atol=0.01)", "With three echoes the middle one is the one that is lost.")], hints=[("len(pairs[0]) == 2 and np.allclose(pairs[0], (6, 7), atol=0.01) and not np.allclose(first_last(t, edge(t, 6.0, 1.0) + pulse(t, 13 / C)), (6, 7), atol=0.01)", "found[1] is the second echo. The last one is found[-1].")], wrong=[("def first_last(t, samples, level=0.05):\n    found = peaks(t, samples, level) * C / 2\n    if len(found) == 0:\n        return None\n    return found[0], found[min(1, len(found) - 1)]\n\npairs = [first_last(t, edge(t, 6.0, g)) for g in (1.0, 0.2)]", "found[-1]")],
  show="for p in pairs: print('first %.2f m, last %.2f m' % p)\nprint('sky:', first_last(t, 0 * t))", done="This is a model of the instrument that recorded Keble College. It makes predictions about the recording, and the next cells test them.", file=F5),
]
