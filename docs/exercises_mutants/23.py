"""Mistakes that the tests of Chapter 23's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "one-at-a-time": {
        "all elements from the same old values": [("        for j, firings in enumerate(reaching):\n", "        old = eps.copy()\n        for j, firings in enumerate(reaching):\n"),
                                                  ("q = np.where(z, eps[js], 1 - eps[js])\n                q[:, k] = 1", "q = np.where(z, old[js], 1 - old[js])\n                q[:, k] = 1")],
        "an element's own factor left in": [("                q[:, k] = 1\n", "")],
        "patterns in the opposite order": [("reaching[j].append((js, logp, k, patterns(len(js))))", "reaching[j].append((js, logp, k, patterns(len(js))[:, ::-1]))")],
        "impossible patterns multiplied by zero": [("z[:, k] & (others > 0), ~z[:, k] & (others > 0)", "z[:, k], ~z[:, k]")],
        "impossible patterns ignored": [("z[:, k] & (others > 0), ~z[:, k] & (others > 0)", "z[:, k] & np.isfinite(logp), ~z[:, k] & np.isfinite(logp)")],
        "last firing in place of the sum": [("            for js, logp, k, z in firings:\n", "            for js, logp, k, z in firings[-1:]:\n")],
        "best single pattern in place of the mean": [("eps[j] = expit(evidence)", "eps[j] = float(evidence > 0)")],
    },
    "own-step": {
        "every element at once": [("    colour = colours(groups, n)\n", "    colour = np.zeros(n, int)\n")],
        "compares with the parts from before the first colour": [("            if not undecided.any():\n                break\n        now = own(parts(x))\n", "            if not undecided.any():\n                break\n")],
        "one step length for a colour": [("good = undecided & (own(parts(trial)) >= now)", "good = undecided & np.all(own(parts(trial))[undecided] >= now[undecided])")],
        "last halving accepted without a test": [("            good = undecided & (own(parts(trial)) >= now)\n", "            good = undecided & ((own(parts(trial)) >= now) | (h == halvings))\n")],
        "colours only from the previous firing": [("            near[j].update(g)\n", "            near[j] = set(g)\n")],
        "a new colour for every element": [("        while c in taken:\n            c += 1\n", "        c = j\n")],
        "a quarter in place of a half": [("step / 2**h", "step / 4**h")],
    },
    "lost-freedom": {
        "divides by all echoes": [("free = len(r) - len(count)", "free = len(r)")],
        "one offset for all": [("free = len(r) - len(count)", "free = len(r) - 1")],
        "offsets not taken off": [("left = r - (np.bincount(j, r) / count)[j]", "left = r - r.mean()")],
        "standard error of a mean": [("np.sqrt(2 * free)", "np.sqrt(free)")],
        "single echoes counted among the squares only": [("free = len(r) - len(count)", "free = len(r) - np.sum(count > 1)")],
        "counts elements by the largest number": [("free = len(r) - len(count)", "free = len(r) - int(element.max()) - 1"), ("free == 0", "free <= 0")],
        "variance returned": [("sigma = np.sqrt(left @ left / free)", "sigma = left @ left / free")],
    },
}
