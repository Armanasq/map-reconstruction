"""Mistakes that the tests of Chapter 40's programming exercises have to catch (docs/tools/check_exercises.py)."""

MUTANTS = {
    "ch40-slow": {
        "keeps every sweep": [("max(following, there - room)", "following")],
        "keeps the oldest that wait and drops the newest": "import numpy as np\n\ndef keep_up(arrive, cost, room):\n    kept, delay, ends = [], [], []\n    for k, (a, c) in enumerate(zip(arrive, cost)):\n"
            "        busy = [e for e in ends if e > a + 1e-9]\n        if len(busy) > room:\n            continue\n        ends.append(max(a, ends[-1] if ends else -np.inf) + c); kept.append(k); delay.append(ends[-1] - a)\n    return np.array(kept), np.array(delay)\n",
        "one place too many": [("there - room", "there - room - 1")],
        "one place too few": [("there - room", "there - room + 1")],
        "starts before the sweep is there": [("max(free, arrive[k])", "(free if free > -np.inf else arrive[0])")],
        "delay without the waiting": [("free - arrive[k]", "cost[k]")],
        "every sweep takes the first one's time": [("+ cost[k]", "+ cost[0]")],
        "a sweep that arrives just now is not seen": [("free + 1e-9", "free - 1e-9")],
        "a sweep is registered twice": [("following = k + 1", "following = k + (len(kept) > 1)")],
    },
    "ch40-fingerprint": {
        "only the settings": [("json.dumps([needs, trees]", "json.dumps([needs]")],
        "the text as it stands": [("trees.append(ast.dump(tree))", "trees.append(text)")],
        "docstrings count": [("ast.get_docstring(node) is not None", "False")],
        "every string is taken for a docstring": [("        trees.append(ast.dump(tree))", "        for n in ast.walk(tree):\n            if isinstance(n, ast.Constant) and isinstance(n.value, str):\n                n.value = ''\n        trees.append(ast.dump(tree))")],
        "nested docstrings forgotten": [("ast.walk(tree)", "tree.body")],
        "the first statement goes, docstring or not": [(" and ast.get_docstring(node) is not None", "")],
        "the order of the settings counts": [(", sort_keys=True", "")],
        "with line numbers": [("ast.dump(tree)", "ast.dump(tree, include_attributes=True)")],
        "only the first source": [("for text in sources:", "for text in sources[:1]:")],
        "hash() is different in every process, and too long": [("hashlib.sha256(text.encode()).hexdigest()[:16]", "str(hash(text))")],
    },
    "ch40-grid": {
        "without the range": [("reach * rate**2", "rate**2")],
        "without the push": [(" + push)", ")")],
        "rate not squared": [("rate**2", "rate")],
        "the arc's sagitta with 2 in place of 8": [("(8 * error)", "(2 * error)")],
        "one pose too few": [("max(most, 1.0))) + 1", "max(most, 1.0)))")],
        "rounded down": [("np.ceil", "np.floor")],
        "at rest a single pose": [("max(most, 1.0)", "most")],
        "without the root": [("np.sqrt((reach * rate**2 + push) / (8 * error))", "((reach * rate**2 + push) / (8 * error))")],
    },
}
