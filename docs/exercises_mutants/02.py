"""Mistakes that the tests of Chapter 2's programming exercises have to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "record-differences": {
        "NaN passes": [("if not abs(a - b) <= limit:", "if abs(a - b) > limit:")],
        "shortcut by == at the top": [("        if isinstance(a, dict) and isinstance(b, dict):", "        if a == b and type(a) is type(b):\n            return\n        if isinstance(a, dict) and isinstance(b, dict):")],
        "only the keys of the first record": [("a.keys() | b.keys()", "a.keys()")],
        "only the keys that both have": [("a.keys() | b.keys()", "a.keys() & b.keys()")],
        "true taken for a number": [(" and not isinstance(x, bool)", "")],
        "whole and decimal numbers kept apart": [("elif number(a) and number(b):", "elif number(a) and type(a) is type(b):")],
        "lists of different length cut to the shorter": [(" and len(a) == len(b):", ":")],
        "tolerance does not reach into lists": [("[*path, str(i)], limit)", "[*path, str(i)], 0)")],
        "relative tolerance": [("<= limit:", "<= limit * abs(a):")],
        "one tolerance for every number": [("tolerance.get(key, 0)", "max(tolerance.values())")],
        "stops at the top level": "def differences(a, b, tolerance):\n    return [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]\n",
    },
    "audit-folder": {
        "sizes only": [("there[name].stat().st_size == size and digest(there[name]) == known", "there[name].stat().st_size == size")],
        "every file read, whatever its size": [("there[name].stat().st_size == size and digest(there[name]) == known", "digest(there[name]) == known")],
        "whole file in memory": [("            return hashlib.file_digest(f, \"sha256\").hexdigest()", "            return hashlib.sha256(f.read()).hexdigest()")],
        "subfolders left out": [("folder.rglob", "folder.glob")],
        "moved files reported as missing": [("if found else \"missing\"", "if False else \"missing\"")],
        "new files not reported": [(" | {name: \"new\" for names in extra.values() for name in names}", "")],
        "a listed twin taken for the moved file": [("sorted(there.keys() - listed.keys())", "sorted(there.keys())")],
        "same size taken for the same content": [("extra.setdefault((size, digest(there[name])), [])", "extra.setdefault(size, [])"), ("extra.get(content)", "extra.get(content[0])")],
    },
}
