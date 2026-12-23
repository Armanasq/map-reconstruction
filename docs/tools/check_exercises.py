"""Do the programming exercises work?  python docs/tools/check_exercises.py [--only 04 05] [--shard 1/2] [--show]   (from any folder)

An exercise on docs/NN-*/exercises.qmd is a heading with an id and three code blocks under it, in this order:

    ### 9. The logarithm near a half turn {#log-half-turn}
    statement
    ```{.python .starter}     imports, signature, docstring, body `...`
    ```{.python .test}        plain asserts; the reader pastes it under the starter in the same file
    <details><summary>Solution</summary>
    ```{.python .solution}    complete: imports and every function of the starter
    </details>

Other code on the page (a wrong program to repair, a table) uses ```python or ```text and is not run. The mistakes the test has to catch
stand in docs/exercises_mutants/NN.py. A mistake is a list of replacements in the solution, each old text occurring exactly once, or a
whole program as one string:

    MUTANTS = {"log-half-turn": {
        "divides by sin(theta) everywhere": [("if np.pi - th < 1e-3:", "if False:")],
        "returns zeros": "import numpy as np\\ndef log_so3(R):\\n    return np.zeros(3)\\n"}}

What is asked of every exercise: solution + test runs without error or warning; starter + test fails; every mutant + test fails. A failure
by SyntaxError, NameError or ImportError does not count: it says that the mutant or the starter is broken, not that the test is good. Each
program runs in its own process, in an empty folder, with one thread, 2 GB of address space and 60 s of processor time (waiting on a busy
machine does not count, up to 5 minutes), with recon3d importable and without the dataset. Printed output of a run is shown with --show.
--shard K/N runs the K-th of N parts of the chapters. Exit 1 on any fault. The checker tests itself first on an exercise made for that.
"""
import argparse, ast, os, re, resource, signal, subprocess, sys, tempfile, textwrap, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
SECONDS, BYTES, WORKERS, WIDTH = 60, 2 << 30, 4, 88
BROKEN = ("SyntaxError", "IndentationError", "NameError", "UnboundLocalError", "ImportError", "ModuleNotFoundError")
KINDS = ("starter", "test", "solution")
TOKEN = re.compile(r"^(?P<fence>`{3,})(?P<info>[^\n]*)\n(?P<body>.*?)^(?P=fence)[ \t]*$|^#{2,6} [^\n]*|<details|</details>", re.S | re.M)


def read(text):
    """The exercises of a page, {id: {kind: code}}, and what is wrong with their form."""
    found, faults, name, depth = {}, [], None, 0
    for m in TOKEN.finditer(text):
        if m[0].startswith("<"):
            depth += 1 if m[0] == "<details" else -1
            continue
        if m["fence"] is None:
            i = re.search(r"\{[^}]*#([\w-]+)", m[0]); name = i[1] if i else None
            continue
        kinds = [k for k in KINDS if re.search(rf"\.{k}\b", m["info"])]
        if not kinds:
            continue
        kind = kinds[0]
        if not m["info"].startswith("{.python ") or len(kinds) > 1:
            faults.append(f"write the block as ```{{.python .{kind}}}, not ```{m['info']}")
        if name is None:
            faults.append(f"a {kind} block without a heading that has an id"); continue
        parts = found.setdefault(name, {})
        if kind in parts:
            faults.append(f"{name}: a second {kind} block"); continue
        if len(parts) != KINDS.index(kind):
            faults.append(f"{name}: the order is starter, test, solution")
        if (depth > 0) != (kind == "solution"):
            faults.append(f"{name}: the {kind} must " + ("be folded in <details>" if kind == "solution" else "be visible, outside <details>"))
        parts[kind] = m["body"]
        faults += [f"{name}: {kind} line {n} has {len(line)} characters, {WIDTH} fit the page"
                   for n, line in enumerate(m["body"].splitlines(), 1) if len(line) > WIDTH]
    text_left = TOKEN.sub(lambda m: "" if m["fence"] else m[0], text)
    faults += [f"a {k} block that is indented or not closed" for k in KINDS if re.search(rf"`{{3,}}.*\.{k}\b", text_left)]
    for name, parts in found.items():
        faults += [f"{name}: no {k} block" for k in KINDS if k not in parts]
        if "starter" in parts and "solution" in parts:
            try:
                a, b = ({n.name: ast.unparse(n.args) for n in ast.parse(parts[k]).body if isinstance(n, ast.FunctionDef)}
                        for k in ("starter", "solution"))
            except SyntaxError as e:
                faults.append(f"{name}: does not parse: {e}"); continue
            if not a:
                faults.append(f"{name}: the starter defines no function")
            faults += [f"{name}: the solution's {f} is missing or has other arguments than the starter's" for f in a if b.get(f) != a[f]]
    return found, faults


def limits(seconds):
    resource.setrlimit(resource.RLIMIT_AS, (BYTES, BYTES)); resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 5))


def run(code, seconds=SECONDS):
    """(how it ended, what it printed, seconds). Ended: 'passed', 'timeout' or the name of the error."""
    keep = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "TMPDIR")}
    with tempfile.TemporaryDirectory(prefix="exercise_") as folder:
        Path(folder, "answer.py").write_text(code)
        env = keep | dict(PYTHONPATH=str(DOCS.parent), PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", MPLCONFIGDIR=folder, SPIRES_ROOT=folder + "/none",
                          OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        t = time.time()
        try:
            p = subprocess.run([sys.executable, "-W", "error", "answer.py"], cwd=folder, env=env, preexec_fn=lambda: limits(seconds),
                               capture_output=True, text=True, timeout=5 * seconds)
        except subprocess.TimeoutExpired:
            return "timeout", "", 5 * seconds
        t = time.time() - t
    if p.returncode == -signal.SIGXCPU:
        return "timeout", "", t
    if p.returncode == 0 and not p.stderr.strip():
        return "passed", p.stdout, t
    errors = re.findall(r"^([A-Za-z_][\w.]*)(?::|$)", p.stderr, re.M)
    return (errors[-1].split(".")[-1] if errors else f"exit {p.returncode}"), p.stdout + p.stderr, t


def mutate(solution, change):
    """The solution with one mistake put in, or what is wrong with the description of the mistake."""
    if isinstance(change, str):
        return change, None
    for old, new in change:
        if solution.count(old) != 1:
            return None, f"{old!r} occurs {solution.count(old)} times in the solution, not once"
        solution = solution.replace(old, new)
    return solution, None


def jobs(chapter, exercises, mutants):
    """Every program to run, as (chapter, exercise, role, code), and the faults found without running."""
    todo, faults = [], [f"mutants for {n}, which is not on the page" for n in mutants if n not in exercises]
    for name, parts in exercises.items():
        if len(parts) < 3:
            continue
        todo += [(chapter, name, role, parts[role] + "\n" + parts["test"]) for role in ("solution", "starter")]
        if not mutants.get(name):
            faults.append(f"{name}: no mutants in docs/exercises_mutants/{chapter}.py")
        for what, change in mutants.get(name, {}).items():
            code, wrong = mutate(parts["solution"], change)
            if wrong:
                faults.append(f"{name}, mutant '{what}': {wrong}")
            else:
                todo.append((chapter, name, f"mutant '{what}'", code + "\n" + parts["test"]))
    return todo, faults


def judge(role, ended, printed):
    """None if the program ended as it should, otherwise the fault."""
    tail = textwrap.indent("\n".join(printed.strip().splitlines()[-6:]), " " * 8)
    if role == "solution":
        return None if ended == "passed" else f"the solution fails its test: {ended}\n{tail}"
    if ended == "passed":
        return f"{role} passes the test"
    if ended == "timeout" or ended in BROKEN or ended.startswith("exit"):
        return f"{role} ends with {ended}, which says nothing about the test\n{tail}"


PAGE = '''
### 1. Mean {#mean}
```{.python .starter}
def mean(x):
    """Mean of a list."""
    ...
```
```{.python .test}
assert mean([1, 2, 6]) == 3
```
<details><summary>Solution</summary>
```{.python .solution}
def mean(x):
    return sum(x) / len(x)
```
</details>
'''


def self_test():
    """Each kind of fault is planted once and has to be found."""
    found, faults = read(PAGE); s = found["mean"]["solution"]; t = found["mean"]["test"]
    assert not faults and list(found["mean"]) == list(KINDS), faults
    todo, faults = jobs("00", found, {"mean": {"median": [("sum(x) / len(x)", "sorted(x)[1]")]}})
    assert not faults and [judge(r, *run(c)[:2]) for _, _, r, c in todo] == [None] * 3
    assert "passes" in judge("mutant 'same'", *run(s + t)[:2])
    assert "NameError" in judge("mutant 'typo'", *run(s.replace("sum", "sun") + t)[:2])
    assert "fails" in judge("solution", *run(s.replace("len(x)", "2") + t)[:2])
    assert "UserWarning" in judge("solution", *run("import warnings\nwarnings.warn('w')\n" + s + t)[:2])
    assert "MemoryError" in judge("solution", *run("x = bytearray(3 << 30)\n" + s + t)[:2])
    assert "timeout" in judge("starter", *run("while True: pass", seconds=1)[:2])
    assert "timeout" in judge("starter", *run("import time\ntime.sleep(60)", seconds=1)[:2])
    assert jobs("00", found, {})[1] and jobs("00", found, {"mean": {"x": [("nowhere", "")]}, "other": {}})[1][1:]
    for old, new in (("{#mean}", ""), ("<details><summary>Solution</summary>", ""), ("{.python .test}", "{.python .starter}"),
                     ("{.python .test}", "{.test}"), ("def mean(x):\n    return", "def mean(y):\n    return"), ("    ...\n", "    ...\n" + "#" * 89 + "\n"),
                     ("```{.python .test}\nassert mean([1, 2, 6]) == 3\n```", " ```{.python .test}\n assert mean([1, 2, 6]) == 3\n ```")):
        assert PAGE.count(old) == 1 and read(PAGE.replace(old, new))[1], f"not found: {old!r} -> {new!r}"


def main():
    a = argparse.ArgumentParser(); a.add_argument("--only", nargs="*", default=[]); a.add_argument("--show", action="store_true")
    a.add_argument("--shard", default="1/1"); a = a.parse_args(); k, n = map(int, a.shard.split("/"))
    if not 1 <= k <= n:
        sys.exit(f"--shard {a.shard}: K/N with 1 <= K <= N")
    self_test()
    chapters, faults, todo, slow = {}, {}, [], {}
    for page in sorted(DOCS.glob("[0-9][0-9]-*/exercises.qmd"))[k - 1::n]:
        nn = page.parent.name[:2]
        if a.only and nn not in a.only:
            continue
        exercises, wrong = read(page.read_text())
        source, space = DOCS / "exercises_mutants" / f"{nn}.py", {}
        if source.exists():
            exec(compile(source.read_text(), str(source), "exec"), space)
        if not exercises and not wrong and not source.exists():
            continue
        more, bad = jobs(nn, exercises, space.get("MUTANTS", {}))
        chapters[nn] = exercises; faults[nn] = wrong + bad; todo += more
    with ThreadPoolExecutor(WORKERS) as pool:
        for (nn, name, role, _), (ended, printed, t) in zip(todo, pool.map(lambda j: run(j[3]), todo)):
            fault = judge(role, ended, printed)
            if fault:
                faults[nn].append(f"{name}: {fault}")
            if role == "solution":
                slow[nn, name] = t
            if a.show:
                print(f"[{nn} {name}, {role}] {ended}, {t:.1f} s\n" + textwrap.indent("\n".join(printed.strip().splitlines()[-6:]), "    "))
    for nn, exercises in chapters.items():
        n = sum(1 for j in todo if j[0] == nn and j[2].startswith("mutant"))
        print(f"Chapter {nn}: {len(exercises)} programming exercises, {n} mutants, {len(faults[nn])} faults; "
              + ", ".join(f"{e} {slow[nn, e]:.1f} s" for e in exercises if (nn, e) in slow))
        for f in faults[nn]:
            print("   ", f)
    for nn in a.only:
        if nn not in chapters:
            print(f"Chapter {nn}: no programming exercises")
    bad = sum(map(len, faults.values()))
    print(f"{sum(map(len, chapters.values()))} programming exercises in {len(chapters)} chapters, {bad} faults"); sys.exit(bad > 0)


if __name__ == "__main__":
    main()
