# Runs one step of a walkthrough. The same file runs on the course machine (tools/walk.py, which records the expected results) and
# in the reader's browser, so both are judged by the same code.
import ast, contextlib, copy, html, io, json, traceback
import numpy as np


def _value(v, names=None):
    """What the page shows of a variable. Arrays: some rows and columns with their positions, or with `names` for the columns."""
    if isinstance(v, np.ndarray) and 0 < v.ndim <= 2:
        kind = {"b": "True or False", "i": "whole numbers", "u": "whole numbers", "f": "numbers"}.get(v.dtype.kind, str(v.dtype))     # int32 or int64 depends on the machine
        n = v.shape[-1]
        at = list(range(n)) if n <= 4 or names else [0, 1, 2, n - 2, n - 1] if v.ndim == 1 else [0, 1, 2, 3]
        A = np.atleast_2d(v)[:4, at]; rows = [[_text(x) for x in r] for r in A]
        return dict(shape=list(v.shape), kind=kind, rows=rows, cols=list(names) if names else at, more=bool(v.ndim == 2 and v.size > A.size))
    if isinstance(v, np.ndarray):
        return dict(shape=list(v.shape), kind=str(v.dtype), text=_text(v[()]) if v.ndim == 0 else "")
    if isinstance(v, (bool, np.bool_, int, np.integer)):
        return dict(text=str(v))
    if isinstance(v, (float, np.floating)):
        return dict(text=f"{v:.4g}")
    return dict(text=type(v).__name__)


def _text(x):
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    t = f"{x:.3f}"
    return t[1:] if t.startswith("-") and not t.strip("-0.") else t          # no -0.000


def _truth(expr, ns):
    try:
        return bool(eval(expr, ns))
    except Exception:
        return False


def _tidy(e, code):
    line = next((f.lineno for f in reversed(traceback.extract_tb(e.__traceback__)) if f.filename == "<you>"), getattr(e, "lineno", None))
    text = f"{type(e).__name__}: {e.msg if isinstance(e, SyntaxError) else e}"
    return html.escape((f"Line {line}: " if line else "") + text, quote=False)      # "<lambda>" is text, not a tag


def _short(text, most=6000):
    return text if len(text) <= most else text[:most] + f"\n... and {len(text) - most:,} more characters"


def run(step, code, ns):
    """step: dict with show, checks [(expr, message)], hints [(expr, message)], look [name, or (name, column names)], draw (expr).
    Checks and hints may use _code (what was typed), _out (what it printed) and _error. Returns a dict; changes ns."""
    out, result = io.StringIO(), dict(ok=False, out="", say="", look=[], draw=None)
    for n, v in list(ns.items()):                         # the reader's own copies: P -= p must not change P for the next run
        if isinstance(v, np.ndarray):
            ns[n] = v.copy()
        elif isinstance(v, (list, dict)) and not n.startswith("_"):
            ns[n] = copy.deepcopy(v)
    with contextlib.redirect_stdout(out):
        try:
            if any(isinstance(n, ast.Constant) and n.value is Ellipsis for n in ast.walk(ast.parse(code, "<you>"))):
                result["say"] = "There is still a gap (...) to fill in."; return result
            ns["_code"] = code; exec(compile(code, "<you>", "exec"), ns)
        except (Exception, SystemExit) as e:
            ns["_error"] = f"{type(e).__name__}: {e}"
            hint = next((m for x, m in step.get("hints", []) if _truth(x, ns)), "")
            result.update(say=_tidy(e, code) + (". " + hint if hint else ""), out=_short(out.getvalue())); return result
        ns["_error"], ns["_out"], crash, failed = "", out.getvalue(), "", None
        for x, m in step.get("checks", []):
            try:
                if not bool(eval(x, ns)):
                    failed = m
            except Exception as e:                        # the reader's function broke while it was being tested
                failed = m; ns["_error"] = f"{type(e).__name__}: {e}"; yours = any(f.filename == "<you>" for f in traceback.extract_tb(e.__traceback__))
                crash = _tidy(e, code) + ". " if yours else ""
                if isinstance(e, NameError) and not yours and e.name:
                    failed = f"Your code does not define <code>{e.name}</code>, and this step asks for that name."; break
            if failed is not None:
                break
        if failed is None and step.get("show"):
            try:
                exec(compile(step["show"], "<show>", "exec"), ns)
            except Exception as e:                        # right numbers in a form the rest cannot use, a list or an extra dimension
                failed = f"The numbers are right, but the lines that print the result cannot use them ({_tidy(e, code)}). Compare the shapes with the expected result."
    result["out"] = _short(out.getvalue())
    result["look"] = [dict(name=n, **_value(ns[n], cols)) for n, cols in ((q, None) if isinstance(q, str) else q for q in step.get("look", [])) if n in ns]
    if step.get("draw"):
        try:
            result["draw"] = json.loads(json.dumps(eval(step["draw"], ns), default=lambda a: np.round(np.asarray(a, float), 3).tolist(), allow_nan=False))       # the browser cannot read NaN
        except Exception:
            pass
    result["ok"] = failed is None
    result["say"] = step.get("done", "") if failed is None else crash + next((m for x, m in step.get("hints", []) if _truth(x, ns)), failed)
    return result
