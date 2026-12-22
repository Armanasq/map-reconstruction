# Runs one step of a walkthrough. The same file runs on the course machine (tools/walk.py, which records the expected results) and
# in the reader's browser, so both are judged by the same code.
import ast, contextlib, io, json, traceback
import numpy as np


def _value(v):
    if isinstance(v, np.ndarray):
        head = v if v.ndim == 0 else v[tuple(slice(0, 4) for _ in range(v.ndim))]
        kind = "bool" if v.dtype == bool else str(v.dtype)
        rows = np.atleast_2d(head) if v.ndim <= 2 else None
        fmt = lambda x: str(bool(x)) if v.dtype == bool else str(int(x)) if v.dtype.kind in "iu" else f"{x + 0.0:.3f}"
        return dict(shape=list(v.shape), kind=kind, rows=[[fmt(x) for x in r] for r in rows] if rows is not None else None, more=bool(v.size > head.size))
    if isinstance(v, (bool, np.bool_, int, np.integer)):
        return dict(text=str(v))
    if isinstance(v, (float, np.floating)):
        return dict(text=f"{v:.4g}")
    return dict(text=type(v).__name__)


def _truth(expr, ns):
    try:
        return bool(eval(expr, ns))
    except Exception:
        return False


def _tidy(e, code):
    line = next((f.lineno for f in reversed(traceback.extract_tb(e.__traceback__)) if f.filename == "<you>"), getattr(e, "lineno", None))
    text = f"{type(e).__name__}: {e.msg if isinstance(e, SyntaxError) else e}"
    return (f"Line {line}: " if line else "") + text


def run(step, code, ns):
    """step: dict with show, checks [(expr, message)], hints [(expr, message)], look [names], draw (expr). Returns a dict; changes ns."""
    out, result = io.StringIO(), dict(ok=False, out="", say="", look=[], draw=None)
    with contextlib.redirect_stdout(out):
        try:
            if any(isinstance(n, ast.Constant) and n.value is Ellipsis for n in ast.walk(ast.parse(code, "<you>"))):
                result["say"] = "There is still a gap (...) to fill in."; return result
            ns["_code"] = code; exec(compile(code, "<you>", "exec"), ns)
        except Exception as e:
            ns["_error"] = f"{type(e).__name__}: {e}"
            hint = next((m for x, m in step.get("hints", []) if _truth(x, ns)), "")
            result.update(say=_tidy(e, code) + (". " + hint if hint else ""), out=out.getvalue()); return result
        ns["_error"], crash, failed = "", "", None
        for x, m in step.get("checks", []):
            try:
                if not bool(eval(x, ns)):
                    failed = m
            except Exception as e:                        # the reader's function broke while it was being tested
                failed = m; ns["_error"] = f"{type(e).__name__}: {e}"; crash = _tidy(e, code) + ". " if any(f.filename == "<you>" for f in traceback.extract_tb(e.__traceback__)) else ""
            if failed is not None:
                break
        if failed is None and step.get("show"):
            exec(compile(step["show"], "<show>", "exec"), ns)
    result["out"] = out.getvalue()
    result["look"] = [dict(name=n, **_value(ns[n])) for n in step.get("look", []) if n in ns]
    if step.get("draw"):
        try:
            result["draw"] = json.loads(json.dumps(eval(step["draw"], ns), default=lambda a: np.round(np.asarray(a, float), 3).tolist()))
        except Exception:
            pass
    result["ok"] = failed is None
    result["say"] = step.get("done", "") if failed is None else crash + next((m for x, m in step.get("hints", []) if _truth(x, ns)), failed)
    return result
