"""Chapter 42: every check the course ran, read from its records.

    python -W error -m labs.ch42.ledger [OUT.json]

A check is a dictionary in a record under results/ whose key is a check name (one or two capitals and a number, with
an optional letter, such as K1, C1b, PB2) and which holds a boolean PASS. A check that occurs more than once in a
record (once per camera, say) counts as failed there if any instance failed. A few records store a check as a bare boolean
(S2: false) instead. Those are not in the counts; plain_checks() reads them and they are listed apart (see History). Records of diagnostic runs (file names starting with 'diag') are listed apart:
their checks test hypotheses, not the method.
History: the first run kept the last value of each check name in a record; Chapter 9's P2 occurs once per camera
and the last instance passed, so the ledger missed a failure that K1 expected. K1 found it.
Found 22 Dec 2026: checks stored as bare booleans were missed without a word, among them two failures, Chapter 2's S2 in the
full runs of sphere.py and fix_sphere.py. The hand list lacks S2 as well, so K1 could not find it. The counts are kept as
published; the record now has `plain_booleans`, and the command prints it.
Known answer, written before the first run: the failed checks the chapters' state pages report, listed by hand in
EXPECTED below. Every one with a record must appear as failed in the ledger, and every failed check in a full-run
record of the ledger must be in EXPECTED or be reported as a finding.
"""
import json, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = re.compile(r"[A-Z]{1,2}\d+[a-z]?")
EXPECTED = {3: ["R2", "L1"], 4: ["I1"], 5: ["T1"], 6: ["F1"], 7: ["C2"], 8: ["D1"], 9: ["P0", "P2"], 10: ["V2"], 11: ["T2", "T3"],
            12: ["G1"], 17: ["R1"], 18: ["T2"], 20: ["S1", "S3", "A1"], 23: ["B3", "B4"], 24: ["C1"], 30: ["C2", "S1"],
            31: ["J1", "J2", "F1"], 36: ["G1"]}


def checks(d, out, path=()):
    if isinstance(d, dict):
        if path and NAME.fullmatch(path[-1]) and isinstance(d.get("PASS"), bool):
            out[path[-1]] = out.get(path[-1], True) and d["PASS"]          # failed if any instance fails
        for k, v in d.items():
            checks(v, out, path + (str(k),))
    return out


def plain_checks(d, out):
    """Checks stored as a bare boolean under a check name, at any depth, lists included; failed if any instance fails."""
    for k, v in d.items() if isinstance(d, dict) else enumerate(d) if isinstance(d, list) else ():
        if isinstance(v, bool) and NAME.fullmatch(str(k)):
            out[k] = out.get(k, True) and v
        plain_checks(v, out)
    return out


def kind(f):
    parts = f.relative_to(ROOT).parts                          # a folder of cause tests or repairs holds no run of record
    return "diag" if any(p.startswith(("diag", "fix")) for p in parts) else "smoke" if "smoke" in str(f) else "full"


def main(out=None):
    rows, plain = [], []
    for f in sorted((ROOT / "results").glob("ch*/**/*.json")):
        if f.name.startswith("run") or f.name.endswith("run.json"):
            continue
        try:
            d = json.loads(f.read_text()); c = checks(d, {})
        except json.JSONDecodeError:
            continue
        ch = int(re.match(r"ch(\d+)", f.relative_to(ROOT / "results").parts[0]).group(1))
        for k, v in c.items():
            rows.append(dict(chapter=ch, file=str(f.relative_to(ROOT)), kind=kind(f), check=k, PASS=v))
        plain += [dict(chapter=ch, file=str(f.relative_to(ROOT)), kind=kind(f), check=k, PASS=v) for k, v in plain_checks(d, {}).items() if k not in c]
    by = defaultdict(lambda: defaultdict(set))
    for r in rows:
        by[(r["chapter"], r["kind"])]["fail" if not r["PASS"] else "pass"].add(r["check"])
    summary = {}
    for (ch, kd), v in sorted(by.items()):
        summary.setdefault(ch, {})[kd] = dict(passed=sorted(v["pass"]), failed=sorted(v["fail"]))
    failed_any = {ch: set().union(*(set(s["failed"]) for s in d.values())) for ch, d in summary.items()}
    missing = {ch: [c for c in cs if c not in failed_any.get(ch, set())] for ch, cs in EXPECTED.items()}
    missing = {k: v for k, v in missing.items() if v}
    extra = {ch: sorted(set(d.get("full", {}).get("failed", [])) - set(EXPECTED.get(ch, []))) for ch, d in summary.items()}
    extra = {k: v for k, v in extra.items() if v}
    res = dict(records=len({r["file"] for r in rows}), checks=len(rows), chapters=summary, expected_not_found=missing,
               failed_in_full_not_expected=extra, K1=dict(PASS=not missing), plain_booleans=plain)
    print(f"{res['records']} records, {res['checks']} check values; K1 (every expected failure found): {res['K1']['PASS']}")
    print("expected but not found as failed:", missing or "none"); print("failed in a full run but not expected:", extra or "none")
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    p = main(sys.argv[1] if len(sys.argv) > 1 else None)["plain_booleans"]
    print(f"not counted above, stored as bare booleans: {len(p)}; failed:", [f"{r['file']}: {r['check']}" for r in p if not r["PASS"]] or "none")
