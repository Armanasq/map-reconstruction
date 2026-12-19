"""Print a reader's numbers beside the book's, for the exercise.py file of each chapter."""


def compare(rows, title=""):
    """rows: (what, yours, book's, tolerance, unit). A row agrees when |yours - book's| <= tolerance.
    Prints one line per row and 'all agree' or the number that differ; returns True when all agree."""
    print(title)
    bad = 0
    for what, mine, book, tol, unit in rows:
        ok = mine is not None and abs(mine - book) <= tol
        bad += not ok
        m = "not run" if mine is None else f"{mine:.6g}"
        print(f"  {'agree ' if ok else 'DIFFER'}  {what:<46} yours {m:>12}   book {book:<10.6g} {unit:<4} (within {tol:g})")
    print("all agree" if not bad else f"{bad} of {len(rows)} differ")
    return not bad
