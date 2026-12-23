"""Print a reader's numbers beside the book's, for the exercise.py file of each chapter."""


def compare(rows, title=""):
    """rows: (what, yours, book's, tolerance, unit). A row agrees when |yours - book's| <= tolerance.
    Yours is None where nothing was computed: that row reads 'not run', and counts neither as agreeing nor as differing.
    Prints one line per row and a summary; returns True only when every row was computed and agrees."""
    print(title)
    bad = missing = 0
    for what, mine, book, tol, unit in rows:
        ok = mine is not None and abs(mine - book) <= tol
        missing += mine is None
        bad += mine is not None and not ok
        m = "not run" if mine is None else f"{mine:.6g}"
        print(f"  {'agree ' if ok else '      ' if mine is None else 'DIFFER'}  {what:<46} yours {m:>12}   book {book:<10.6g} {unit:<4} (within {tol:g})")
    if missing:
        print(f"{len(rows) - missing - bad} agree, {bad} differ, {missing} not run")
    else:
        print("all agree" if not bad else f"{bad} of {len(rows)} differ")
    return not bad and not missing
