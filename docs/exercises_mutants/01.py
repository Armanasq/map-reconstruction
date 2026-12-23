"""Mistakes that the test of Chapter 1's programming exercise has to catch (docs/tools/check_exercises.py)."""
MUTANTS = {
    "returns-needed": {
        "bias forgotten": [("(target**2 - bias**2)", "target**2")],
        "bias taken off the target, not off its square": [("(target**2 - bias**2)", "(target - bias) ** 2")],
        "rounded down": [("math.ceil(", "math.floor(")],
        "rounded to the nearest": [("math.ceil(", "round(")],
        "unreachable target not seen": [("    if target <= bias:\n        return math.inf\n", "")],
        "target equal to the bias": [("target <= bias", "target < bias")],
        "error taken to fall with N, not with its root": [("sigma**2 / (target**2 - bias**2)", "sigma / math.sqrt(target**2 - bias**2)")],
    },
}
