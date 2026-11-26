"""Experimental designs: full and fractional two-level factorials, filtered by validity rules.

A fractional design 2^(k-p) is given by k-p base factors plus p generators. For example,
{"F12": "F1*F2*F4*F5*F10"} defines F12 as the product of those columns, coded -1 / +1.
The resolution is the length of the shortest word in the defining relation.
"""
import itertools
import numpy as np


def full_factorial(factors):
    """factors: list of names -> array (2^k, k) with -1/+1 entries."""
    return np.array(list(itertools.product([-1, 1], repeat=len(factors))))


def fractional_factorial(base, generators):
    """base: list of base factor names; generators: {name: "A*B*C"} -> (names, design matrix)."""
    D = full_factorial(base)
    names = list(base)
    cols = [D[:, i] for i in range(len(base))]
    for g, expr in generators.items():
        col = np.ones(len(D), int)
        for f in expr.split("*"):
            col = col * cols[names.index(f.strip())]
        names.append(g); cols.append(col)
    return names, np.stack(cols, 1)


def resolution(base, generators):
    """Length of the shortest word in the defining relation."""
    words = [frozenset([g] + [f.strip() for f in expr.split("*")]) for g, expr in generators.items()]
    group = set()
    for r in range(1, len(words) + 1):
        for combo in itertools.combinations(words, r):
            w = frozenset()
            for x in combo:
                w = w.symmetric_difference(x)
            group.add(w)
    return min(len(w) for w in group if w) if group else float("inf")


def to_configs(names, M, levels, base_config, make_name=None, validate=None):
    """Map design rows to Config objects. levels: {factor: (low_value_dict, high_value_dict)},
    where each dict holds Config field overrides. Invalid rows are returned separately."""
    import dataclasses
    valid, invalid = [], []
    for row in M:
        over = {}
        for f, s in zip(names, row):
            over.update(levels[f][0] if s < 0 else levels[f][1])
        tag = "".join(("+" if s > 0 else "-") for s in row)
        cfg = dataclasses.replace(base_config, **over, name=(make_name(names, row) if make_name else f"{base_config.name}_{tag}"))
        problems = validate(cfg) if validate else []
        (invalid if problems else valid).append((row, cfg, problems))
    return valid, invalid
