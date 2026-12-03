"""nd_math_folds (3 Dec 2026) -- information content of a top view of a folded grid sheet (MATHEMATICAL_ANALYSIS.md s.6).

Re-uses the enumeration of studies/nd_fold_grid.py (k axis-aligned all-layers simple folds of an N x N particle
sheet, any grid line, either side, over/under; states deduplicated up to translation) and adds, under a UNIFORM prior
over distinct folded states (an assumption, not a human fold distribution):
  P(ambiguous) by STATE   = probability that a randomly drawn state produces an observation shared with another state
                            (nd_fold_grid reports the share of distinct OBSERVATIONS that are ambiguous instead)
  H(state)                = log2(#states)
  H(state | obs)          = sum_o P(o) log2 |states(o)|   (uniform prior: posterior uniform over the observation's states)
  same for hidden POSITIONS (layer order ignored)
for O1 = silhouette only, O2 = silhouette + identity of the top particle in every cell (perfect tracker).
Also stamp foldings: log2 A000136(n) vs log2 of the count with the top stamp fixed (nd_fold_stamps.py output).
Usage: .venv/Scripts/python.exe -I studies/nd_math_folds.py      (~30 s; writes no files)
"""
import collections, math


def folds(state):
    xs = [s[0] for s in state]; ys = [s[1] for s in state]; zs = [s[2] for s in state]
    zmin, zmax = min(zs), max(zs)
    for axis in (0, 1):
        lo = min(xs) if axis == 0 else min(ys); hi = max(xs) if axis == 0 else max(ys)
        for c in range(lo, hi):
            for side in (0, 1):
                for over in (0, 1):
                    new = []
                    for (x, y, z) in state:
                        v = x if axis == 0 else y
                        mv = (v > c) if side else (v <= c)
                        if mv:
                            v2 = 2 * c + 1 - v
                            z2 = (zmax + 1 + (zmax - z)) if over else (zmin - 1 - (z - zmin))
                            new.append((v2, y, z2) if axis == 0 else (x, v2, z2))
                        else:
                            new.append((x, y, z))
                    yield new


def canon(state):
    cells = collections.defaultdict(list)
    for p, (x, y, z) in enumerate(state):
        cells[(x, y)].append((z, p))
    stacks = tuple(sorted((k, tuple(p for z, p in sorted(v))) for k, v in cells.items()))
    mx = min(k[0] for k, _ in stacks); my = min(k[1] for k, _ in stacks)
    return tuple(((k[0] - mx, k[1] - my), v) for k, v in stacks)


def analyse(N, K):
    init = tuple((i, j, 0) for i in range(N) for j in range(N))
    level = {canon(init): init}; rows = []
    for k in range(1, K + 1):
        nxt = {}
        for st in level.values():
            for s2 in folds(st):
                c = canon(s2)
                if c not in nxt:
                    nxt[c] = s2
        level = nxt
        O1 = collections.defaultdict(set); O2 = collections.defaultdict(set); O2pos = collections.defaultdict(set)
        state_obs2 = {}
        for c in level:
            sil = tuple(kk for kk, _ in c); top = tuple((kk, v[-1]) for kk, v in c)
            pos = frozenset((p, kk) for kk, v in c for p in v)
            O1[sil].add(c); O2[top].add(c); O2pos[top].add(pos); state_obs2[c] = top
        S = len(level)
        Hs = math.log2(S)
        H1 = sum(len(v) / S * math.log2(len(v)) for v in O1.values())
        H2 = sum(len(v) / S * math.log2(len(v)) for v in O2.values())
        amb_state = sum(len(v) for v in O2.values() if len(v) > 1) / S
        amb_obs = sum(1 for v in O2.values() if len(v) > 1) / len(O2)
        # positions: number of distinct position maps per observation, weighted by states
        Hpos = 0.0; amb_pos_state = 0
        for top, states in O2.items():
            npos = len(O2pos[top])
            # uniform over states -> distribution over position maps
            cnt = collections.Counter(frozenset((p, kk) for kk, v in c for p in v) for c in states)
            w = len(states) / S
            Hpos += w * -sum(n / len(states) * math.log2(n / len(states)) for n in cnt.values())
            if npos > 1:
                amb_pos_state += len(states)
        rows.append((N, k, S, Hs, H1, H2, amb_obs, amb_state, Hpos, amb_pos_state / S))
        print(f"N={N} k={k}: states {S:7d}  H(state) {Hs:5.2f} bits | silhouette: H(state|obs) {H1:5.2f} | "
              f"sil+top IDs: H(state|obs) {H2:4.2f} bits, ambiguous obs {amb_obs:.2f}, ambiguous by state {amb_state:.2f} | "
              f"hidden positions: H {Hpos:.3f} bits, ambiguous by state {amb_pos_state/S:.2f}", flush=True)
    return rows


def main():
    for N, K in ((6, 4), (8, 3), (15, 2)):
        analyse(N, K)
    a136 = [1, 2, 6, 16, 50, 144, 462, 1392, 4536]
    top = [1, 1, 2, 4, 10, 24, 66, 174, 504]          # nd_fold_stamps.py output (top stamp fixed)
    print("stamp strips: n, log2 A000136(n), log2 count with top fixed, bits removed by seeing the top stamp")
    for n, (a, t) in enumerate(zip(a136, top), 1):
        print(f"   n={n}: {math.log2(a):5.2f}  {math.log2(t):5.2f}  {math.log2(a) - math.log2(t):4.2f}")


if __name__ == "__main__":
    main()
