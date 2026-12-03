# Own derivation: ambiguity of hidden state given a top view, for sequences of k "simple folds"
# of an N x N particle sheet (cell = particle). Fold: choose an axis-aligned line at half-integer
# coordinate crossing the current silhouette, a side to move, and over (flap on top) / under.
# The WHOLE stack on that side is reflected (simple fold). z order is global.
# Observation models:
#  O1 = silhouette only (set of occupied cells)
#  O2 = silhouette + identity of top particle in each cell (perfect tracker of visible surface)
# For each observation we count distinct full states (per-cell ordered stacks = positions+layer order)
# and distinct hidden-position maps (ignoring order).
import sys, itertools, collections
N=int(sys.argv[1]); K=int(sys.argv[2])
init=tuple((i,j,0) for i in range(N) for j in range(N))  # particle p=(i*N+j) -> (x,y,z)
def folds(state):
    xs=[s[0] for s in state]; ys=[s[1] for s in state]
    zs=[s[2] for s in state]; zmin,zmax=min(zs),max(zs)
    for axis in (0,1):
        lo=min(xs) if axis==0 else min(ys); hi=max(xs) if axis==0 else max(ys)
        for c in range(lo,hi):            # line at c+0.5
            for side in (0,1):
                for over in (0,1):
                    new=[]
                    for (x,y,z) in state:
                        v = x if axis==0 else y
                        mv = (v>c) if side else (v<=c)
                        if mv:
                            v2=2*c+1-v
                            z2 = (zmax+1+(zmax-z)) if over else (zmin-1-(z-zmin))
                            new.append((v2,y,z2) if axis==0 else (x,v2,z2))
                        else: new.append((x,y,z))
                    yield new
def canon(state):
    cells=collections.defaultdict(list)
    for p,(x,y,z) in enumerate(state): cells[(x,y)].append((z,p))
    stacks=tuple(sorted((k,tuple(p for z,p in sorted(v))) for k,v in cells.items()))
    # normalise translation
    mx=min(k[0] for k,_ in stacks); my=min(k[1] for k,_ in stacks)
    return tuple(((k[0]-mx,k[1]-my),v) for k,v in stacks)
level={canon(init):init}
for k in range(1,K+1):
    nxt={}
    for st in level.values():
        for s2 in folds(st):
            c=canon(s2)
            if c not in nxt:
                # renormalise z to ranks to keep numbers small
                nxt[c]=s2
    level=nxt
    O1=collections.defaultdict(set); O2=collections.defaultdict(set); O2pos=collections.defaultdict(set)
    hidden_frac=[]
    for c in level:
        sil=tuple(k for k,_ in c)
        top=tuple((kk,v[-1]) for kk,v in c)
        O1[sil].add(c); O2[top].add(c)
        pos=frozenset((p,kk) for kk,v in c for p in v)
        O2pos[top].add(pos)
        hidden_frac.append(sum(len(v)-1 for _,v in c)/(N*N))
    def stats(d):
        sz=[len(v) for v in d.values()]
        amb=sum(1 for v in sz if v>1)
        return len(d), max(sz), sum(sz)/len(sz), amb/len(sz)
    print(f"N={N} k={k}: distinct states={len(level)}, mean hidden fraction={sum(hidden_frac)/len(hidden_frac):.2f}")
    print("  O1 silhouette: #obs=%d max states/obs=%d mean=%.2f frac ambiguous=%.2f"%stats(O1))
    print("  O2 sil+top IDs: #obs=%d max states/obs=%d mean=%.2f frac ambiguous=%.2f"%stats(O2))
    print("  O2 hidden POSITIONS (ignoring order): #obs=%d max=%d mean=%.2f frac ambiguous=%.2f"%stats(O2pos))
