# Own derivation: count stamp foldings (1 x n strip, unit segments, all stacked on one unit)
# A folded state = permutation (bottom->top) of segments 0..n-1; crease i joins seg i and i+1,
# creases alternate ends (right end for even i, left for odd i). Valid iff creases at the same end are
# pairwise non-crossing (nested or disjoint) -- this is the 1-D taco-taco condition.
import itertools, sys
def valid(pos, n):
    for end in (0,1):
        cs=[(min(pos[i],pos[i+1]),max(pos[i],pos[i+1])) for i in range(n-1) if i%2==end]
        for a,b in itertools.combinations(cs,2):
            if a[0]<b[0]<a[1]<b[1] or b[0]<a[0]<b[1]<a[1]: return False
    return True
for n in range(1,10):
    tot=0; top=0
    for perm in itertools.permutations(range(n)):
        pos=[0]*n
        for z,s in enumerate(perm): pos[s]=z
        if valid(pos,n):
            tot+=1
            if perm[-1]==0: top+=1
    print(n,tot,top)
