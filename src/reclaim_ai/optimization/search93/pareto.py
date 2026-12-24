"""Exact first fronts on finite minimization coordinates. Equal vectors survive."""
from bisect import bisect_left
import numpy as np


def front(f):
    f = np.asarray(f, dtype=float)
    if f.ndim != 2 or not 1 <= f.shape[1] <= 4 or not np.isfinite(f).all():
        raise ValueError('Expected finite N by 1..4 objectives')
    n, d = f.shape
    if not n:
        return np.empty(0, dtype=int)
    if d == 1:
        return np.flatnonzero(f[:,0] == f[:,0].min())
    order = np.lexsort(f.T[::-1])
    a = f[order]
    start = np.r_[True, (a[1:] != a[:-1]).any(axis=1)]
    u = a[start]
    if d == 2:
        keep = u[:,1] < np.r_[np.inf, np.minimum.accumulate(u[:-1,1])]
    else:
        # Earlier distinct lexicographic rows cannot be worse in column zero.
        # Prefix minima over the middle coordinate(s) certify dominance.
        y = np.searchsorted(np.unique(u[:,1]), u[:,1])+1
        keep = np.zeros(len(u), bool)
        size = int(y.max())+1
        if d == 3:
            tree = [float('inf')]*size
            for j,(key,v) in enumerate(zip(y.tolist(),u[:,2].tolist())):
                k = key
                while k and tree[k] > v:
                    k -= k & -k
                if k:
                    continue
                keep[j] = True
                k = key
                while k < size:
                    if tree[k] > v:
                        tree[k] = v
                    k += k & -k
        else:
            z = np.searchsorted(np.unique(u[:,2]),u[:,2])+1
            top = int(z.max())+1
            table = {}
            for j,(a1,a2,v) in enumerate(zip(y.tolist(),z.tolist(),u[:,3].tolist())):
                k = a1
                dominated = False
                while k and not dominated:
                    l = a2
                    while l:
                        if table.get((k,l),np.inf) <= v:
                            dominated = True
                            break
                        l -= l & -l
                    k -= k & -k
                if dominated:
                    continue
                keep[j] = True
                k = a1
                while k < size:
                    l = a2
                    while l < top:
                        table[k,l] = min(v,table.get((k,l),np.inf))
                        l += l & -l
                    k += k & -k
    return order[keep[np.cumsum(start)-1]]


def hypervolume(f, ref=1.1):
    """Exact 2D or 3D union by an x sweep over a dynamic yz staircase."""
    f = np.asarray(f, float)
    if f.ndim != 2 or f.shape[1] not in (2,3) or not np.isfinite(ref) or np.any(f >= ref):
        raise ValueError('A strictly worse finite reference is required')
    u = f[front(f)]
    if not len(u):
        return 0.
    if u.shape[1] == 2:
        return float(np.diff(np.r_[u[:,0],ref]) @ (ref-u[:,1]))
    ys,zs = [ref],[ref]
    area = volume = 0.
    prev = u[0,0]
    for x,y,z in u:
        volume += (x-prev)*area
        prev = x
        i = bisect_left(ys,y)
        if (i and zs[i-1] <= z) or (ys[i]==y and zs[i]<=z):
            continue
        ceiling = zs[i-1] if i else ref
        while ys[i]<ref and zs[i]>=z:
            area -= (ys[i+1]-ys[i])*(ceiling-zs[i])
            ys.pop(i)
            zs.pop(i)
        area += (ys[i]-y)*(ceiling-z)
        ys.insert(i,y)
        zs.insert(i,z)
    return float(volume+(ref-prev)*area)
