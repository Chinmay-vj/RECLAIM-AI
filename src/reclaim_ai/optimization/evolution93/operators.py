"""Real bounded variation and constrained NSGA-II environmental selection."""
from time import perf_counter as clock
import numpy as np
from ..baseline import require


def rank(f, cv):
    n = len(f)
    require(f.ndim == 2 and cv.shape == (n,) and np.isfinite(f).all()
            and np.isfinite(cv).all() and (cv >= 0).all(), 'Invalid fitness')
    ok = np.flatnonzero(cv == 0)
    a = f[ok]
    le = np.ones((len(a), len(a)), bool)
    for v in a.T:
        le &= v[:, None] <= v
    dom = le & ~le.T
    count = dom.sum(0)
    r = np.empty(n, int)
    level = 0
    while len(ids := np.flatnonzero(count == 0)):
        r[ok[ids]] = level
        count[ids] = -1
        count -= dom[ids].sum(0)
        level += 1
    bad = cv > 0
    r[bad] = level + np.unique(cv[bad], return_inverse=True)[1]
    return r


def crowd(f, r):
    result = np.zeros(len(r))
    if not len(r):
        return result
    counts = np.bincount(r)
    end = counts.cumsum() - 1
    start = end - counts + 1
    result[counts[r] <= 2] = np.inf
    for v in f.T:
        order = np.lexsort((v, r))
        x = v[order]
        width = x[end] - x[start]
        good = width > 0
        result[order[start[good]]] = result[order[end[good]]] = np.inf
        mid = order[1:-1]
        # Boundary increments cannot change an infinite distance.
        result[mid] += (x[2:] - x[:-2]) / np.where(good, width, 1)[r[mid]] * good[r[mid]]
    return result


def survive(f, cv, n, rng, times):
    require(0 < n <= len(f), 'Invalid survivor count')
    start = clock()
    r = rank(f, cv)
    t = clock()
    times['sorting'] += t-start
    c = crowd(f, r)
    c[cv > 0] = 0
    times['crowding'] += clock()-t
    ids = np.lexsort((rng.random(len(r)), -c, r))[:n]
    times['survival_inclusive'] += clock()-start
    return ids, r[ids], c[ids]


def tournament(r, c, a, b, coin):
    win = (r[a] < r[b]) | ((r[a] == r[b]) & ((c[a] > c[b]) | ((c[a] == c[b]) & coin)))
    return np.where(win, a, b)


def bounded(x):
    require(np.isfinite(x).all() and (x >= -1e-13).all() and (x <= 1+1e-13).all(), 'Variation overflow')
    return np.clip(x, 0, 1)


def sbx(a, b, rng, probability, eta):
    low, high = np.minimum(a,b), np.maximum(a,b)
    gap = high-low
    change = ((rng.random((len(a),1)) < probability) &
              (rng.random(a.shape) < .5) & (gap > 1e-14))
    u = rng.random(a.shape)
    def spread(distance):
        beta = 1 + 2*distance/np.where(change,gap,1)
        alpha = 2-beta**(-eta-1)
        q = u*alpha
        return np.where(q <= 1,q,1/(2-q))**(1/(eta+1))
    left = (a+b-gap*spread(low))/2
    right = (a+b+gap*spread(1-high))/2
    swap = rng.random(a.shape) < .5
    return bounded(np.vstack((np.where(change,np.where(swap,left,right),a),
                              np.where(change,np.where(swap,right,left),b))))


def mutate(x, rng, probability, eta):
    u = rng.random(x.shape)
    d = np.where(u < .5, x, 1-x)
    v = 2*np.minimum(u,1-u)
    shift = 1-(v+(1-v)*(1-d)**(eta+1))**(1/(eta+1))
    return bounded(x+np.where(rng.random(x.shape)<probability,np.where(u<.5,-shift,shift),0))


def offspring(x, r, c, rng, times, pc=.9, pm=None, eta=15., mutation_eta=20.):
    n,d = x.shape
    a,b = rng.integers(n,size=(2,n))
    parents = x[tournament(r,c,a,b,rng.random(n)<.5)]
    t = clock()
    y = sbx(*np.split(parents,2),rng,pc,eta)
    times['crossover'] += clock()-t
    t = clock()
    z = mutate(y,rng,1/d if pm is None else pm,mutation_eta)
    times['mutation'] += clock()-t
    return z
