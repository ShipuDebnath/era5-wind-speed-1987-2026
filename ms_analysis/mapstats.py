import numpy as np
from scipy import stats
def mk_ts_grid(A, t):
    """A (n, P) -> Theil-Sen slope per decade and MK p (lag-1 corrected), NaN-safe by requiring all finite."""
    n, P = A.shape; ok = np.all(np.isfinite(A), 0); sl = np.full(P, np.nan, np.float32); pv = np.full(P, np.nan)
    X = A[:, ok]; Pk = X.shape[1]
    if Pk == 0: return sl, pv
    S = np.zeros(Pk)
    for i in range(n - 1): S += np.sum(np.sign(X[i + 1:] - X[i]), 0)
    var0 = n * (n - 1) * (2 * n + 5) / 18
    ii, jj = np.triu_indices(n, 1); dt = (t[jj] - t[ii])[:, None]
    s = np.empty(Pk, np.float32)
    for c in range(0, Pk, 20000):
        s[c:c + 20000] = np.median((X[jj, c:c + 20000] - X[ii, c:c + 20000]) / dt, 0)
    res = X - s[None] * (t - t.mean())[:, None]; res -= res.mean(0)
    r1 = np.sum(res[1:] * res[:-1], 0) / np.maximum(np.sum(res ** 2, 0), 1e-12)
    var = var0 * (1 + 2 * (1 - 1 / n) * np.clip(r1, 0, None))
    Z = np.where(S > 0, (S - 1) / np.sqrt(var), np.where(S < 0, (S + 1) / np.sqrt(var), 0))
    sl[ok] = s * 10; pv[ok] = 2 * stats.norm.sf(np.abs(Z))
    return sl, pv
def fdr(p, a=0.10):
    ok = np.isfinite(p); ps = p[ok]; o = np.sort(ps); n = ps.size
    out = np.zeros(p.shape, bool)
    if n == 0: return out
    pas = o <= a * np.arange(1, n + 1) / n
    if pas.any(): out[ok] = ps <= o[np.max(np.nonzero(pas)[0])]
    return out
