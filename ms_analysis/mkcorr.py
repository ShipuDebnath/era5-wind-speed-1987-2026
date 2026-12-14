import numpy as np
from scipy import stats
def mk_ts(y, t):
    """Theil-Sen slope per decade and Mann-Kendall p with lag-1 variance correction (same as the main analysis)."""
    y = np.asarray(y, float); t = np.asarray(t, float); ok = np.isfinite(y); y, t = y[ok], t[ok]; n = len(y)
    S = sum(np.sign(y[j] - y[i]) for i in range(n - 1) for j in range(i + 1, n))
    sl = stats.theilslopes(y, t).slope; res = y - sl * (t - t.mean()); res = res - res.mean()
    r1 = max(0.0, np.sum(res[1:] * res[:-1]) / np.sum(res ** 2))
    var = n * (n - 1) * (2 * n + 5) / 18 * (1 + 2 * (1 - 1 / n) * r1)
    Z = (S - np.sign(S)) / np.sqrt(var)
    return 10 * sl, 2 * stats.norm.sf(abs(Z))
