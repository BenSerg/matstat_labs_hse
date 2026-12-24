from bisect import bisect_left, bisect_right
from math import ceil, floor, inf, sqrt

from scipy.stats import beta, norm


def quantile_ci(x, q, method="exact", confidence=0.95):
    n = len(x)
    if not n or not (0 < q < 1 and 0 < confidence < 1):
        raise ValueError("Нужна непустая выборка и значения q и confidence между 0 и 1")

    a = (1 - confidence) / 2
    if method == "normal":
        m = n * q + 0.5  # поправка на непрерывность
        d = norm.isf(a) * sqrt(n * q * (1 - q))
        i, j = floor(m - d), ceil(m + d)
    elif method == "exact":
        k = range(1, n + 1)  # F(X_(r)) имеет распределение Beta(r, n + 1 - r)
        i = bisect_right(k, q, key=lambda r: beta.isf(a, r, n + 1 - r))
        j = bisect_left(k, q, key=lambda r: beta.ppf(a, r, n + 1 - r)) + 1
    else:
        raise ValueError("Выберите 'normal' или 'exact'")

    xs = [-inf, *sorted(x), inf]
    return xs[max(0, i)], xs[min(n + 1, j)]
