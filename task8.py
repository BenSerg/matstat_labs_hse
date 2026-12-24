import numpy as np
from scipy.stats import chi2

from task5 import bootci


def variance_ci(x, method="chi2", confidence=0.95, B=1000):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Нужна одномерная выборка хотя бы из двух конечных чисел")
    if not 0 < confidence < 1:
        raise ValueError("confidence должна быть между 0 и 1")

    if method == "chi2":
        df = x.size - 1
        alpha = (1 - confidence) / 2
        variance = df * x.var(ddof=1) / chi2.isf([alpha, 1 - alpha], df)
    elif method == "bootstrap":
        variance = bootci(lambda sample: sample.var(ddof=1), x, B, 100 * confidence)
    else:
        raise ValueError("Выберите 'chi2' или 'bootstrap'")

    return tuple(variance), tuple(np.sqrt(variance))
