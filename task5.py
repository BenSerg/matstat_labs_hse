import numpy as np


def bootci(est, x, B=1000, p=95):
	vals = np.array([est(np.random.choice(x, len(x), replace=True)) for _ in range(B)])
	return np.percentile(vals, [(100 - p) / 2, (100 + p) / 2])
