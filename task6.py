import numpy as np
from scipy.stats import norm, t

def mean_ci(x, type: str, q=0.95, a=None, b=None):
	mean_x = np.mean(x)
	std_x = np.std(x, ddof=1)
	n = len(x)
	match type:
		case "normal":
			margin = std_x / np.sqrt(n) * norm.ppf((1 + q) / 2)
		case "student":
			margin = std_x / np.sqrt(n) * t.ppf((1 + q) / 2, df=n - 1)
		case "hh":
			margin = (b - a) * (np.sqrt(-np.log((1 - q) / 2) / (2 * n)) - 1 / (6 * n))
	return mean_x - margin, mean_x + margin
