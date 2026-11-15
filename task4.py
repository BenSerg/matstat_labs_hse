import numpy as np
from scipy.stats import kurtosis, skew
np.random.seed(42)
x = np.random.uniform(size=5000)

print(np.mean(x))
print(np.median(x))

print(np.var(x, ddof=1))
print(np.var(x, ddof=0))

print(np.std(x, ddof=1))
print(np.std(x, ddof=0))

print(skew(x, bias=False))
print(kurtosis(x, bias=False, fisher=False))