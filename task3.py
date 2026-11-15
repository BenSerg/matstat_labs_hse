import numpy as np

from scipy.optimize import minimize

def MLE(pdf, x, p0):
	return minimize(fun=lambda p: -np.sum([np.log(pdf(t, p)) for t in x]),
                    x0=p0,
                    method="Nelder-Mead",
                    options={"xatol": 1e-12, "fatol": 1e-12}).x # изменения по x, изменения по f(x)
