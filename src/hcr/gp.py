"""
Minimal Gaussian process (Matern 5/2, one length scale per parameter) for noisy maximisation.
Inputs live in the unit cube. Each observation has its own noise variance (its squared standard
error), plus a fitted noise floor.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm


def matern52(A, B, ls):
    r = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :])/ls)**2, 0).sum(-1))*np.sqrt(5)
    return (1 + r + r**2/3)*np.exp(-r)


class GP:
    def __init__(self, X, y, noise_var):
        self.X = np.asarray(X, float)
        self.ymean, self.ystd = y.mean(), (y.std() if y.std() > 0 else 1.0)
        self.y = (y - self.ymean)/self.ystd
        self.noise = np.asarray(noise_var, float)/self.ystd**2
        self.fit()

    def _nll(self, theta):
        amp, ls, floor = np.exp(theta[0]), np.exp(theta[1:-1]), np.exp(theta[-1])
        K = amp*matern52(self.X, self.X, ls) + np.diag(self.noise + floor + 1e-8)
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        a = cho_solve(c, self.y)
        return 0.5*self.y @ a + np.log(np.diag(c[0])).sum()

    def fit(self, restarts=5):
        rng = np.random.default_rng(0)
        d = self.X.shape[1]
        bounds = [(np.log(1e-2), np.log(10))] + [(np.log(0.05), np.log(20))]*d + [(np.log(1e-4), np.log(2))]
        best = None
        for i in range(restarts):
            x0 = np.array([0.0] + [np.log(0.5)]*d + [np.log(0.1)]) if i == 0 else \
                np.array([rng.uniform(*b) for b in bounds])
            res = minimize(self._nll, x0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        self.theta = best.x
        self._factor()

    def _factor(self):
        self.amp, self.ls, self.floor = np.exp(self.theta[0]), np.exp(self.theta[1:-1]), np.exp(self.theta[-1])
        K = self.amp*matern52(self.X, self.X, self.ls) + np.diag(self.noise + self.floor + 1e-8)
        self.c = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.c, self.y)

    def add_fantasy(self, x, y_std_units):
        """Kriging believer: pretend x was observed at y (standardised), keep the hyperparameters."""
        self.X = np.vstack([self.X, x])
        self.y = np.append(self.y, y_std_units)
        self.noise = np.append(self.noise, 0.0)
        self._factor()

    def predict(self, Xs, std_units=False):
        Ks = self.amp*matern52(np.atleast_2d(Xs), self.X, self.ls)
        mu = Ks @ self.alpha
        v = cho_solve(self.c, Ks.T)
        var = np.maximum(self.amp - (Ks*v.T).sum(1), 1e-12)
        if std_units:
            return mu, np.sqrt(var)
        return mu*self.ystd + self.ymean, np.sqrt(var)*self.ystd

    def expected_improvement(self, Xs, xi=0.01):
        mu, s = self.predict(Xs, std_units=True)
        best = (self.amp*matern52(self.X, self.X, self.ls) @ self.alpha).max()  # best predicted value at data
        z = (mu - best - xi)/s
        return (mu - best - xi)*norm.cdf(z) + s*norm.pdf(z)

    def argmax(self, f, rng, n_random=20000, n_local=4000):
        """Maximise f over the unit cube: random points plus perturbations of the best data points."""
        d = self.X.shape[1]
        top = self.X[np.argsort(self.y)[-5:]]
        local = np.clip(top[rng.integers(len(top), size=n_local)] + rng.normal(0, 0.05, (n_local, d)), 0, 1)
        cand = np.vstack([rng.random((n_random, d)), local])
        vals = f(cand)
        return cand[np.argmax(vals)]

    def suggest(self, q, rng):
        """q points to evaluate in parallel (expected improvement + kriging believer)."""
        pts = []
        for _ in range(q):
            x = self.argmax(self.expected_improvement, rng)
            pts.append(x)
            self.add_fantasy(x, self.predict(x, std_units=True)[0][0])
        return np.array(pts)
