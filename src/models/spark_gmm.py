"""NumPy re-implementation of Spark ML GaussianMixtureModel.predict.

Mirrors org.apache.spark.ml.stat.distribution.MultivariateGaussian: eigen-decomposition
with pseudo-inverse / pseudo-determinant (tol = eps * max(eig) * d), so singular
covariance matrices behave exactly as in Spark. Lets the API serve the Spark-trained
clustering without a JVM.
"""
import numpy as np

EPS = np.finfo(float).eps


class SparkGaussianMixture:
    def __init__(self, weights, means, covariances):
        self.weights = np.asarray(weights, dtype=float)
        self.means = np.asarray(means, dtype=float)
        self.n_components, self.n_features_in_ = self.means.shape
        self._root_inv, self._log_const = [], []
        for cov in np.asarray(covariances, dtype=float):
            d, u = np.linalg.eigh(cov)
            tol = EPS * d.max() * len(d)
            keep = d > tol
            log_pdet = np.log(d[keep]).sum()
            root = np.where(keep, np.sqrt(1.0 / np.where(keep, d, 1.0)), 0.0)
            self._root_inv.append(np.diag(root) @ u.T)
            self._log_const.append(-0.5 * (self.n_features_in_ * np.log(2 * np.pi) + log_pdet))

    def _log_pdf(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty((len(X), self.n_components))
        for i in range(self.n_components):
            z = (X - self.means[i]) @ self._root_inv[i].T
            out[:, i] = self._log_const[i] - 0.5 * np.einsum("ij,ij->i", z, z)
        return out

    def predict_proba(self, X):
        # Spark: p_i = EPS + w_i * pdf_i, normalised
        p = EPS + self.weights * np.exp(self._log_pdf(X))
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(EPS + self.weights * np.exp(self._log_pdf(X)), axis=1)

    def fit(self, X, y=None):  # already fitted in Spark; keeps sklearn Pipeline API happy
        return self
