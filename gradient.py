"""Descente de gradient ."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


def descente(X, y, taux, iterations, activation):
    X = np.c_[np.ones(len(X)), X]                 # colonne du biais b
    w = np.zeros(X.shape[1])
    for _ in range(iterations):
        erreur = activation(X @ w) - y
        w -= taux * X.T @ erreur / len(y)         # w = w - taux * gradient
    return w


def sigmoide(s):
    return 1 / (1 + np.exp(-np.clip(s, -500, 500)))


class LogistiqueGD(ClassifierMixin, BaseEstimator):
    def __init__(self, taux=0.1, iterations=1000):
        self.taux, self.iterations = taux, iterations

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.w_ = descente(X, np.asarray(y), self.taux, self.iterations, sigmoide)
        return self

    def predict_proba(self, X):
        p = sigmoide(np.c_[np.ones(len(X)), X] @ self.w_)
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class LineaireGD(RegressorMixin, BaseEstimator):
    def __init__(self, taux=0.1, iterations=1000):
        self.taux, self.iterations = taux, iterations

    def fit(self, X, y):
        self.w_ = descente(X, np.asarray(y, dtype=float), self.taux, self.iterations, lambda s: s)
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), X] @ self.w_
