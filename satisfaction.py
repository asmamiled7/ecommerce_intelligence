""" satisfaction client. Classe 1 = insatisfait (note de 1 à 3)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, OneClassSVM
from sklearn.tree import DecisionTreeClassifier

from commun import (MAX_TRAIN_SVM, RESULTATS, charger, courbe_roc, decouper,
                    lancer_classification, limiter, metriques_classification,
                    pretraitement)
from gradient import LogistiqueGD

NOYAUX = {"Linéaire": "linear", "RBF": "rbf", "Sigmoïde": "sigmoid", "Polynomial": "poly"}

modeles = {
    "Régression logistique": (LogisticRegression(max_iter=2000), {"C": [0.1, 1]}),
    "Logistique (descente de gradient)": (LogistiqueGD(), {"taux": [0.1], "iterations": [1000]}),
    "KNN": (KNeighborsClassifier(), {"n_neighbors": [5, 15, 31]}),
    "SVC (RBF)": (SVC(), {"C": [0.1, 1]}),
    "Arbre de décision": (DecisionTreeClassifier(random_state=42), {"max_depth": [4, 8]}),
    "Forêt aléatoire": (RandomForestClassifier(random_state=42),
                        {"n_estimators": [100], "min_samples_leaf": [5, 20]}),
}
try:
    from xgboost import XGBClassifier
    modeles["XGBoost"] = (XGBClassifier(random_state=42), {"max_depth": [3, 6]})
except ImportError:
    print("xgboost n'est pas installé : pip install xgboost")


def equilibrer(X, y):
    """SMOTE : crée des exemples synthétiques de la classe minoritaire."""
    try:
        from imblearn.over_sampling import SMOTE
        return SMOTE(random_state=0).fit_resample(X, y)
    except ImportError:
        print("imbalanced-learn absent : SMOTE simplifié")
        rng = np.random.default_rng(0)
        minorite = y.value_counts().idxmin()
        A = X[(y == minorite).to_numpy()]
        manque = y.value_counts().max() - len(A)
        voisins = NearestNeighbors(n_neighbors=6).fit(A).kneighbors(A, return_distance=False)
        i = rng.integers(len(A), size=manque)
        j = voisins[i, rng.integers(1, 6, size=manque)]
        nouveaux = A[i] + rng.random((manque, 1)) * (A[j] - A[i])
        return np.vstack([X, nouveaux]), pd.Series(np.r_[y, np.full(manque, minorite)])


def noyaux_smote_et_mono_classe():
    """Comme le TP 3 : 4 noyaux, SVM avec SMOTE et SVM mono-classe."""
    X_train, X_test, y_train, y_test = decouper(charger("satisfaction"), "insatisfait", True)
    X_train, y_train = limiter(X_train, y_train, MAX_TRAIN_SVM, True)
    prep = pretraitement(X_train)
    A, B = prep.fit_transform(X_train), prep.transform(X_test)
    A_eq, y_eq = equilibrer(A, y_train)          # train seulement

    for titre, fichier in [("SVM binaire", "binaire"), ("SVM + SMOTE", "smote"),
                           ("SVM mono-classe", "mono")]:
        lignes, courbes = [], {}
        for nom, noyau in NOYAUX.items():
            if fichier == "mono":
                cible = X_train[y_train == 1]    # apprentissage sur la classe cible seule
                m = Pipeline([("prep", pretraitement(cible)),
                              ("svm", OneClassSVM(kernel=noyau, nu=0.3))]).fit(cible)
                pred, score = (m.predict(X_test) == 1).astype(int), m.decision_function(X_test)
            else:
                m = SVC(kernel=noyau).fit(*((A, y_train) if fichier == "binaire" else (A_eq, y_eq)))
                pred, score = m.predict(B), m.decision_function(B)
            courbes[nom] = score
            lignes.append({"Noyau": nom, **metriques_classification(y_test, pred, score)})
        courbe_roc(courbes, y_test, f"ROC - {titre}", f"satisfaction_roc_{fichier}.png")
        table = pd.DataFrame(lignes).round(3)
        table.to_csv(RESULTATS / f"satisfaction_{fichier}.csv", index=False)
        print(f"\n=== {titre} ===\n{table.to_string(index=False)}")


if __name__ == "__main__":
    lancer_classification("satisfaction", charger("satisfaction"), "insatisfait", modeles)
    noyaux_smote_et_mono_classe()
