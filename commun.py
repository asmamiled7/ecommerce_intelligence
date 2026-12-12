"""Code partagé : prétraitement, entraînement, évaluation (méthode du cours)."""
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RACINE = Path(__file__).parent
DATA = RACINE / "data"
PREPAREES = DATA / "preparees"
FIGURES = RACINE / "static" / "figures"
RESULTATS = RACINE / "resultats"
MODELES = RACINE / "modeles"
for dossier in (PREPAREES, FIGURES, RESULTATS, MODELES):
    dossier.mkdir(parents=True, exist_ok=True)

# Olist est grand : on limite le nombre de lignes d'apprentissage.
# Augmentez ces valeurs si votre ordinateur est assez rapide.
MAX_TRAIN = 20000
MAX_TRAIN_SVM = 5000      # le coût d'un SVM augmente très vite avec N


def charger(nom):
    chemin = PREPAREES / f"{nom}.csv"
    if not chemin.exists():
        raise SystemExit("Lancez d'abord : python preparation.py")
    return pd.read_csv(chemin)


def decouper(df, cible, stratifier=False):
    """Train 2/3, test 1/3."""
    X, y = df.drop(columns=cible), df[cible]
    return train_test_split(X, y, test_size=0.33, random_state=0,
                            stratify=y if stratifier else None)


def limiter(X, y, maximum, stratifier):
    if len(X) <= maximum:
        return X, y
    X, _, y, _ = train_test_split(X, y, train_size=maximum, random_state=0,
                                  stratify=y if stratifier else None)
    return X, y


def pretraitement(X):
    """Imputation + normalisation + encodage, appris sur le train seulement."""
    texte = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    nombres = [c for c in X.columns if c not in texte]
    num = Pipeline([("imputation", SimpleImputer(strategy="median")),
                    ("normalisation", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, nombres), ("cat", cat, texte)])


def construire(modele, grille, X, y, score, cv=5):
    """Recherche des meilleurs hyperparamètres par validation croisée."""
    pipe = Pipeline([("prep", pretraitement(X)), ("modele", modele)])
    grille = {f"modele__{k}": v for k, v in grille.items()}
    debut = perf_counter()
    recherche = GridSearchCV(pipe, grille, cv=cv, scoring=score, n_jobs=-1,
                             error_score="raise").fit(X, y)
    return recherche, perf_counter() - debut


def scores_continus(modele, X):
    if hasattr(modele, "predict_proba"):
        return modele.predict_proba(X)[:, 1]
    return modele.decision_function(X)


def metriques_classification(y, pred, score):
    return {"Accuracy": accuracy_score(y, pred),
            "Précision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred),
            "F1": f1_score(y, pred),
            "AUC": roc_auc_score(y, score)}


def metriques_regression(y, pred):
    mse = mean_squared_error(y, pred)
    return {"R2": r2_score(y, pred), "RMSE": mse ** 0.5, "MSE": mse,
            "MAE": mean_absolute_error(y, pred)}


def enregistrer(fichier):
    plt.tight_layout()
    plt.savefig(FIGURES / fichier, dpi=100)
    plt.close()


def courbe_roc(courbes, y, titre, fichier):
    plt.figure(figsize=(7, 5))
    for nom, score in courbes.items():
        fpr, tpr, _ = roc_curve(y, score)
        plt.plot(fpr, tpr, label=f"{nom} (AUC={roc_auc_score(y, score):.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title(titre)
    plt.legend(fontsize=8)
    enregistrer(fichier)


def importance(modele, X, y, score, fichier, titre):
    """Facteurs qui influencent la prédiction (importance par permutation)."""
    X, y = X.iloc[:2000], y.iloc[:2000]
    r = permutation_importance(modele, X, y, scoring=score, n_repeats=3, random_state=0)
    pd.Series(r.importances_mean, index=X.columns).sort_values().tail(10).plot(kind="barh")
    plt.title(titre)
    enregistrer(fichier)


def sauver(tache, lignes, meilleur, X_train):
    table = pd.DataFrame(lignes).round(3)
    table.to_csv(RESULTATS / f"{tache}.csv", index=False)
    # Informations utilisées par l'interface pour construire le formulaire
    champs = {}
    for c in X_train.columns:
        if pd.api.types.is_numeric_dtype(X_train[c]):
            champs[c] = {"min": float(X_train[c].min()), "max": float(X_train[c].max()),
                         "defaut": round(float(X_train[c].median()), 2)}
        else:
            champs[c] = {"choix": sorted(X_train[c].dropna().astype(str).unique())}
    joblib.dump({**meilleur, "champs": champs}, MODELES / f"{tache}.joblib", compress=3)
    print(f"\n=== {tache} ===\n{table.to_string(index=False)}")
    print("Meilleur (validation croisée) :", meilleur["nom"])


def lancer_classification(tache, df, cible, modeles):
    """modeles = {nom: (estimateur, grille)}"""
    X_train, X_test, y_train, y_test = decouper(df, cible, stratifier=True)
    lignes, courbes, meilleur = [], {}, None
    for i, (nom, (modele, grille)) in enumerate(modeles.items()):
        maximum = MAX_TRAIN_SVM if nom.startswith("SV") else MAX_TRAIN
        A, b = limiter(X_train, y_train, maximum, True)
        r, duree = construire(modele, grille, A, b, "f1")
        pred, score = r.predict(X_test), scores_continus(r, X_test)
        courbes[nom] = score
        lignes.append({"Modèle": nom, **metriques_classification(y_test, pred, score),
                       "F1 validation": r.best_score_, "Lignes train": len(A),
                       "Temps (s)": duree})
        ConfusionMatrixDisplay.from_predictions(y_test, pred)
        plt.title(nom)
        enregistrer(f"{tache}_confusion_{i}.png")
        if meilleur is None or r.best_score_ > meilleur["score"]:
            meilleur = {"nom": nom, "score": r.best_score_, "modele": r.best_estimator_}
    courbe_roc(courbes, y_test, f"ROC - {tache}", f"{tache}_roc.png")
    sauver(tache, lignes, meilleur, X_train)
    importance(meilleur["modele"], X_test, y_test, "f1", f"{tache}_facteurs.png",
               f"Facteurs influents - {meilleur['nom']}")


def lancer_regression(tache, decoupage, modeles, cv=5):
    X_train, X_test, y_train, y_test = decoupage
    lignes, meilleur = [], None
    for nom, (modele, grille) in modeles.items():
        A, b = X_train, y_train
        if cv == 5:      # pas d'échantillonnage pour une série temporelle
            A, b = limiter(A, b, MAX_TRAIN_SVM if nom.startswith("SV") else MAX_TRAIN, False)
        r, duree = construire(modele, grille, A, b, "neg_root_mean_squared_error", cv)
        pred = r.predict(X_test)
        lignes.append({"Modèle": nom, **metriques_regression(y_test, pred),
                       "RMSE validation": -r.best_score_, "Lignes train": len(A),
                       "Temps (s)": duree})
        if meilleur is None or r.best_score_ > meilleur["score"]:
            meilleur = {"nom": nom, "score": r.best_score_,
                        "modele": r.best_estimator_, "pred": pred}
    y_pred = meilleur.pop("pred")
    plt.figure(figsize=(8, 5))
    if cv == 5:
        plt.scatter(y_test, y_pred, s=5, alpha=0.3)
        bornes = [y_test.min(), y_test.max()]
        plt.plot(bornes, bornes, "r--")
        plt.xlabel("Valeurs réelles")
        plt.ylabel("Valeurs prédites")
    else:
        plt.plot(np.arange(len(y_test)), y_test.to_numpy(), label="Réel")
        plt.plot(np.arange(len(y_test)), y_pred, label="Prédit")
        plt.xlabel("Jours de la période de test")
        plt.ylabel("Ventes (R$)")
        plt.legend()
    plt.title(f"Réel / prédit - {meilleur['nom']}")
    enregistrer(f"{tache}_reel_predit.png")
    sauver(tache, lignes, meilleur, X_train)
