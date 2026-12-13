""" prévision des ventes par jour, puis total des 30 prochains jours."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from commun import (MODELES, RESULTATS, charger, enregistrer, lancer_regression,
                    metriques_regression, plt)
from gradient import LineaireGD


def variables(date, passe):
    """Variables d'un jour, calculées uniquement avec les jours précédents."""
    return {"tendance": (date - pd.Timestamp("2017-01-01")).days,
            "jour_semaine": date.dayofweek, "mois": date.month,
            "ventes_j1": passe[-1], "ventes_j7": passe[-7], "ventes_j14": passe[-14],
            "moyenne_7j": np.mean(passe[-7:]), "moyenne_28j": np.mean(passe[-28:])}


modeles = {
    "Régression linéaire": (LinearRegression(), {}),
    "Linéaire (descente de gradient)": (LineaireGD(), {"taux": [0.1], "iterations": [3000]}),
    "Arbre de décision": (DecisionTreeRegressor(random_state=42), {"max_depth": [3, 5, 8]}),
    "Forêt aléatoire": (RandomForestRegressor(random_state=42),
                        {"n_estimators": [200], "min_samples_leaf": [2, 5]}),
    "SVR": (TransformedTargetRegressor(SVR(), transformer=StandardScaler()),
            {"regressor__C": [0.1, 1, 10], "regressor__kernel": ["linear", "rbf"]}),
}
try:
    from xgboost import XGBRegressor
    modeles["XGBoost"] = (XGBRegressor(random_state=42), {"max_depth": [2, 4]})
except ImportError:
    print("xgboost n'est pas installé : pip install xgboost")


def principal():
    serie = charger("ventes_jour")
    dates, ventes = pd.to_datetime(serie.date), serie.ventes.to_numpy()
    X = pd.DataFrame([variables(dates[i], ventes[:i]) for i in range(28, len(ventes))])
    y = pd.Series(ventes[28:])
    # Série temporelle : le test est la fin de la période, jamais un tirage au hasard
    n = int(len(X) * 2 / 3)
    decoupage = X[:n], X[n:], y[:n], y[n:]
    lancer_regression("ventes", decoupage, modeles, cv=TimeSeriesSplit(n_splits=5))

    # Référence simple à battre : « même valeur que la semaine dernière »
    reference = metriques_regression(y[n:], X.ventes_j7[n:])
    print("Référence (j-7) :", {k: round(v, 3) for k, v in reference.items()})
    (RESULTATS / "reference_ventes.json").write_text(json.dumps(reference))

    # Prévision des 30 jours suivants (réapprentissage sur toutes les données)
    modele = joblib.load(MODELES / "ventes.joblib")["modele"].fit(X, y)
    passe, date, prevision = list(ventes), dates.iloc[-1], []
    for _ in range(30):
        date += pd.Timedelta(days=1)
        valeur = max(0.0, float(modele.predict(pd.DataFrame([variables(date, passe)]))[0]))
        passe.append(valeur)
        prevision.append({"date": date, "ventes": valeur})
    prevision = pd.DataFrame(prevision)
    prevision.to_csv(RESULTATS / "prevision.csv", index=False)

    plt.figure(figsize=(10, 4.5))
    plt.plot(dates[-120:], ventes[-120:], label="Historique")
    plt.plot(prevision.date, prevision.ventes, label="Prévision")
    plt.title("Ventes des 30 prochains jours (R$)")
    plt.xticks(rotation=30)
    plt.legend()
    enregistrer("ventes_prevision.png")


if __name__ == "__main__":
    principal()
