""" retard (classification) et délai de livraison (régression)."""
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from commun import charger, decouper, lancer_classification, lancer_regression

# Peu de retards (classes déséquilibrées) : class_weight="balanced"
classification = {
    "Arbre de décision": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
                          {"max_depth": [4, 8, 12]}),
    "Forêt aléatoire": (RandomForestClassifier(class_weight="balanced", random_state=42),
                        {"n_estimators": [100], "min_samples_leaf": [5, 20]}),
    "SVC (RBF)": (SVC(class_weight="balanced"), {"C": [0.1, 1]}),
}
regression = {
    "Arbre de décision": (DecisionTreeRegressor(random_state=42), {"max_depth": [4, 8, 12]}),
    "Forêt aléatoire": (RandomForestRegressor(random_state=42),
                        {"n_estimators": [100], "min_samples_leaf": [5, 20]}),
    "Gradient Boosting": (GradientBoostingRegressor(random_state=42), {"max_depth": [2, 3]}),
    "SVR (RBF)": (TransformedTargetRegressor(SVR(), transformer=StandardScaler()),
                  {"regressor__C": [0.1, 1]}),
}

try:
    from xgboost import XGBClassifier, XGBRegressor
    reglages = {"n_estimators": [100, 200], "max_depth": [3, 6]}
    classification["XGBoost"] = (XGBClassifier(scale_pos_weight=10, random_state=42), reglages)
    regression["XGBoost"] = (XGBRegressor(random_state=42), reglages)
except ImportError:
    print("xgboost n'est pas installé : pip install xgboost")

if __name__ == "__main__":
    lancer_classification("livraison_retard", charger("livraison_retard"), "retard", classification)
    lancer_regression("livraison_delai",
                      decouper(charger("livraison_delai"), "delai_livraison"), regression)
