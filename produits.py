""" produits à risque de mauvaise satisfaction (note 1 ou 2)."""
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from commun import charger, lancer_classification

modeles = {
    "KNN": (KNeighborsClassifier(), {"n_neighbors": [5, 15, 31]}),
    "Arbre de décision": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
                          {"max_depth": [4, 8]}),
    "Randomforest": (RandomForestClassifier(class_weight="balanced", random_state=42),
                        {"n_estimators": [100], "min_samples_leaf": [20, 50]}),
    "Bagging": (BaggingClassifier(DecisionTreeClassifier(class_weight="balanced", max_depth=6),
                                  random_state=42), {"n_estimators": [50]}),
    "SVC (RBF)": (SVC(class_weight="balanced"), {"C": [0.1, 1]}),
}
try:
    from xgboost import XGBClassifier
    modeles["XGBoost"] = (XGBClassifier(scale_pos_weight=6, random_state=42),
                          {"max_depth": [3, 6]})
except ImportError:
    print("xgboost n'est pas installé : pip install xgboost")

if __name__ == "__main__":
    lancer_classification("produits", charger("produits"), "mauvais_avis", modeles)
