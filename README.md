# Intelligent E-Commerce Analytics & Prediction System

**A Machine Learning-Based Platform for E-Commerce Analysis and Prediction**

## 1. Présentation du projet

Ce projet consiste à développer une plateforme intelligente d'analyse et de prédiction appliquée au domaine du commerce électronique (E-Commerce), en exploitant des techniques de Data Science et de Machine Learning.

L'objectif est d'analyser les données historiques des commandes afin d'extraire des informations pertinentes, identifier les problèmes potentiels et anticiper les tendances futures.

Le système intègre plusieurs modèles de Machine Learning pour répondre à différentes problématiques liées à la livraison, à la satisfaction client, aux ventes et aux produits.

**Projet réalisé individuellement :** conception, préparation des données, développement des modèles, évaluation des performances et création de l'application.

## 2. Dataset

**Brazilian E-Commerce Public Dataset by Olist**

Source : [Kaggle – Brazilian E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

Le dataset contient des informations réelles sur les commandes, les clients, les produits, les vendeurs, les paiements, les avis clients et les livraisons.

Il permet d'étudier plusieurs dimensions du commerce électronique et de construire des modèles prédictifs à partir des données historiques.

## 3. Objectifs du système

Le projet est organisé autour de quatre axes principaux :

### 3.1. Analyse et prédiction des livraisons
- Classification des commandes pour détecter les risques de retard.
- Estimation du délai de livraison.
- Comparaison de plusieurs algorithmes de classification et de régression.

### 3.2. Analyse de la satisfaction client
- Prédiction de la satisfaction des clients.
- Identification des clients potentiellement insatisfaits.
- Étude de différents noyaux SVM.
- Gestion du déséquilibre des classes avec SMOTE.

### 3.3. Prévision des ventes
- Analyse de l'évolution des ventes dans le temps.
- Prévision des ventes futures.
- Comparaison des modèles de régression.
- Évaluation temporelle avec TimeSeriesSplit.

### 3.4. Analyse des produits et des vendeurs
- Identification des produits présentant des risques.
- Analyse des catégories de produits.
- Étude des performances des vendeurs.
- Exploitation des modèles de classification.

## 4. Approches et algorithmes Machine Learning

Plusieurs algorithmes ont été implémentés et comparés afin d'identifier les modèles les plus adaptés à chaque problématique.

| Problématique | Algorithmes |
|---|---|
| Livraison | Decision Tree, Random Forest, Gradient Boosting, XGBoost, SVC, SVR |
| Satisfaction | Logistic Regression, Gradient Descent, KNN, SVC, Decision Tree, Random Forest, XGBoost |
| Prévision des ventes | Linear Regression, Decision Tree, Random Forest, XGBoost, SVR |
| Produits | KNN, Decision Tree, Random Forest, Bagging, SVC, XGBoost |

## 5. Architecture du projet

Le projet est organisé en plusieurs modules fonctionnels et fichiers communs.

| Fichier | Description |
|---|---|
| `preparation.py` | Nettoyage, préparation et fusion des données |
| `commun.py` | Fonctions communes d'entraînement et d'évaluation |
| `livraison.py` | Modèles de prédiction des livraisons |
| `satisfaction.py` | Modèles de prédiction de la satisfaction |
| `gradient.py` | Implémentation de la descente de gradient |
| `ventes.py` | Modèles de prévision des ventes |
| `produits.py` | Analyse et prédiction liées aux produits |
| `lancer_tout.py` | Exécution globale de la préparation et de l'entraînement |
| `app.py` | Application web et interface utilisateur |
| `requirements.txt` | Dépendances Python du projet |
| `data/` | Fichiers CSV du dataset |

**Organisation du travail :**

Ce projet a été entièrement conçu et développé individuellement. J'ai assuré toutes les étapes : préparation et analyse des données, implémentation des algorithmes, entraînement, validation, comparaison des modèles et développement de l'application.

## 6. Méthodologie et évaluation

Une attention particulière a été accordée à la qualité des données et à la fiabilité des résultats.

- **Prévention du Data Leakage :** utilisation uniquement des informations disponibles au moment de la prédiction.
- **Évaluation des classifications :** Accuracy, Precision, Recall, F1-score et AUC.
- **Gestion du déséquilibre des classes :** utilisation de SMOTE lorsque nécessaire.
- **Évaluation des régressions :** comparaison des performances avec le RMSE.
- **Validation croisée :** sélection des modèles à partir des données de validation.
- **Validation temporelle :** utilisation de TimeSeriesSplit pour les prévisions de ventes.
- **Comparaison avec un modèle de référence :** notamment la prévision des ventes à partir de la valeur de J-7.

Le jeu de test final est conservé pour l'évaluation des performances des modèles sélectionnés.

## 7. Technologies utilisées

- **Langage :** Python
- **Manipulation des données :** Pandas, NumPy
- **Visualisation :** Matplotlib
- **Machine Learning :** Scikit-learn, XGBoost
- **Gestion du déséquilibre :** Imbalanced-learn (SMOTE)
- **Développement web :** Flask

## 8. Installation et exécution

### Prérequis
- Python installé.
- Dataset Olist téléchargé depuis Kaggle.
- Environnement virtuel recommandé.

### Étape 1 : Cloner le projet

```bash
git clone <URL_DU_REPOSITORY>
cd <NOM_DU_PROJET>
```

### Étape 2 : Installer les dépendances

```bash
pip install -r requirements.txt
```

### Étape 3 : Préparer les données

Télécharger et décompresser le dataset Olist, puis placer les fichiers CSV dans le dossier `data/`.

### Étape 4 : Lancer la préparation et l'entraînement

```bash
python lancer_tout.py
```

Cette commande lance les étapes de préparation des données et d'entraînement des modèles.

### Étape 5 : Démarrer l'application

```bash
python app.py
```

Ouvrir ensuite le navigateur à l'adresse :

http://127.0.0.1:5000

## 9. Limites du projet

- L'entraînement est limité à un échantillon de 20 000 lignes, et à 5 000 lignes pour les SVM, afin de maîtriser le temps de calcul.
- Les modèles basés sur les arbres peuvent avoir des difficultés à extrapoler des tendances futures.
- Les performances dépendent de la qualité et de la représentativité des données historiques.
- Les prévisions ne garantissent pas les résultats réels du marché.

## 10. Conclusion

Ce projet représente une application pratique des techniques de Data Science et de Machine Learning dans le domaine du commerce électronique.

Il permet de combiner plusieurs approches prédictives au sein d'une même plateforme, en passant de l'analyse des données historiques à la prédiction et à l'aide à la décision.

**Réalisé individuellement dans le cadre d'un projet académique en Data Science & Intelligence Artificielle.**