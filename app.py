"""Interface web. Lancer : python app.py puis ouvrir http://127.0.0.1:5000"""
import json
import math

import joblib
import pandas as pd
from flask import Flask, abort, render_template, request

from commun import FIGURES, MODELES, RESULTATS

app = Flask(__name__)

MENU = [("general", "Dashboard général"), ("livraison", "Delivery Prediction"),
        ("satisfaction", "Customer Satisfaction"), ("ventes", "Sales Forecasting"),
        ("produits", "Product Intelligence"), ("comparaison", "Model Comparison")]

LIBELLES = {
    "price": "Prix des articles (R$)", "freight_value": "Frais de port (R$)",
    "nb_articles": "Nombre d'articles", "poids_g": "Poids (g)", "volume_cm3": "Volume (cm³)",
    "customer_state": "État du client", "seller_state": "État du vendeur",
    "delai_estime": "Délai annoncé (jours)", "mois": "Mois (1-12)",
    "jour_semaine": "Jour (0 = lundi)", "heure": "Heure d'achat",
    "payment_type": "Moyen de paiement", "payment_installments": "Nombre de mensualités",
    "product_category_name": "Catégorie", "delai_livraison": "Délai réel (jours)",
    "jours_de_retard": "Retard (jours, négatif = en avance)", "photos": "Nombre de photos",
    "longueur_description": "Longueur de la description",
}

FORMULAIRES = {
    "livraison": [("livraison_retard", "Risque de retard"), ("livraison_delai", "Délai de livraison")],
    "satisfaction": [("satisfaction", "Satisfaction du client")],
    "produits": [("produits", "Risque de mauvais avis")],
}
MESSAGES = {
    "livraison_retard": ("Livraison prévue à temps", "Risque de retard"),
    "satisfaction": ("Client probablement satisfait", "Client probablement insatisfait"),
    "produits": ("Produit peu risqué", "Produit à risque"),
}


def tableau(nom):
    chemin = RESULTATS / f"{nom}.csv"
    if not chemin.exists():
        return None
    return pd.read_csv(chemin).to_html(index=False, border=0)


def figures(prefixe):
    return sorted(f.name for f in FIGURES.glob(f"{prefixe}*.png"))


def champs_formulaire(infos):
    # meme_etat est calculé automatiquement
    return {c: i for c, i in infos["champs"].items() if c != "meme_etat"}


def predire(tache, infos, saisie):
    ligne = {}
    for colonne, info in champs_formulaire(infos).items():
        brut = saisie[colonne]
        if "choix" in info:
            if brut not in info["choix"]:
                raise ValueError
            ligne[colonne] = brut
        else:
            v = float(brut)
            if not math.isfinite(v) or not info["min"] <= v <= info["max"]:
                raise ValueError
            ligne[colonne] = v
    if "meme_etat" in infos["champs"]:
        ligne["meme_etat"] = int(ligne["customer_state"] == ligne["seller_state"])
    X = pd.DataFrame([ligne])[list(infos["champs"])]
    valeur = infos["modele"].predict(X)[0]
    if tache == "livraison_delai":
        return f"Délai estimé : {valeur:.1f} jours"
    return MESSAGES[tache][int(valeur)]


@app.route("/", defaults={"page": "general"}, methods=["GET", "POST"])
@app.route("/<page>", methods=["GET", "POST"])
def afficher(page):
    if page not in dict(MENU):
        abort(404)
    contexte = {"menu": MENU, "page": page, "titre": dict(MENU)[page],
                "kpi": None, "formulaires": [], "tables": [], "figures": []}

    for tache, nom in FORMULAIRES.get(page, []):
        fichier = MODELES / f"{tache}.joblib"
        if not fichier.exists():
            continue
        infos = joblib.load(fichier)
        f = {"tache": tache, "nom": nom, "modele": infos["nom"],
             "champs": champs_formulaire(infos), "saisie": {}, "resultat": None, "erreur": None}
        if request.method == "POST" and request.form.get("tache") == tache:
            f["saisie"] = request.form
            try:
                f["resultat"] = predire(tache, infos, request.form)
            except (KeyError, ValueError):
                f["erreur"] = "Vérifiez les valeurs saisies (respectez les limites des champs)."
        contexte["formulaires"].append(f)

    tables, images = [], []
    if page == "general":
        chemin = RESULTATS / "kpi.json"
        if chemin.exists():
            contexte["kpi"] = json.loads(chemin.read_text(encoding="utf-8"))
        images = figures("general_")
    elif page == "livraison":
        images = figures("livraison_delai_reel") + figures("livraison_retard_facteurs")
    elif page == "satisfaction":
        images = figures("satisfaction_facteurs")
    elif page == "ventes":
        images = figures("ventes_")
        chemin = RESULTATS / "prevision.csv"
        if chemin.exists():
            total = pd.read_csv(chemin).ventes.sum()
            contexte["kpi"] = {"Ventes prévues sur 30 jours (R$)": f"{total:,.0f}".replace(",", " ")}
    elif page == "produits":
        tables = [("Catégories principales", "categories"), ("Vendeurs principaux", "vendeurs")]
        images = figures("produits_facteurs")
    else:
        tables = [("Retard de livraison", "livraison_retard"),
                  ("Délai de livraison", "livraison_delai"), ("Satisfaction", "satisfaction"),
                  ("SVM binaire (4 noyaux)", "satisfaction_binaire"),
                  ("SVM avec SMOTE", "satisfaction_smote"),
                  ("SVM mono-classe", "satisfaction_mono"), ("Ventes", "ventes"),
                  ("Produits à risque", "produits")]
        images = [f for f in figures("") if "_roc" in f or "_confusion" in f]
    contexte["tables"] = [(t, tableau(n)) for t, n in tables]
    contexte["figures"] = images
    return render_template("page.html", libelles=LIBELLES, **contexte)


if __name__ == "__main__":
    app.run(debug=False)
