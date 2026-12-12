"""Fusionne les CSV d'Olist et crée les tables des 4 parties (à lancer en premier)."""
import json

import pandas as pd

from commun import DATA, PREPAREES, RESULTATS, enregistrer, plt


def lire(nom, **options):
    chemin = DATA / f"{nom}.csv"
    if not chemin.exists():
        raise SystemExit(f"Fichier manquant : {chemin}\nVoir README.md.")
    return pd.read_csv(chemin, **options)


def principal():
    dates = ["order_purchase_timestamp", "order_delivered_customer_date",
             "order_estimated_delivery_date"]
    commandes = lire("olist_orders_dataset", parse_dates=dates)
    lignes = lire("olist_order_items_dataset")
    produits = lire("olist_products_dataset")
    clients = lire("olist_customers_dataset")
    vendeurs = lire("olist_sellers_dataset")
    paiements = lire("olist_order_payments_dataset")
    avis = lire("olist_order_reviews_dataset")

    produits["volume_cm3"] = (produits.product_length_cm * produits.product_height_cm
                              * produits.product_width_cm)
    lignes = lignes.merge(produits, on="product_id", how="left").merge(
        vendeurs[["seller_id", "seller_state"]], on="seller_id", how="left")
    lignes["product_category_name"] = lignes.product_category_name.fillna("inconnue")

    # Une ligne par commande ; l'article le plus cher donne la catégorie et le vendeur
    lignes = lignes.sort_values("price", ascending=False, kind="stable")
    par_commande = lignes.groupby("order_id").agg(
        price=("price", "sum"), freight_value=("freight_value", "sum"),
        nb_articles=("order_item_id", "count"), poids_g=("product_weight_g", "sum"),
        volume_cm3=("volume_cm3", "sum"),
        product_category_name=("product_category_name", "first"),
        seller_id=("seller_id", "first"), seller_state=("seller_state", "first"),
        photos=("product_photos_qty", "first"),
        longueur_description=("product_description_lenght", "first"))
    paiement = paiements.sort_values("payment_value", ascending=False).groupby("order_id").agg(
        payment_type=("payment_type", "first"),
        payment_installments=("payment_installments", "max"))
    note = avis.sort_values("review_creation_date").groupby("order_id").review_score.last()

    t = (commandes.merge(par_commande, on="order_id")
         .merge(clients[["customer_id", "customer_state"]], on="customer_id", how="left")
         .join(paiement, on="order_id").join(note, on="order_id"))
    achat = t.order_purchase_timestamp
    t["mois"], t["jour_semaine"], t["heure"] = achat.dt.month, achat.dt.dayofweek, achat.dt.hour
    t["delai_estime"] = (t.order_estimated_delivery_date - achat).dt.total_seconds() / 86400
    t["meme_etat"] = (t.customer_state == t.seller_state).astype(int)

    livrees = t[(t.order_status == "delivered") & t.order_delivered_customer_date.notna()].copy()
    livrees["delai_livraison"] = (livrees.order_delivered_customer_date
                                  - livrees.order_purchase_timestamp).dt.total_seconds() / 86400
    # Comparaison des jours : la date estimée est à minuit
    livrees["retard"] = (livrees.order_delivered_customer_date.dt.normalize()
                         > livrees.order_estimated_delivery_date.dt.normalize()).astype(int)
    livrees["jours_de_retard"] = (livrees.order_delivered_customer_date.dt.normalize()
                                  - livrees.order_estimated_delivery_date.dt.normalize()).dt.days

    # uniquement des informations connues AU MOMENT DE L'ACHAT
    achat_connu = ["price", "freight_value", "nb_articles", "poids_g", "volume_cm3",
                   "customer_state", "seller_state", "meme_etat", "delai_estime",
                   "mois", "jour_semaine", "heure", "payment_type", "payment_installments"]
    livrees[achat_connu + ["retard"]].to_csv(PREPAREES / "livraison_retard.csv", index=False)
    livrees[achat_connu + ["delai_livraison"]].to_csv(PREPAREES / "livraison_delai.csv", index=False)

    # prédiction faite à la LIVRAISON, avant que le client donne son avis
    notees = livrees[livrees.review_score.notna()].copy()
    notees["insatisfait"] = (notees.review_score <= 3).astype(int)
    notees[["price", "freight_value", "nb_articles", "product_category_name",
            "customer_state", "payment_type", "payment_installments",
            "delai_livraison", "jours_de_retard", "insatisfait"]
           ].to_csv(PREPAREES / "satisfaction.csv", index=False)

    #  : risque d'un produit, avec des informations connues AVANT la vente
    p = t[t.review_score.notna()].copy()
    p["mauvais_avis"] = (p.review_score <= 2).astype(int)
    p[["product_category_name", "price", "freight_value", "poids_g", "volume_cm3",
       "photos", "longueur_description", "seller_state", "mauvais_avis"]
      ].to_csv(PREPAREES / "produits.csv", index=False)

    # Analyse des catégories et des vendeurs
    valides = t[~t.order_status.isin(["canceled", "unavailable"])]
    for colonne, fichier, minimum in [("product_category_name", "categories", 50),
                                      ("seller_id", "vendeurs", 30)]:
        g = valides.groupby(colonne).agg(
            Commandes=("order_id", "count"), CA=("price", "sum"),
            Note=("review_score", "mean"),
            Mauvais_avis=("review_score", lambda s: (s.dropna() <= 2).mean() * 100))
        g = g[g.Commandes >= minimum].sort_values("CA", ascending=False).head(15)
        g.round(2).reset_index().to_csv(RESULTATS / f"{fichier}.csv", index=False)

    # : ventes par jour (2016 et fin 2018 sont incomplets)
    jour = valides.set_index("order_purchase_timestamp").price.resample("D").sum()
    jour = jour.loc["2017-01-01":"2018-08-31"]
    jour.rename("ventes").rename_axis("date").to_csv(PREPAREES / "ventes_jour.csv")

    # Tableau de bord général
    kpi = {"Chiffre d'affaires (R$)": f"{valides.price.sum():,.0f}".replace(",", " "),
           "Commandes": f"{len(commandes):,}".replace(",", " "),
           "Note moyenne (/5)": f"{avis.review_score.mean():.2f}",
           "Livraisons en retard": f"{livrees.retard.mean() * 100:.1f} %",
           "Délai moyen (jours)": f"{livrees.delai_livraison.mean():.1f}"}
    (RESULTATS / "kpi.json").write_text(json.dumps(kpi, ensure_ascii=False), encoding="utf-8")

    graphes = [
        (jour.resample("MS").sum(), "line", "Chiffre d'affaires par mois (R$)", "general_ca"),
        (avis.review_score.value_counts().sort_index(), "bar", "Répartition des notes", "general_notes"),
        (valides.customer_state.value_counts().head(10), "bar", "Commandes par État (top 10)", "general_etats"),
        (valides.groupby("product_category_name").price.sum().nlargest(10).sort_values(),
         "barh", "Top 10 des catégories (R$)", "general_categories"),
    ]
    for serie, genre, titre, fichier in graphes:
        plt.figure(figsize=(8, 4.5))
        serie.plot(kind=genre)
        plt.title(titre)
        plt.xlabel("")
        enregistrer(f"{fichier}.png")
    print("Données préparées.")


if __name__ == "__main__":
    principal()
