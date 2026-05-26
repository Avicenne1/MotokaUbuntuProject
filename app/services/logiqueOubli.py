import os
import numpy as np 
import pandas as pd
from typing import List, Tuple

COURSE_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/course_simulee.csv")
DEPENSES_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/depenses_simulees.csv")

# Logique d'estimation des tarifs ML
def calculer_estimation_tarif(distance: float, type_vehicule: str)-> Tuple[float, str]:
    # A faire: Remplacer plus tard une fois prêt par un modèle.plk reel (joblib.load)
    #Pour l'instant utilisons le formule de base linéaire stable


    multiplicateur_vehicule = {"moto": 300, "voiture": 500, "camion": 800, "taxi": 600}
    coeff = multiplicateur_vehicule.get(type_vehicule, 400)  # Valeur par défaut pour les véhicules inconnus
    tarif = distance * coeff 
    statut = "Optimal" if tarif > 2000 else "Faible"
    return float(tarif), statut

# Logique de maintenance prédictive ML
def predire_prochaine_maintenance(Km: float, age: int, dernier_jurs: int) -> Tuple[int, str]:
    # En attendant un modèle réel utilison un arbre de décision simple
    jours_restants = max(5, int(180-(Km*0.002)-(age*0.5)+(dernier_jurs*0.1)))

    if jours_restants < 15:
        alert = "Critique"
    elif jours_restants < 45:
        alert = "Urgent"
    else:
        alert = "Normal"
    return jours_restants, alert

# Logique d'optimisation de trajet (Algorithme de tri BI)

def optimiser_ordre_trajet(depart: str, livraisons:List[str])-> Tuple[List[str], float]:
    # Avant l'implémentation d'un vrai algorithme de TSP, utilisons une logique simple 
    #en simulant un algorithme du voyageur de commerce (TSP) basique
    # On inverse simplement l'ordre des livraisons pour simuler un tri intelligent
    trajet_optimise = list(reversed(livraisons))
    distance_simulee = len(livraisons) * 4.0  # Simulons une distance totale de 4 km par livraison
    return trajet_optimise, round(distance_simulee, 2)

# Logique de Business Intelligence (Analyse des données de profitabilité)

def generer_analyses_rentabilite(type_analyse: str = "mensuel") -> dict:
    # Simule l'aggreagtion de données de revenus et dépenses mensuels que ferait pandas sur 3 Mois
    if not os.path.exists(COURSE_PATH) or not os.path.exists(DEPENSES_PATH):
        return {
            "granularite": type_analyse, 
            "labels" : [],
            "revenus": [],
            "depenses": [],
            "taux_rentabilite_global": 0.0  
        }
    # Charger les données si aucune période n'est séléctionnée alors on garde le filtre mensuel par defaut 
    df_courses = pd.read_csv(COURSE_PATH)
    df_depenses = pd.read_csv(DEPENSES_PATH)

    df_courses['created_at'] = pd.to_datetime(df_courses['created_at'])
    df_depenses['Date_Depense'] = pd.to_datetime(df_depenses["Date_Depense"])

    if type_analyse == "quotidien":
        df_courses["periode"] = df_courses["created_at"].dt.strftime('%Y-%m-%d')
        df_depenses['periode'] = df_depenses["Date_Depense"].dt.strftime('%Y-%m-%d')
    elif type_analyse == "annuel":
        df_courses['periode'] = df_courses["created_at"].dt.to_period('Y').astype(str)
        df_depenses['periode'] = df_depenses["Date_Depense"].dt.to_period('Y').astype(str)
    else: 
        df_courses['periode'] = df_courses['created_at'].dt.to_period('M').astype(str)
        df_depenses['periode'] = df_depenses["Date_Depense"].dt.to_period('M').astype(str)
    
    # Agreggation et fusion de table
    res_revenus = df_courses.groupby('periode')['PrixReel'].sum().reset_index()
    res_depenses = df_depenses.groupby('periode')['Montant'].sum().reset_index()

    df_bi = pd.merge(res_revenus, res_depenses, on='periode', how='outer').fillna(0)
    df_bi = df_bi.sort_values('periode')

    # CALCUL GLOBALE
    total_revenu = df_courses['PrixReel'].sum()
    total_depense = df_depenses['Montant'].sum()
    taux_global = ((total_revenu - total_depense)/total_revenu)*100 if total_revenu > 0 else 0.0
    return {
        "granularite": type_analyse, 
        "labels" : df_bi['periode'].tolist(),
        "revenus" : df_bi['PrixReel'].astype(float).tolist(),
        "depenses": df_bi['Montant'].astype(float).tolist(),
        "taux_rentabilte_global": round(taux_global, 2)
    }

