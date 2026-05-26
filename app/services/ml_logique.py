import os
import joblib
import numpy as np 
import pandas as pd
from typing import List, Tuple, Dict
from datetime import datetime
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

#  CHEMINS DES SOURCES DE DONNÉES A remplacer plus tard par des api
COURSE_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/course_simulee.csv")
DEPENSES_PATH = os.path.join(os.path.dirname(__file__), "../data/processed/depenses_simulees.csv")

#  CHARGEMENT DU MODÈLE ML (Généré par entrainer_rf.py) le fichier de simulation
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/model_motoka_rf.pkl")
COLUMNS_PATH = os.path.join(os.path.dirname(__file__), "../models/colonnes_modele.pkl")

if os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):
    modele_ml = joblib.load(MODEL_PATH)
    colonnes_modele = joblib.load(COLUMNS_PATH)
else:
    modele_ml = None
    colonnes_modele = None

#Mapping pour normaliser les types de véhicules selon l'entrainement du modèle 
VEHICULE_MAPPING = {
    "voiture":"taxi",
    "car":"taxi",
    "bike":"moto",
    "velo":"moto",
    "bus":"bus",
    "camion":"camion",
    "moto":"moto",
    "taxi":"taxi"
}

# --- BLOC ESTIMATION TARIF Logique d'estimation des tarifs ML Réelle ---
def calculer_estimation_tarif(
    distance: float, 
    type_vehicule: str, 
    lat_dep: float, 
    lng_dep: float, 
    lat_arr: float, 
    lng_arr: float,
    mode_transport: str = "colis",
    poids_kg: float = 0.0,
    types_colis: str = 'autre',
) -> Tuple[float, str]:
    """
    Estime le tarif d'une course en utilisant le modèle RandomForestRegressor.
    Si le modèle n'est pas disponible, une logique de secours stable est appliquée.
    """
    if distance <= 0:
        raise ValueError("La distance doit être supérieure à zéro.")
    if poids_kg < 0:
        raise ValueError("Le poids ne peut pas être négatif.")

    # Normalisation
    type_v = VEHICULE_MAPPING.get(type_vehicule.strip().lower(), type_vehicule.strip().lower())
    
    # Flag pour savoir qui a répondu IA ou le plan de secours
    provenance_prediction = "IA"

    # -------------------------------------------------------------------------
    # OBTENTION DU TARIF DE RÉFÉRENCE (IA ou SECOURS)
    # -------------------------------------------------------------------------
    if modele_ml is None or colonnes_modele is None:
        provenance_prediction = "Secours"
        multiplicateur_vehicule = {"moto": 300, "taxi": 600, "bus": 1000, "camion": 800}
        coeff = multiplicateur_vehicule.get(type_v, 400)
        tarif_base = distance * coeff
    else:
        now = datetime.now()
        est_weekend = 1 if now.weekday() >= 5 else 0
        mois_saison = now.month
        
        donnees_course = pd.DataFrame([{
            'Distance_Km': distance,
            'LatitudeDepart': lat_dep,
            'LongitudeDepart': lng_dep,
            'LatitudeArrivee': lat_arr,
            'LongitudeArrive': lng_arr,
            'TypeVehicule': type_v,
            'est_weekend': est_weekend,
            'mois_saison': mois_saison  
        }])

        donnees_encodees = pd.get_dummies(donnees_course, columns=['TypeVehicule'], dtype=int)

        for col in colonnes_modele:
            if col not in donnees_encodees.columns:
                donnees_encodees[col] = 0

        donnees_encodees = donnees_encodees[colonnes_modele]
        prediction = modele_ml.predict(donnees_encodees)
        tarif_base = max(1500.0, float(prediction[0]))

    # -------------------------------------------------------------------------
    # LOGIQUE MÉTIER (COLIS OU PRIVÉ)
    # -------------------------------------------------------------------------
    if mode_transport.strip().lower() == 'colis':
        TAXES_COLIS = {
            "electronique": {"taxe": 5000.0, "poids_defaut": 0.5},
            "sac_riz": {"taxe": 3000.0, "poids_defaut": 25.0},
            "autre": {"taxe": 2000.0, "poids_defaut": 5.0}
        }
        config = TAXES_COLIS.get(types_colis.strip().lower(), TAXES_COLIS["autre"])
        poids_calcul = poids_kg if poids_kg > 0 else config["poids_defaut"]
        
        tarif_final = (distance * poids_calcul * 15.0) + config["taxe"]
        
        # Utilisation sécurisée de tarif_base (IA ou Secours)
        tarif_final = min(tarif_final, tarif_base)
        statut = f"Optimal (Groupage Colis / {provenance_prediction})"

    else:
        cout_moyen_km = {"moto": 500, "taxi": 700, "bus": 1000, "camion": 4500}
        cout_estime = distance * cout_moyen_km.get(type_v, 500)
        
        # Le tarif final privé est égal au tarif de base calculé à l'étape 1
        tarif_final = tarif_base
        
        if tarif_final >= cout_estime * 1.15:
            statut = f"Optimal ({provenance_prediction})"
        elif tarif_final >= cout_estime:
            statut = f"Acceptable (Marge faible / {provenance_prediction})"
        else:
            statut = f"Faible (Déficitaire / {provenance_prediction})"
            
    return round(tarif_final, 2), statut

# --- BLOC GESTION DE LA MAINTENANCE PREDICTIVE Logique de maintenance prédictive ML ---
def predire_prochaine_maintenance(
        kilometrage_actuel : float,
        age_vehicule_mois : int,
        dernier_entretien_jours : int,
        type_vehicule : str,
        condition_route : str = "difficile"
)-> dict:
    """
    Version optimisée pour l'environnement réel de Motoka
    Prédiction de maintenance avec dégradation non-lineaire et gestion des risques.
    """
    # Seuil de référence 
    SEUILS = {
        "moto":{"km_max": 10000, "jour_max": 90, "km_jour_moyen": 80 },
        "taxi":{"km_max":20000, "jour_max": 120, "km_jour_moyen": 150},
        "bus":{"km_max":40000, "jour_max": 180, "km_jour_moyen": 250},
        "camion":{"km_max":50000, "jour_max": 180, "km_jour_moyen": 250}
    }

    config =SEUILS.get(type_vehicule.strip().lower(), SEUILS["taxi"])
    coef_route = 1.3 if condition_route.strip().lower()=="difficile" else 1.0
    facteur_age = float(np.exp(age_vehicule_mois / 60))
    km_journalier_ajuste = config["km_jour_moyen"] * facteur_age * coef_route
    km_depuis_revision = kilometrage_actuel % config["km_max"]
    km_restants = max(0.0, config["km_max"] - km_depuis_revision)
    jours_restants_km = int (km_restants / max(1, km_journalier_ajuste))
    jours_restant_temps = config["jour_max"] - dernier_entretien_jours
    jours_avant_panne = min(jours_restants_km, jours_restant_temps)

    if jours_avant_panne <= 0:
        jours_avant_panne = 0
        cause = "Echeance depassée"
    else : 
        cause = "Kilométrage critique atteint" if jours_restants_km < jours_restant_temps else "Limite de temps atteinte"

    if jours_avant_panne <= 3 or dernier_entretien_jours > config["jours_max"]:
        niveau_alerte = "CRITIQUE"
    elif jours_avant_panne <= 14:
        niveau_alerte = "ATTENTION"
    else : 
        niveau_alerte = "NORMAL"
    
    return {
        "jours_restants" : jours_avant_panne,
        "niveau_alerte" : niveau_alerte,
        "cause" : cause,
        "type_vehicule" : type_vehicule,
        "facteur_usure_applique" : round(facteur_age * coef_route, 2)
    }


# --- BLOC OPTIMISATION DU TRAJET Logique d'optimisation de trajet (Algorithme de tri BI) ---

def haversine (lat1 : float, lon1: float, lat2:float, lon2:float)-> float:
    """Calcul de la distance géodésique en kilomètres."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

def create_distance_matrix(points: List[Dict]) -> List[List[int]]:
    """Génerer une matrice carrée de distances en mètres (requis par OR-Tools)"""
    size = len(points)
    matrix = [[0] * size for _ in range(size)]

    for i in range(size):
        for j in range(size):
            if i !=j:
                dist_km = haversine(points[i]['lat'], points[i]['lng'],
                                    points[j]['lat'], points[j]['lng'])
                matrix[i][j] = int(dist_km * 1000)                
    return matrix

def optimiser_ordre_trajet(point_depart: Dict[str, float], livraisons: List[Dict[str, float]]) -> Tuple[List[int], float]:
    """
    Optimiser l'ordre des livraisons en utilisant Google OR-Tools.
    """
    if not livraisons: 
        return [], 0.0
    
    # Fusion du point de départ avec les livraisons
    points = [point_depart] + livraisons

    # Création de la matrice de distances (fonction à définir)
    distance_matrix = create_distance_matrix(points)

    # Configuration OR-Tools
    manager = pywrapcp.RoutingIndexManager(len(distance_matrix), 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(distance_matrix[from_node][to_node] * 1000)  # en mètres

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Stratégie de recherche
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC

    # Résolution
    solution = routing.SolveWithParameters(search_parameters)

    if solution:
        ordre_id_optimise = []
        distance_totale_metres = 0
        index = routing.Start(0)

        while not routing.IsEnd(index):
            # 1. On récupère le nœud actuel
            from_node = manager.IndexToNode(index)
            
            # 2. Si ce n'est pas le point de départ (index 0), on ajoute l'ID à la liste
            if index != routing.Start(0):
                ordre_id_optimise.append(points[from_node]['id'])
            
            # 3. On avance vers l'index suivant
            next_index = solution.Value(routing.NextVar(index))
            to_node = manager.IndexToNode(next_index)
            
            # 4. On ajoute la distance en mètres directement depuis TA matrice
            distance_totale_metres += distance_matrix[from_node][to_node]
            
            # 5. On passe à l'index suivant pour le prochain tour de boucle
            index = next_index

        # Conversion finale en km (Ex: 10523 mètres / 1000 = 10.52 km)
        distance_total_km = round(distance_totale_metres / 1000, 2)
        return ordre_id_optimise, distance_total_km

    return [], 0.0

# --- Logique de Business Intelligence (Analyse des données de profitabilité) ---
def generer_analyses_rentabilite(type_analyse: str = "mensuel") -> dict:
    if not os.path.exists(COURSE_PATH) or not os.path.exists(DEPENSES_PATH):
        return {
            "granularite": type_analyse, 
            "labels" : [],
            "revenus": [],
            "depenses": [],
            "taux_rentabilite_global": 0.0  
        }
        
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
    
    # Agrégation et fusion de tables
    res_revenus = df_courses.groupby('periode')['PrixReel'].sum().reset_index()
    res_depenses = df_depenses.groupby('periode')['Montant'].sum().reset_index()

    df_bi = pd.merge(res_revenus, res_depenses, on='periode', how='outer').fillna(0)
    df_bi = df_bi.sort_values('periode')

    # CALCUL GLOBAL
    total_revenu = df_courses['PrixReel'].sum()
    total_depense = df_depenses['Montant'].sum()
    taux_global = ((total_revenu - total_depense) / total_revenu) * 100 if total_revenu > 0 else 0.0
    
    return {
        "granularite": type_analyse, 
        "labels" : df_bi['periode'].tolist(),
        "revenus" : df_bi['PrixReel'].astype(float).tolist(),
        "depenses": df_bi['Montant'].astype(float).tolist(),
        "taux_rentabilite_global": round(taux_global, 2) 
    }