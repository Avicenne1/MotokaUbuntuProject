from fastapi import APIRouter, HTTPException, Query
from datetime import datetime
from app.schemas.prediction import (DemandeTarif, ReponseTarif, DemandeMaintenance, ReponseMaintenance,
                                        DemandeOptimisation, ReponseProfitabilite, ReponseOptimisation)

from app.services import ml_logique

router = APIRouter()

# Route de prediciton tqrif 
@router.post("/predict-fare", response_model=ReponseTarif)
async def router_predict_fare(payload: DemandeTarif):
    try:
        tarif, statut = ml_logique.calculer_estimation_tarif(
            distance = payload.distance_km,
            type_vehicule=payload.type_vehicule,
            lat_dep = payload.latitude_depart,
            lng_dep = payload.longitude_depart,
            lat_arr = payload.latitude_arrivee,
            lng_arr = payload.longitude_arrivee,
            mode_transport = payload.mode_transport,
            poids_kg = payload.poids_kg,
            types_colis = payload.type_colis
        )
        return {
            "tarif_estime": tarif,
            "statut_rentabilite" : statut,
            "timestamp": datetime.now().isoformat()
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne du serveur: {str(e)}")



# Route de prediction maintenance
@router.post("/predict-maintenance", response_model=ReponseMaintenance)
async def route_predict_maintenance(payload: DemandeMaintenance):
    resultat = ml_logique.predire_prochaine_maintenance(
        kilometrage_actuel = payload.kilometrage_actuel,
        age_vehicule_mois = payload.age_vehicule_mois,
        dernier_entretien_jours = payload.dernier_entretien_jours,
        type_vehicule = payload.type_vehicule,
        condition_route = payload.condition_route
    )
    return resultat

# Route d'optimisation de trajet
@router.post("/optimize-router", response_model=ReponseOptimisation)
async def router_optimize_route(payload: DemandeOptimisation):
    try:
        depart_dict = payload.point_depart.model_dump()
        livraisons_dict = [point.model_dump() for point in payload.points_livraison]
        points_trias, distance = ml_logique.optimiser_ordre_trajet(depart_dict, livraisons_dict)
        return {
            "points_ordonnes" : points_trias,
            "distance_totale_km": distance
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du calcul d'optimisation de la tournée : {str(e)}"
        )

# route ANALYTICS
@router.get("/analytics/profitability", response_model=ReponseProfitabilite)
async def route_profitability(types_analyses: str = Query("mensuel", description="Choisis l'echelle de temps")): 
    parametre_propre = types_analyses
    if "?" in parametre_propre:
        # On découpe après le '=' pour récupérer uniquement la valeur ("annuel", "quotidien", etc.)
        parametre_propre = parametre_propre.split("=")[-1]
    
    # On nettoie les espaces et les majuscules éventuelles
    parametre_propre = parametre_propre.strip().lower()

    # On passe le paramètre propre à la logique Pandas
    analyses = ml_logique.generer_analyses_rentabilite(type_analyse=parametre_propre)
    return analyses