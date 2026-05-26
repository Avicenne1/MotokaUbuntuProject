from pydantic import BaseModel, Field
from typing import List, Optional

# Module 4 : Estimation Tarif

class DemandeTarif(BaseModel):
    distance_km: float = Field(..., description="Distance en kilomètres")
    latitude_depart: float = Field(..., description="Latitude du point de départ")
    longitude_depart: float = Field(..., description="Longitude du point de départ")
    latitude_arrivee: float = Field(..., description="Latitude de l'arrivée")
    longitude_arrivee: float = Field(..., description="Longitude de l'arrivée")
    type_vehicule: str = Field(..., description="Type de véhicule (ex: 'voiture', 'moto', 'camion')")
    mode_transport: Optional[str] = Field("colis", description="Mode de transport véhicule complet ou colis")
    poids_kg: Optional[float] = Field(0.0, description="Poids du colis en kg")
    type_colis: Optional[str] = Field('autre', description="Type de colis(electronique, sac de vivre)")

class ReponseTarif(BaseModel):
    tarif_estime: float 
    statut_rentabilite: str  

# Module 3 MAINTENANCE Predictive

class DemandeMaintenance(BaseModel):
    kilometrage_actuel: float = Field(..., description="Kilométrage actuel du véhicule")
    age_vehicule_mois: int = Field(..., description="Âge du véhicule en mois")
    dernier_entretien_jours: int = Field(..., description="Nombre de jours depuis le dernier entretien")
    type_vehicule:str = "taxi"
    condition_route:str = "dificile"

class ReponseMaintenance(BaseModel): 
    jours_restants : int 
    niveau_alerte: str 
    cause : str
    type_vehicule:str
    facteur_usure_applique:float

# Module 4 OPTIMISATION DU TRAJET
class PointGPS(BaseModel):
    id : int = Field(..., description="L'identifiant unique (0 pour le départ, Idcourse pour les livraisons)")
    lat:float = Field(..., description='Latitude numeriqu précise')
    lng:float = Field(..., description="Longitude numérique précise")

class DemandeOptimisation(BaseModel):
    point_depart: PointGPS = Field(..., descripption= "Coordonnées GPS et ID du point de départ du chauffeur")
    points_livraison: List[PointGPS] = Field(..., description="Liste des adresses de livraison en attente à optimiser")

class ReponseOptimisation(BaseModel):
    points_ordonnes: List[int] = Field(..., description='Liste ordonnées des IDs de courses à suivre ') 
    distance_totale_km: float = Field(..., description="Distance total calculée en kilomètres")

# Module 7 et 8 : Analytic 

class ReponseProfitabilite(BaseModel):
    granularite: str = Field(..., example="Mensuel", description = "mensuel, quotidien, annuel, hebdomadaire")
    labels : List[str] = Field(..., description= "revenu selons données correspondantes")
    revenus : List[float] = Field(..., descritpion = "revenus sur une période secectionnée ")
    depenses : List[float] = Field(..., description= "depense sur une période selectionné")
    taux_rentabilite_global: float