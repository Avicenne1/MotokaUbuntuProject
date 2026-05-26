import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

class MotokaDataGenerator:
    """
    Générateur de données modulaire pour le projet Motoka.
    Génère des données de courses et de dépenses réalistes et conformes au schéma SQL.
    """
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        # Coordonnées de base pour Goma, RDC
        self.goma_lat = -1.671
        self.goma_lon = 29.224

    def generer_coordonnees_arrivee(self, lat_dep: float, lon_dep: float, distance_km: float) -> tuple:
        """Calcule des coordonnées d'arrivée réalistes selon une distance donnée."""
        # Approximation : 1 degré de latitude/longitude vaut environ 111 km
        changement_lat = (distance_km / 111.0) * random.choice([-1, 1]) * random.uniform(0.5, 1.0)
        changement_lon = (distance_km / 111.0) * random.choice([-1, 1]) * random.uniform(0.5, 1.0)
        return round(lat_dep + changement_lat, 5), round(lon_dep + changement_lon, 5)

    def run_pipeline_courses(self, n_lignes: int = 200) -> pd.DataFrame:
        """Pipeline de génération de l'historique des courses (Table courses)."""
        vehicules = ['moto', 'taxi', 'bus', 'camion'] # Conforme ENUM SQL [cite: 100]
        multiplicateurs = {'moto': 350, 'taxi': 600, 'bus': 300, 'camion': 1200}
        
        donnees = []
        date_debut = datetime(2026, 1, 1)

        for i in range(n_lignes):
            # 1. Variables de base
            distance = round(random.uniform(2.0, 45.0), 2)
            type_v = random.choice(vehicules)
            
            # Génération d'une date étalée sur les premiers mois de 2026
            date_course = date_debut + timedelta(days=random.randint(0, 130), hours=random.randint(6, 22))
            est_weekend = 1 if date_course.weekday() >= 5 else 0
            
            # Coordonnées géographiques à Goma [cite: 214, 215, 218, 219]
            lat_dep = round(self.goma_lat + random.uniform(-0.05, 0.05), 5)
            lon_dep = round(self.goma_lon + random.uniform(-0.05, 0.05), 5)
            lat_arr, lon_arr = self.generer_coordonnees_arrivee(lat_dep, lon_dep, distance)

            # 2. Modèle mathématique réaliste pour le Prix Réel (Cible ML)
            coeff_base = multiplicateurs[type_v]
            # Le prix augmente le week-end et comporte une part d'aléa (embouteillages, négociations)
            prix_base = distance * coeff_base
            bonus_weekend = prix_base * 0.15 if est_weekend else 0
            bruit_aleatoire = random.uniform(-prix_base * 0.08, prix_base * 0.12)
            
            prix_reel = max(1500.0, round(prix_base + bonus_weekend + bruit_aleatoire, -2)) # Arrondi à la centaine près

            # 3. Structure stricte de la base de données du backend [cite: 211, 220, 222, 223, 225]
            donnees.append({
                "Idcource": i + 1,
                "created_at": date_course.strftime("%Y-%m-%d %H:%M:%S"),
                "Distance_Km": distance,
                "LatitudeDepart": lat_dep,
                "LongitudeDepart": lon_dep,
                "LatitudeArrivee": lat_arr,
                "LongitudeArrive": lon_arr,
                "TypeVehicule": type_v, # Sera mappé depuis Vehicules/Chauffeurs en SQL [cite: 100, 224]
                "PrixEstime": round(prix_base, 2),
                "PrixReel": prix_reel,
                "statut_enum": "termine"
            })

        return pd.DataFrame(donnees)

    def run_pipeline_depenses(self, n_lignes: int = 60) -> pd.DataFrame:
        """Pipeline de génération des dépenses d'agences (Table depenses)."""
        types_depenses = ['carburant', 'salaire', 'maintenance', 'assurance', 'taxe', 'autre'] # Enums SQL [cite: 120]
        donnees = []
        date_debut = datetime(2026, 1, 1)

        for i in range(n_lignes):
            type_d = random.choice(types_depenses)
            date_dep = date_debut + timedelta(days=random.randint(0, 130))
            
            # Montants réalistes selon le type de dépense en Francs Congolais (FC)
            if type_d == 'carburant':
                montant = round(random.uniform(15000, 75000), -2)
            elif type_d == 'maintenance':
                montant = round(random.uniform(50000, 250000), -2)
            elif type_d == 'salaire':
                montant = round(random.uniform(300000, 600000), -2)
            else:
                montant = round(random.uniform(10000, 45000), -2)

            # Structure stricte de la table depenses [cite: 117, 119, 120, 121, 123]
            donnees.append({
                "IdDepense": i + 1,
                "Libelle": f"Dépense automatique {type_d}",
                "Montant": montant,
                "typeDepense_ENUM": type_d,
                "Date_Depense": date_dep.strftime("%Y-%m-%d %H:%M:%S"),
                "Idagence": random.choice([1, 2, 3]) # Simule la répartition par agences [cite: 123]
            })

        return pd.DataFrame(donnees)

    def sauvegarder(self, df_courses: pd.DataFrame, df_depenses: pd.DataFrame, dossier_cible: str = "app/data/processed"):
        """Sauvegarde les DataFrames générés dans le dossier cible."""
        os.makedirs(dossier_cible, exist_ok=True)
        
        path_courses = os.path.join(dossier_cible, "course_simulee.csv")
        path_depenses = os.path.join(dossier_cible, "depenses_simulees.csv")
        
        df_courses.to_csv(path_courses, index=False)
        df_depenses.to_csv(path_depenses, index=False)
        
        print(f"✅ Pipeline terminé avec succès ! Fichiers sauvegardés dans '{dossier_cible}'.")
        print(f"   -> {len(df_courses)} lignes ajoutées dans courses_reelles.csv")
        print(f"   -> {len(df_depenses)} lignes ajoutées dans depenses_reelles.csv")

if __name__ == "__main__":
    # Déclenchement automatique du pipeline de simulation
    generator = MotokaDataGenerator()
    df_c = generator.run_pipeline_courses(n_lignes=250) # 250 courses volumineuses et variées
    df_d = generator.run_pipeline_depenses(n_lignes=80)  # 80 lignes de dépenses d'agences
    generator.sauvegarder(df_c, df_d)