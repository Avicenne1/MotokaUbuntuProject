import pytest
from datetime import datetime
from app.services.ml_logique import calculer_estimation_tarif

# Cas 1 : Trajet classique en mode privé
def test_tarif_prive_taxi():
    tarif, statut = calculer_estimation_tarif(
        distance=10,
        type_vehicule="taxi",
        lat_dep=-1.6788,
        lng_dep=29.2218,
        lat_arr=-1.6740,
        lng_arr=29.2285,
        mode_transport="prive"
    )
    assert tarif >= 1500  # toujours au-dessus du minimum
    # On vérifie qu'un des mots-clés de rentabilité est bien inclus dans la chaîne
    assert any(mot in statut for mot in ["Optimal", "Acceptable", "Faible"])

# Cas 2 : Envoi de colis électronique
def test_tarif_colis_electronique():
    tarif, statut = calculer_estimation_tarif(
        distance=15,
        type_vehicule="taxi",
        lat_dep=-1.6788,
        lng_dep=29.2218,
        lat_arr=-1.6740,
        lng_arr=29.2285,
        mode_transport="colis",
        poids_kg=10,
        types_colis="electronique"
    )
    assert tarif >= 1500
    assert "colis" in statut.lower()  # .lower() gère les majuscules/minuscules

# Cas 3 : Distance négative (erreur attendue)
def test_distance_negative():
    with pytest.raises(ValueError):
        calculer_estimation_tarif(
            distance=-5,
            type_vehicule="moto",
            lat_dep=-1.6788,
            lng_dep=29.2218,
            lat_arr=-1.6740,
            lng_arr=29.2285
        )

# Cas 4 : Poids nul avec type sac_riz (poids par défaut 25kg)
def test_colis_sac_riz_poids_defaut():
    tarif, statut = calculer_estimation_tarif(
        distance=20,
        type_vehicule="camion",
        lat_dep=-1.6788,
        lng_dep=29.2218,
        lat_arr=-1.6740,
        lng_arr=29.2285,
        mode_transport="colis",
        poids_kg=0,
        types_colis="sac_riz"
    )
    assert tarif >= 1500
    assert "colis" in statut.lower()

# Cas 5 : Fallback si modèle indisponible
def test_fallback_modele_indisponible(monkeypatch):
    from app.services import ml_logique
    monkeypatch.setattr(ml_logique, "modele_ml", None)
    monkeypatch.setattr(ml_logique, "colonnes_modele", None)

    tarif, statut = calculer_estimation_tarif(
        distance=10,
        type_vehicule="moto",
        lat_dep=-1.6788,
        lng_dep=29.2218,
        lat_arr=-1.6740,
        lng_arr=29.2285,
        mode_transport="prive"  # On force privé pour tester la formule brute de secours
    )
    assert "Secours" in statut
    assert tarif == 10 * 300  # distance * multiplicateur moto