import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import numpy as np

# Chargement des données
COURSES_PATH = os.path.join(os.path.dirname(__file__), "data/processed/course_simulee.csv")
if not os.path.exists(COURSES_PATH):
    raise FileNotFoundError(f"Le fichier {COURSES_PATH} n'a pas été trouvé.")

df_courses = pd.read_csv(COURSES_PATH)
print(f"Début du pipeline ML. Lignes brutes détectées : {len(df_courses)}")

# Nettoyage
champs_critiques = ['created_at', 'Distance_Km', 'LatitudeDepart', 'LatitudeArrivee',
                    'LongitudeDepart', 'LongitudeArrive', 'TypeVehicule', 'PrixReel']
df_courses = df_courses.dropna(subset=champs_critiques)
df_courses = df_courses[
    (df_courses['Distance_Km'] > 0) &
    (df_courses['PrixReel'] > 0) &
    (df_courses['LatitudeDepart'] != 0) &
    (df_courses['LatitudeArrivee'] != 0) &
    (df_courses['LongitudeDepart'] != 0) &
    (df_courses['LongitudeArrive'] != 0)
]
print(f"Nettoyage terminé. Lignes valides conservées : {len(df_courses)}")

# Feature engineering
df_courses['created_at'] = pd.to_datetime(df_courses['created_at'])
df_courses['est_weekend'] = (df_courses['created_at'].dt.day_of_week >= 5).astype(int)
df_courses['mois_saison'] = df_courses['created_at'].dt.month

# Encodage
X_brut = df_courses[['Distance_Km', 'LatitudeDepart', 'LongitudeDepart',
                     'LatitudeArrivee', 'LongitudeArrive', 'TypeVehicule',
                     'est_weekend', 'mois_saison']]
X_encode = pd.get_dummies(X_brut, columns=['TypeVehicule'], dtype=int)
y = df_courses['PrixReel']

# Sauvegarde des colonnes
os.makedirs("models", exist_ok=True)
joblib.dump(X_encode.columns.tolist(), "models/colonnes_modele.pkl")

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X_encode, y, test_size=0.2, random_state=42)

# Entraînement Random Forest
model_rf = RandomForestRegressor(
    n_estimators=200,   # nombre d’arbres
    max_depth=None,     # profondeur libre
    random_state=42,
    n_jobs=-1           # parallélisation
)
model_rf.fit(X_train, y_train)
y_pred = model_rf.predict(X_test)

# Évaluation
score_r2 = r2_score(y_test, y_pred)
erreur_moyenne = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("="*60)
print("ÉVALUATION DU MODELE RANDOM FOREST")
print(f" -> Score de précision R² : {score_r2:.2%}")
print(f" -> Erreur absolue moyenne : {erreur_moyenne:.2f} FC")
print(f" -> RMSE : {rmse:.2f} FC")
print("="*60)

# Sauvegarde du modèle
joblib.dump(model_rf, "models/model_motoka_rf.pkl")
print("Nouveau modèle Random Forest enregistré sous models/model_motoka_rf.pkl")
