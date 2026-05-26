import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Chargement de donnée on reste encore sur un chargement depuis un fichier cvs avant de basculer vers une api
COURSES_PATH = os.path.join(os.path.dirname(__file__), "data/processed/course_simulee.csv")
if not os.path.exists(COURSES_PATH):
    raise FileNotFoundError(f"Le fichier {COURSES_PATH} n'a pas été trouvé.")

df_courses = pd.read_csv(COURSES_PATH)
print(f"Debut du pipeline ML. Ligne brutes détectées : {len(df_courses)}")

# Netoyage et validation  de données reçues 
champs_critiques = ['created_at', 'Distance_Km', 'LatitudeDepart', 'LatitudeArrivee', 'LongitudeDepart', 
                    'LongitudeArrive','TypeVehicule', 'PrixReel' ]
df_courses = df_courses.dropna(subset=champs_critiques)
df_courses = df_courses[
    (df_courses['Distance_Km']>0)&
    (df_courses['PrixReel']>0)&
    (df_courses['LatitudeDepart'] !=0)&
    (df_courses['LatitudeArrivee'] !=0)&
    (df_courses['LongitudeDepart'] !=0)&
    (df_courses['LongitudeArrive'] !=0)
]
print(f"Netoyage terminé. Lignes valides conservées : {len(df_courses)}")

df_courses['created_at'] = pd.to_datetime(df_courses['created_at'])
df_courses['est_weekend'] = df_courses['created_at'].dt.day_of_week.apply(lambda x:1 if x>=5 else 0)
df_courses['mois_saison'] = df_courses['created_at'].dt.month

#ENCODAGE ET PREPARATION DE MATRICE 
X_brut = df_courses[['Distance_Km',  'LatitudeDepart', 'LongitudeDepart',
                     'LatitudeArrivee', 'LongitudeArrive', 'TypeVehicule',
                     'est_weekend', 'mois_saison']]
X_encode = pd.get_dummies(X_brut, columns=['TypeVehicule'], dtype=int)
y = df_courses['PrixReel']

#SAUVEGARDE de la structure des colonnes 
os.makedirs("models", exist_ok=True)
joblib.dump(X_encode.columns.tolist(), "models/colonnes_modele.pkl")
X_train, X_test, y_train, y_test = train_test_split(X_encode, y, test_size=0.2, random_state=42) #division d'evaluatio entrainement test 80 20

# ENTRAINEMENT 
model_motoka = LinearRegression()
model_motoka.fit(X_train, y_train)
y_pred = model_motoka.predict(X_test) # evqluation de la précision

score_r2 = r2_score(y_test, y_pred)
erreur_moyenne = mean_absolute_error(y_test, y_pred)

print("="*60)
print("RESULTAT DE L'EVALUATION DU MODELE")
print(f" -> Score de précision R² : {round(score_r2 * 100, 2)} %")
print(f" -> Erreur moyenne constatée : {round(erreur_moyenne, 2)} FC")
print("="*60)

# Sauvegarde du modèle valide 
joblib.dump(model_motoka, "models/model_motoka.pkl")
print("Nouveau modèle validé et enregistré sous models/model_motoka.pkl")














