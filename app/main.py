from fastapi import FastAPI
from app.api.endpoints import router as ai_router

app = FastAPI(
    title= "Motoka AI engine",
    description = "Microservice d'IA et de Business Intelligence pour l'application Motoka",
    version = "0.0.0"
)

# Inclusion de toutes les routes sous le préfixe /api/ai
app.include_router(ai_router, prefix="/api/ai", tags=["IA prédictive et BI"])