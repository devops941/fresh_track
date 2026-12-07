from fastapi import APIRouter
from app.api.health import router as health_router
from app.api.analysis import router as analysis_router
from app.api.predictions import router as predictions_router
from app.api.history import router as history_router
from app.api.vision import router as vision_router

api_router = APIRouter(prefix="/api")

# Mount sub-routers
api_router.include_router(health_router)
api_router.include_router(analysis_router)
api_router.include_router(predictions_router)
api_router.include_router(history_router)
api_router.include_router(vision_router)

__all__ = ["api_router"]
