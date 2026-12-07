"""
FreshTrack Vision API - Image-based freshness analysis endpoint.
Accepts a produce photo upload and returns a Good/Bad freshness verdict.
"""

from typing import Optional, Dict, Any
from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from app.services.image_analysis import analyze_image_bytes

router = APIRouter(prefix="/vision", tags=["Image Analysis"])

MAX_BYTES = 8 * 1024 * 1024  # 8 MB upload cap


@router.post("/analyze-image", summary="Analyze produce freshness from a photo")
async def analyze_image(
    file: UploadFile = File(..., description="Produce image (JPEG/PNG)"),
    fruit: Optional[str] = Form(None, description="Optional produce name for labeling"),
) -> Dict[str, Any]:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image (JPEG or PNG).")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 8 MB).")

    try:
        result = analyze_image_bytes(data, fruit=fruit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {e}")

    if fruit:
        result["fruit"] = fruit
    return result
