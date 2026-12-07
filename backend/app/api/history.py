"""
FreshTrack Analysis History API (MongoDB-backed)
Persists prediction/analysis audit records to MongoDB Atlas so history is
retained across browsers and devices (replacing browser localStorage).
"""

from typing import List, Optional, Any, Dict
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from pymongo import DESCENDING

from app.database.mongodb import get_history_collection, is_available

router = APIRouter(tags=["History"])


class HistoryEntry(BaseModel):
    id: Optional[str] = Field(None, description="Client-generated record id, e.g. ANALYSIS-1699999999999")
    timestamp: Optional[int] = Field(None, description="Epoch milliseconds when the analysis ran")
    fruit: str = Field(..., example="Apple")
    fruit_type: Optional[str] = Field(None, example="Apple")
    # Environmental readings are optional (absent for Photo-based analyses)
    temperature_c: Optional[float] = Field(None, example=4.0)
    humidity_percent: Optional[float] = Field(None, example=92.0)
    light_lux: Optional[float] = Field(None, example=8.0)
    co2_ppm: Optional[float] = Field(None, example=300)
    actual_quality: Optional[str] = Field(None, example="Good")
    predicted_quality: str = Field(..., example="Good")
    confidence_score: Optional[float] = Field(None, example=99.4)
    source: Optional[str] = Field(None, example="Manual Reading")
    is_manual: Optional[bool] = Field(True)
    diagnosis: Optional[str] = Field(None, example="Optimal storage environment")


class HistoryResponse(BaseModel):
    success: bool
    count: int
    records: List[Dict[str, Any]]
    storage: str = "mongodb"


def _serialize(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Strips Mongo's internal _id so the document is JSON-serializable."""
    doc.pop("_id", None)
    return doc


@router.post("/history", summary="Save an analysis record to history")
def save_history(entry: HistoryEntry) -> Dict[str, Any]:
    col = get_history_collection()
    if col is None:
        raise HTTPException(status_code=503, detail="MongoDB is not configured on the server.")

    doc = entry.model_dump()
    if not doc.get("fruit_type"):
        doc["fruit_type"] = doc.get("fruit")

    try:
        if doc.get("id"):
            # Upsert by client id to avoid duplicates on retries
            col.replace_one({"id": doc["id"]}, doc, upsert=True)
        else:
            col.insert_one(doc)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save history: {e}")

    return {"success": True, "id": doc.get("id")}


@router.get("/history", response_model=HistoryResponse, summary="List analysis history records")
def list_history(
    fruit: Optional[str] = Query(None, description="Filter by fruit commodity (case-insensitive)"),
    limit: int = Query(100, ge=1, le=500, description="Maximum records to return"),
) -> HistoryResponse:
    col = get_history_collection()
    if col is None:
        raise HTTPException(status_code=503, detail="MongoDB is not configured on the server.")

    query: Dict[str, Any] = {}
    if fruit and fruit.lower() != "all":
        # Match either fruit or fruit_type, case-insensitive
        query["$or"] = [
            {"fruit": {"$regex": f"^{fruit}$", "$options": "i"}},
            {"fruit_type": {"$regex": f"^{fruit}$", "$options": "i"}},
        ]

    try:
        cursor = col.find(query).sort("timestamp", DESCENDING).limit(limit)
        records = [_serialize(d) for d in cursor]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch history: {e}")

    return HistoryResponse(success=True, count=len(records), records=records)


@router.delete("/history/{record_id}", summary="Delete a single history record by id")
def delete_history(record_id: str) -> Dict[str, Any]:
    col = get_history_collection()
    if col is None:
        raise HTTPException(status_code=503, detail="MongoDB is not configured on the server.")

    result = col.delete_one({"id": record_id})
    return {"success": True, "deleted": result.deleted_count}


@router.get("/history-status", summary="Check MongoDB connectivity")
def history_status() -> Dict[str, Any]:
    return {"mongodb_available": is_available()}
