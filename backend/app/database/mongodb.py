"""
FreshTrack MongoDB (Atlas) Connection Module
Provides a lazily-initialized MongoClient singleton and accessors for the
analysis/prediction history collection.
"""

from typing import Optional
from pymongo import MongoClient, DESCENDING
from pymongo.collection import Collection
from pymongo.database import Database

from app.config import settings

_client: Optional[MongoClient] = None
_db: Optional[Database] = None

HISTORY_COLLECTION = "analysis_history"


def get_client() -> Optional[MongoClient]:
    """Returns a cached MongoClient, or None if no MONGODB_URI is configured."""
    global _client
    if not settings.MONGODB_URI:
        return None
    if _client is None:
        _client = MongoClient(settings.MONGODB_URI, serverSelectionTimeoutMS=8000)
    return _client


def get_db() -> Optional[Database]:
    """Returns the configured database handle, or None if Mongo is not configured."""
    global _db
    client = get_client()
    if client is None:
        return None
    if _db is None:
        _db = client[settings.MONGODB_DB]
    return _db


def get_history_collection() -> Optional[Collection]:
    """Returns the analysis_history collection, ensuring helpful indexes exist."""
    db = get_db()
    if db is None:
        return None
    col = db[HISTORY_COLLECTION]
    # Idempotent index creation (safe to call repeatedly)
    col.create_index([("timestamp", DESCENDING)])
    col.create_index("id", unique=True, sparse=True)
    return col


def is_available() -> bool:
    """Pings the server to confirm connectivity. Never raises."""
    try:
        client = get_client()
        if client is None:
            return False
        client.admin.command("ping")
        return True
    except Exception:
        return False
