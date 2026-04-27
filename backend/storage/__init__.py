"""SQLite-backed storage layer.

Re-exports the `db` module so callers can keep using the familiar pattern:
    from backend.storage import db
    db.list_campaigns(conn)
"""

from backend.storage import db

__all__ = ["db"]
