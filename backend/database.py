import sqlite3
import os
from datetime import datetime

# Allow overriding DB path via environment variable, defaulting to project root pawprint.db
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "pawprint.db")
DB_PATH = os.environ.get("PAWPRINT_DB_PATH", DEFAULT_DB_PATH)


def init_db():
    """
    Initialize the SQLite database and create required tables and indices.
    Enables Write-Ahead Logging (WAL) mode for improved concurrent read performance.
    """
    with sqlite3.connect(DB_PATH, timeout=10.0) as conn:
        c = conn.cursor()
        # Enable WAL mode for thread safety and performance
        c.execute("PRAGMA journal_mode=WAL;")

        c.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp  TEXT    NOT NULL,
                animal     TEXT    NOT NULL,
                confidence REAL    NOT NULL,
                age_group  TEXT,
                wildness   TEXT,
                risk       TEXT
            )
        """)

        c.execute("""
            CREATE INDEX IF NOT EXISTS idx_scans_timestamp
            ON scans (timestamp DESC)
        """)


def save_scan(data: dict):
    """
    Persist a prediction result record into the scan history table.
    
    Args:
        data (dict): Prediction result containing animal name, confidence, age group,
                     wildness level, and risk level.
    """
    with sqlite3.connect(DB_PATH, timeout=10.0) as conn:
        c = conn.cursor()
        c.execute(
            """
            INSERT INTO scans (timestamp, animal, confidence, age_group, wildness, risk)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                data.get("animal", "Unknown"),
                data.get("confidence", 0.0),
                data.get("estimated_age_group", "Unknown"),
                data.get("wildness_level", "Unknown"),
                data.get("human_risk_level", "Unknown"),
            ),
        )


def get_recent_scans(limit: int = 20) -> list[dict]:
    """
    Retrieve the most recent scan records sorted by timestamp descending.
    
    Args:
        limit (int): Maximum number of records to return (default: 20).
        
    Returns:
        list[dict]: List of scan record dictionaries.
    """
    with sqlite3.connect(DB_PATH, timeout=10.0) as conn:
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute(
            "SELECT * FROM scans ORDER BY id DESC LIMIT ?",
            (limit,)
        )
        rows = c.fetchall()
        return [dict(row) for row in rows]
