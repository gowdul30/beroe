"""
SQLite Mock Database - Supplier Risk Data
============================================
Creates and seeds an SQLite database with a `supplier_risk` table
containing structured risk and compliance data.
"""

import sqlite3
import os
from pathlib import Path

# Database lives alongside this module
DB_DIR = Path(__file__).resolve().parent
DB_PATH = DB_DIR / "procurement.db"


# ── Schema ────────────────────────────────────────────────────────────────────

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS supplier_risk (
    supplier_id     TEXT PRIMARY KEY,
    supplier_name   TEXT NOT NULL,
    category        TEXT NOT NULL,
    financial_risk_score INTEGER NOT NULL,
    esg_compliance  TEXT NOT NULL,
    operational_risk TEXT NOT NULL,
    last_audit_date TEXT NOT NULL
);
"""


# ── Seed Data ─────────────────────────────────────────────────────────────────

SUPPLIER_ROWS = [
    ("SUP-001", "LithiumCorp", "Raw Materials", 85, "Pass", "Low", "2025-10-15"),
    ("SUP-002", "Cobalt Dynamics", "Raw Materials", 42, "Fail", "High", "2025-05-20"),
    ("SUP-003", "NeoMinerals", "Raw Materials", 92, "Pass", "Low", "2026-01-10"),
    ("SUP-004", "Global Packaging", "Packaging", 78, "Pending", "Medium", "2025-11-05"),
    ("SUP-005", "ChemSafe Logistics", "Logistics", 88, "Pass", "Low", "2025-12-01"),
]


# ── Database Operations ───────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    """Returns a connection to the procurement database."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def seed_database(force: bool = False) -> Path:
    """
    Creates and seeds the procurement database.

    Args:
        force: If True, drops existing tables and re-seeds.

    Returns:
        Path to the created database file.
    """
    if DB_PATH.exists() and not force:
        print(f"[DB] Database already exists at {DB_PATH}. Use force=True to re-seed.")
        return DB_PATH

    conn = get_connection()
    cursor = conn.cursor()

    if force:
        cursor.execute("DROP TABLE IF EXISTS past_orders")
        cursor.execute("DROP TABLE IF EXISTS inventory")
        cursor.execute("DROP TABLE IF EXISTS supplier_risk")

    cursor.executescript(SCHEMA_SQL)

    cursor.executemany(
        "INSERT OR REPLACE INTO supplier_risk VALUES (?, ?, ?, ?, ?, ?, ?)",
        SUPPLIER_ROWS,
    )

    conn.commit()
    conn.close()

    print(f"[DB] Seeded database at {DB_PATH}")
    print(f"     -> {len(SUPPLIER_ROWS)} supplier risk records")
    return DB_PATH


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    seed_database(force=True)
