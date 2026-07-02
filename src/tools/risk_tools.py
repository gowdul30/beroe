"""
Risk Database Tools - Structured Tool Calling
==============================================
LangChain tools with strict Pydantic JSON schemas for querying the
mock SQLite procurement database for supplier risk and compliance.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Optional

from pydantic import BaseModel, Field
from langchain_core.tools import tool

from src.db.seed_database import DB_PATH, get_connection

logger = logging.getLogger(__name__)


# ── Pydantic Input Schemas ────────────────────────────────────────────────────

class CheckSupplierRiskInput(BaseModel):
    """Input schema for supplier risk lookup."""

    supplier_name: str = Field(
        description=(
            "Name or partial name of the supplier to search for. "
            "Uses fuzzy matching. Example: 'LithiumCorp', 'Cobalt Dynamics'."
        )
    )


# ── Tool Implementations ─────────────────────────────────────────────────────

@tool(args_schema=CheckSupplierRiskInput)
def check_supplier_risk(supplier_name: str) -> str:
    """
    Query current supplier risk and compliance scores from the database.

    Returns supplier details including financial risk score, ESG compliance status,
    operational risk, and the date of their last audit. Use this to assess whether
    a supplier is safe to work with.
    """
    conn = get_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM supplier_risk WHERE supplier_name LIKE ?"
    params: list = [f"%{supplier_name}%"]

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        return f"No supplier found matching '{supplier_name}'."

    results = []
    for row in rows:
        item = {
            "supplier_id": row["supplier_id"],
            "supplier_name": row["supplier_name"],
            "category": row["category"],
            "financial_risk_score": row["financial_risk_score"],
            "esg_compliance": row["esg_compliance"],
            "operational_risk": row["operational_risk"],
            "last_audit_date": row["last_audit_date"],
            "is_high_risk": row["financial_risk_score"] < 50 or row["esg_compliance"] == "Fail",
        }
        results.append(item)

    logger.info(f"[Risk DB] Supplier query '{supplier_name}' returned {len(results)} items.")
    return json.dumps(results, indent=2)
