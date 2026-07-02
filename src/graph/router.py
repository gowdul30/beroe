"""
Edge Routing Logic
===================
Conditional routing functions that determine the next node in the
LangGraph workflow based on the current state.
"""

from __future__ import annotations

import logging
from typing import Literal

from src.state import ProcurementState

logger = logging.getLogger(__name__)

# Maximum number of agent iterations before forcing a decision
MAX_ITERATIONS = 4


def route_after_entry(
    state: ProcurementState,
) -> Literal["intelligence_agent", "risk_agent"]:
    """
    Routes after episodic memory injection.

    Strategy:
    - If the request mentions specific suppliers or risk -> check risk first
    - Otherwise -> start with intelligence research (default path)
    """
    request = state["sourcing_request"].lower()

    risk_keywords = [
        "supplier", "vendor", "risk", "compliance",
        "esg", "financial", "audit", "score",
    ]

    if any(kw in request for kw in risk_keywords):
        logger.info("[Router] Entry -> risk_agent (supplier-focused request)")
        return "risk_agent"

    logger.info("[Router] Entry -> intelligence_agent (default path)")
    return "intelligence_agent"


def route_after_intelligence(
    state: ProcurementState,
) -> Literal["risk_agent", "sourcing_manager"]:
    """
    Routes after intelligence agent completes.
    """
    iteration = state.get("iteration_count", 0)
    has_risk_data = bool(state.get("risk_data", {}))

    if iteration >= MAX_ITERATIONS:
        logger.info(
            f"[Router] After intelligence -> sourcing_manager (iteration limit {MAX_ITERATIONS} reached)"
        )
        return "sourcing_manager"

    if has_risk_data:
        logger.info("[Router] After intelligence -> sourcing_manager (Risk data already gathered)")
        return "sourcing_manager"

    logger.info("[Router] After intelligence -> risk_agent (need Risk data)")
    return "risk_agent"


def route_after_risk(
    state: ProcurementState,
) -> Literal["intelligence_agent", "sourcing_manager"]:
    """
    Routes after risk agent completes.
    """
    iteration = state.get("iteration_count", 0)
    gathered = state.get("gathered_data", [])

    has_intelligence = any("[Market Intelligence]" in g for g in gathered)

    if iteration >= MAX_ITERATIONS:
        logger.info(
            f"[Router] After risk -> sourcing_manager (iteration limit {MAX_ITERATIONS} reached)"
        )
        return "sourcing_manager"

    if not has_intelligence:
        logger.info("[Router] After risk -> intelligence_agent (need Intelligence data)")
        return "intelligence_agent"

    logger.info("[Router] After risk -> sourcing_manager (both data sources gathered)")
    return "sourcing_manager"
