"""
Beroe Orchestrator State Definition
=============================
Central TypedDict that flows through every node in the LangGraph workflow.
"""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict


class ProcurementState(TypedDict):
    """
    Shared state object for the Beroe Market Intelligence & Risk Orchestrator.
    """

    sourcing_request: str
    gathered_data: Annotated[list[str], add]
    risk_data: dict
    episodic_context: str
    iteration_count: int
    sourcing_report: str
