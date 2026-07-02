"""
Sourcing Manager Node
==============================
Terminal LangGraph node that synthesizes all gathered intelligence
and supplier risk data into a final Sourcing Recommendation Report.
"""

from __future__ import annotations

import logging
import json
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.state import ProcurementState
from src.utils.rate_limit import with_rate_limit_retry

logger = logging.getLogger(__name__)

# ── System Prompt ─────────────────────────────────────────────────────────────

SOURCING_MANAGER_SYSTEM_PROMPT = """\
You are the Beroe Sourcing Manager. You have been provided with:
1. Market Intelligence (pricing forecasts, logistics trends, macro factors)
2. Supplier Risk Data (financial stability, ESG compliance)
3. Historical context from past sourcing decisions (if available)

Your task is to synthesize ALL of this information into a clear, actionable
Sourcing Recommendation Report. Your response MUST include:

## Strategic Recommendation
- Clear action plan for sourcing the requested commodity/service
- Advise on timing (e.g., buy now vs. wait for price drop) based on intelligence

## Market Overview
- Summarize the current market trends, price forecasts, and supply chain risks

## Supplier Risk Profile
- Evaluate the identified suppliers based on their financial and ESG scores
- Clearly flag any suppliers that are high risk or non-compliant

## Sourcing Action Plan
- Step-by-step next actions for the procurement team

Be specific. Cite exact numbers, dates, and snippets from the market intelligence provided.
"""


# ── Node Function ─────────────────────────────────────────────────────────────

@with_rate_limit_retry(max_retries=2, wait_seconds=60)
def sourcing_manager_node(state: ProcurementState) -> dict:
    """
    Produces the final sourcing report by synthesizing all gathered data.
    """
    logger.info("[Node] sourcing_manager - Synthesizing final report")

    request = state["sourcing_request"]
    gathered = state.get("gathered_data", [])
    risk_data = state.get("risk_data", {})
    episodic = state.get("episodic_context", "")

    # Compile all gathered intelligence
    intelligence_report = "\n\n" + "=" * 60 + "\n\n"
    intelligence_report = intelligence_report.join(gathered)

    # Compile risk data
    risk_str = json.dumps(risk_data, indent=2) if risk_data else "No supplier risk data queried."

    # Build the prompt
    context_parts = [f"## Original Sourcing Request\n{request}"]

    if episodic:
        context_parts.append(
            f"## Historical Context (Episodic Memory)\n{episodic}"
        )

    context_parts.append(
        f"## Gathered Intelligence\n{intelligence_report}"
    )

    context_parts.append(
        f"## Supplier Risk Data (Structured)\n{risk_str}"
    )

    full_context = "\n\n".join(context_parts)

    # LLM call for final synthesis (no tools needed)
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.1)

    messages = [
        SystemMessage(content=SOURCING_MANAGER_SYSTEM_PROMPT),
        HumanMessage(content=full_context),
    ]

    response = llm.invoke(messages)
    
    synthesis = response.content
    if isinstance(synthesis, list):
        synthesis = "".join([b.get("text", "") for b in synthesis if isinstance(b, dict)])

    logger.info(f"[Node] sourcing_manager - Completed. Report length: {len(synthesis)}")

    return {
        "sourcing_report": synthesis
    }
