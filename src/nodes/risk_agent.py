"""
Risk Agent Node
================
LangGraph node that uses an LLM with the risk database tools
to fetch and analyze supplier compliance and financial stability.
"""

from __future__ import annotations

import logging
import json
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.state import ProcurementState
from src.tools.risk_tools import check_supplier_risk
from src.utils.rate_limit import with_rate_limit_retry

logger = logging.getLogger(__name__)

# ── System Prompt ─────────────────────────────────────────────────────────────

RISK_AGENT_SYSTEM_PROMPT = """\
You are a strict Supplier Risk and Compliance Analyst. Your job is to query the
database for supplier risk scores and compliance metrics.

You have access to the `check_supplier_risk` tool. Use it to find:
- Financial Risk Scores
- ESG (Environmental, Social, and Governance) Compliance
- Operational Risk
- Last Audit Dates

Based on the sourcing request and intelligence data, identify any mentioned or
potential suppliers, query their risk profiles, and return the structured data.
Be factual, concise, and flag any "High Risk" or "Fail" compliance immediately.
"""


# ── Node Function ─────────────────────────────────────────────────────────────

@with_rate_limit_retry(max_retries=2, wait_seconds=60)
def risk_agent_node(state: ProcurementState) -> dict:
    """
    Executes database queries for supplier risk and synthesizes findings.

    This node:
    1. Binds the check_supplier_risk tool to the LLM.
    2. Allows the LLM to decide which suppliers to query based on state.
    3. Executes the tools and parses the returned JSON.
    4. Updates risk_data and gathered_data.
    """
    logger.info("[Node] risk_agent - Starting supplier risk query")

    request = state["sourcing_request"]
    gathered = "\n".join(state.get("gathered_data", []))

    # Initialize LLM with tool binding
    tools = [check_supplier_risk]
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    # Build the tool lookup map
    tool_map = {t.name: t for t in tools}

    messages = [
        SystemMessage(content=RISK_AGENT_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Sourcing Request: {request}\n\n"
            f"Current Intelligence Gathered:\n{gathered}\n\n"
            f"Identify any relevant suppliers and query their risk profiles. "
            f"Make multiple tool calls if multiple suppliers are involved."
        )),
    ]

    # First LLM call - may produce tool calls
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    from langchain_core.messages import ToolMessage

    tool_results = []
    executed_tools = []
    structured_risk_data = {}

    if response.tool_calls:
        for tc in response.tool_calls:
            logger.info(f"[Node] Executing tool: {tc['name']}({tc['args']})")
            tool_fn = tool_map[tc["name"]]
            result_str = tool_fn.invoke(tc["args"])

            executed_tools.append(tc["name"])
            tool_results.append(result_str)

            messages.append(
                ToolMessage(content=result_str, tool_call_id=tc["id"])
            )

            # Accumulate structured data
            try:
                parsed = json.loads(result_str)
                if isinstance(parsed, list):
                    for item in parsed:
                        structured_risk_data[item.get("supplier_name", "Unknown")] = item
            except json.JSONDecodeError:
                pass

        # Second LLM call - synthesize tool results
        response = llm_with_tools.invoke(messages)

    synthesis = response.content
    if isinstance(synthesis, list):
        synthesis = "".join([b.get("text", "") for b in synthesis if isinstance(b, dict)])
    logger.info(f"[Node] risk_agent - Completed. Tools called: {executed_tools}")

    # Merge new structured data with existing state data
    current_risk_data = state.get("risk_data", {})
    current_risk_data.update(structured_risk_data)

    return {
        "risk_data": current_risk_data,
        "gathered_data": [f"[Supplier Risk]\n{synthesis}"],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }
