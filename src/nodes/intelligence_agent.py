"""
Intelligence Agent Node
=====================
LangGraph node that uses an LLM with the RAG market search tool
to gather commodity pricing, market trends, and intelligence.
"""

from __future__ import annotations

import logging
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.state import ProcurementState
from src.rag.retrieval_tool import search_market_intelligence
from src.utils.rate_limit import with_rate_limit_retry

logger = logging.getLogger(__name__)

# ── System Prompt ─────────────────────────────────────────────────────────────

INTELLIGENCE_AGENT_SYSTEM_PROMPT = """\
You are an elite Beroe Market Intelligence Analyst. Your job is to search market reports
and gather highly relevant information to support a strategic sourcing decision.

You have access to a market intelligence search tool. Use it to find:
- Forecasted commodity prices and trends (e.g. Lithium, Cobalt)
- Supply chain bottlenecks or macroeconomic factors
- Logistics and freight trends

Based on the sourcing request, formulate targeted search queries to retrieve
the most relevant market report snippets. Synthesize your findings into a clear,
structured summary.

CRITICAL INSTRUCTION: Do NOT include, mention, or summarize the historical context in your final output. The history is ONLY for guiding your search strategy. Your final output must strictly contain the newly retrieved market intelligence.

{episodic_context}
"""


# ── Node Function ─────────────────────────────────────────────────────────────

@with_rate_limit_retry(max_retries=2, wait_seconds=60)
def intelligence_agent_node(state: ProcurementState) -> dict:
    """
    Searches market intelligence using RAG and synthesizes findings.

    This node:
    1. Constructs a context-aware prompt from the sourcing request.
    2. Binds the search_market_intelligence tool to the LLM.
    3. Executes the tool call(s) and processes results.
    4. Appends synthesized findings to gathered_data.
    """
    logger.info("[Node] intelligence_agent - Starting market research")

    request = state["sourcing_request"]
    episodic = state.get("episodic_context", "")

    # Build episodic context block
    episodic_block = ""
    if episodic:
        episodic_block = (
            f"\n\nIMPORTANT - Historical context from past sourcing decisions:\n"
            f"{episodic}\n"
            f"Factor this history into your research priorities."
        )

    # Initialize LLM with tool binding
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.1)
    llm_with_tools = llm.bind_tools([search_market_intelligence])

    messages = [
        SystemMessage(content=INTELLIGENCE_AGENT_SYSTEM_PROMPT.format(
            episodic_context=episodic_block
        )),
        HumanMessage(content=(
            f"Sourcing Request: {request}\n\n"
            f"Search the market intelligence database for all relevant information. "
            f"Make multiple targeted searches if needed to cover pricing forecasts and trends."
        )),
    ]

    # First LLM call - may produce tool calls
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    # Execute tool calls if any
    from langchain_core.messages import ToolMessage

    tool_results = []
    if response.tool_calls:
        for tc in response.tool_calls:
            logger.info(f"[Node] Executing tool: {tc['name']}({tc['args']})")
            result = search_market_intelligence.invoke(tc["args"])
            tool_results.append(result)
            messages.append(
                ToolMessage(content=result, tool_call_id=tc["id"])
            )

        # Second LLM call - synthesize tool results
        response = llm_with_tools.invoke(messages)

    # Extract the synthesis
    synthesis = response.content
    if isinstance(synthesis, list):
        synthesis = "".join([b.get("text", "") for b in synthesis if isinstance(b, dict)])
    logger.info(f"[Node] intelligence_agent - Completed. Synthesis length: {len(synthesis)}")

    return {
        "gathered_data": [f"[Market Intelligence]\n{synthesis}"],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }
