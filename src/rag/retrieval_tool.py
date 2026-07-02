"""
Advanced RAG Retrieval Tool with HyDE & CrossEncoder Re-ranking
=========================================================
Two-stage retrieval pipeline:
  Stage 0 - HyDE (Hypothetical Document Embeddings) generation
  Stage 1 - ChromaDB bi-encoder retrieval (high recall, over-fetches 3×)
  Stage 2 - CrossEncoder re-ranking (high precision, selects top-k)

Exposed as a LangChain @tool with strict Pydantic input schema.
"""

from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from sentence_transformers import CrossEncoder

from src.rag.market_data import get_market_collection
from src.utils.rate_limit import with_rate_limit_retry

logger = logging.getLogger(__name__)


# ── Pydantic Input Schema ────────────────────────────────────────────────────

class MarketIntelligenceInput(BaseModel):
    """Input schema for the market intelligence search tool."""

    query: str = Field(
        description=(
            "Natural-language search query describing the market intelligence needed. "
            "Example: 'What is the forecasted price of lithium?'"
        )
    )
    top_k: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Number of most-relevant market report snippets to return.",
    )


# ── CrossEncoder Singleton ───────────────────────────────────────────────────

_reranker: CrossEncoder | None = None

def _get_reranker() -> CrossEncoder:
    """Lazily loads the CrossEncoder model for re-ranking."""
    global _reranker
    if _reranker is None:
        logger.info("[RAG] Loading CrossEncoder model: cross-encoder/ms-marco-MiniLM-L-6-v2")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info("[RAG] CrossEncoder loaded successfully.")
    return _reranker


# ── HyDE Generation ─────────────────────────────────────────────────────────

@with_rate_limit_retry(max_retries=2, wait_seconds=60)
def generate_hyde_document(query: str) -> str:
    """Generates a hypothetical document to improve dense retrieval recall."""
    try:
        logger.info(f"[RAG] Generating HyDE document for query: '{query}'")
        llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.7)
        sys_msg = SystemMessage(
            content="You are an expert market intelligence analyst. Write a hypothetical, "
            "realistic paragraph from a Q3 market report that directly answers the user's query. "
            "Do not include introductory text, just the raw report snippet."
        )
        response = llm.invoke([sys_msg, HumanMessage(content=query)])
        synthesis = response.content
        if isinstance(synthesis, list):
            synthesis = "".join([b.get("text", "") for b in synthesis if isinstance(b, dict)])
        hyde_doc = str(synthesis)
        logger.info(f"[RAG] HyDE Document generated ({len(hyde_doc)} chars).")
        return hyde_doc
    except Exception as e:
        logger.warning(f"[RAG] HyDE generation failed, falling back to raw query. Error: {e}")
        return query


# ── Core Retrieval Function ──────────────────────────────────────────────────

def retrieve_and_rerank(query: str, top_k: int = 2) -> list[dict]:
    """
    Two-stage retrieval with HyDE and re-ranking.

    Args:
        query: The search query.
        top_k: Number of final results to return.

    Returns:
        List of dicts with keys: 'document', 'category', 'relevance_score'.
    """
    collection = get_market_collection()

    # ── Stage 0: HyDE Generation
    search_query = generate_hyde_document(query)

    # ── Stage 1: Over-fetch from ChromaDB (3× top_k for re-ranking headroom)
    overfetch_k = min(top_k * 3, collection.count())
    if overfetch_k == 0:
        return []

    results = collection.query(
        query_texts=[search_query],
        n_results=overfetch_k,
        include=["documents", "metadatas", "distances"],
    )

    candidates = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not candidates:
        logger.warning("[RAG] No candidates retrieved from ChromaDB.")
        return []

    logger.info(
        f"[RAG] Stage 1 - Retrieved {len(candidates)} candidates "
        f"(distances: {[f'{d:.3f}' for d in distances]})"
    )

    # ── Stage 2: Re-rank with CrossEncoder
    reranker = _get_reranker()
    pairs = [(query, doc) for doc in candidates]
    scores = reranker.predict(pairs)

    # Combine and sort by cross-encoder score (descending)
    scored_results = sorted(
        zip(scores, candidates, metadatas),
        key=lambda x: x[0],
        reverse=True,
    )

    # Take top_k after re-ranking
    final_results = []
    for score, doc, meta in scored_results[:top_k]:
        final_results.append({
            "document": doc,
            "category": meta.get("category", "Unknown"),
            "relevance_score": float(score),
        })
        logger.info(
            f"[RAG] Stage 2 - Selected (score={score:.4f}): "
            f"{doc[:80]}..."
        )

    return final_results


# ── LangChain Tool ────────────────────────────────────────────────────────────

@tool(args_schema=MarketIntelligenceInput)
def search_market_intelligence(query: str, top_k: int = 2) -> str:
    """
    Search the Beroe Market Intelligence database for relevant reports and trends.

    Use this tool to find information about commodity pricing forecasts, market trends,
    and macroeconomic factors. Uses HyDE and cross-encoder re-ranking for accuracy.
    """
    results = retrieve_and_rerank(query, top_k)

    if not results:
        return "No relevant market intelligence information found for this query."

    # Format results for LLM consumption
    formatted_parts = []
    for i, r in enumerate(results, 1):
        formatted_parts.append(
            f"[Report {i}] (Category: {r['category']}, Relevance: {r['relevance_score']:.3f})\n"
            f"{r['document']}"
        )

    return "\n\n---\n\n".join(formatted_parts)
