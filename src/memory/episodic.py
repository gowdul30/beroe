"""
Episodic Memory Module
========================
Long-term memory system that stores and recalls past sourcing decisions.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import chromadb
from chromadb.config import Settings

from src.state import ProcurementState

logger = logging.getLogger(__name__)


# ── ChromaDB Singleton for Episodic Memory ────────────────────────────────────

_memory_client: chromadb.ClientAPI | None = None
_memory_collection: chromadb.Collection | None = None


def get_memory_collection() -> chromadb.Collection:
    global _memory_client, _memory_collection

    if _memory_collection is not None:
        return _memory_collection

    from pathlib import Path

    persist_dir = Path(__file__).resolve().parent.parent.parent / "data" / "episodic_memory"
    persist_dir.mkdir(parents=True, exist_ok=True)

    _memory_client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )

    _memory_collection = _memory_client.get_or_create_collection(
        name="episodic_memory",
        metadata={"description": "Long-term sourcing decision memory"},
    )

    logger.info(
        f"[Memory] Episodic memory initialized. "
        f"Contains {_memory_collection.count()} stored episodes."
    )
    return _memory_collection


# ── Store Episode ─────────────────────────────────────────────────────────────

def store_episode(
    sourcing_request: str,
    sourcing_report: str,
    gathered_data: list[str] | None = None,
) -> str:
    collection = get_memory_collection()

    timestamp = datetime.now(timezone.utc).isoformat()
    episode_id = f"ep-{timestamp.replace(':', '-').replace('.', '-')}"

    episode_text = (
        f"Sourcing Decision Record ({timestamp})\n"
        f"Request: {sourcing_request}\n"
        f"Decision Summary: {sourcing_report[:1500]}"
    )

    key_suppliers = set()
    if gathered_data:
        for entry in gathered_data:
            for supplier in ["LithiumCorp", "Cobalt Dynamics", "NeoMinerals", "Global Packaging", "ChemSafe"]:
                if supplier.lower() in entry.lower():
                    key_suppliers.add(supplier)

    collection.add(
        ids=[episode_id],
        documents=[episode_text],
        metadatas=[{
            "timestamp": timestamp,
            "request_summary": sourcing_request[:200],
            "suppliers_involved": ", ".join(key_suppliers) if key_suppliers else "none",
        }],
    )

    logger.info(
        f"[Memory] Stored episode {episode_id} "
        f"(suppliers: {key_suppliers or 'none'})"
    )
    return episode_id


def recall_episodes(query: str, top_k: int = 3) -> list[str]:
    collection = get_memory_collection()

    if collection.count() == 0:
        logger.info("[Memory] No episodic memories stored yet.")
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    episodes = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        episodes.append(
            f"[Past Decision - {meta.get('timestamp', 'unknown date')}] "
            f"(relevance distance: {dist:.3f})\n{doc}"
        )

    logger.info(f"[Memory] Recalled {len(episodes)} past episodes for query.")
    return episodes


# ── Graph Node: Inject Episodic Context ───────────────────────────────────────

def inject_episodic_context(state: ProcurementState) -> dict:
    logger.info("[Node] inject_episodic_context - Querying long-term memory")

    request = state["sourcing_request"]
    episodes = recall_episodes(request, top_k=3)

    if episodes:
        context = (
            "=== EPISODIC MEMORY: PAST SOURCING DECISIONS ===\n\n"
            + "\n\n---\n\n".join(episodes)
            + "\n\n=== END EPISODIC MEMORY ==="
        )
        logger.info(f"[Node] Injected {len(episodes)} past episodes into context.")
    else:
        context = ""
        logger.info("[Node] No relevant past episodes found.")

    return {
        "episodic_context": context,
        "iteration_count": 0,
    }


# ── Graph Node: Store Decision as Episode ─────────────────────────────────────

def store_episodic_memory(state: ProcurementState) -> dict:
    logger.info("[Node] store_episodic_memory - Persisting decision to long-term memory")

    episode_id = store_episode(
        sourcing_request=state["sourcing_request"],
        sourcing_report=state.get("sourcing_report", "No report generated."),
        gathered_data=state.get("gathered_data"),
    )

    logger.info(f"[Node] Decision stored as episode: {episode_id}")
    return {}
