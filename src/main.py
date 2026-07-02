"""
Beroe Sourcing Orchestrator - CLI Entry Point
====================================================
Initializes all subsystems (SQLite, ChromaDB, LangGraph) and runs the
sourcing orchestrator end-to-end.

Usage:
    python -m src.main
    python -m src.main "Your custom sourcing request here"
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv


# ── Logging Configuration ─────────────────────────────────────────────────────

def setup_logging() -> None:
    """Configures structured logging for all orchestrator modules."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    # Suppress noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


# ── Default Sourcing Request ───────────────────────────────────────────────

DEFAULT_REQUEST = (
    "What is the forecasted price of lithium? Also, check if our suppliers "
    "LithiumCorp and Cobalt Dynamics are financially stable and ESG compliant."
)


# ── Main Execution ────────────────────────────────────────────────────────────

def main(sourcing_request: str | None = None) -> dict:
    """
    Runs the sourcing orchestrator end-to-end.
    """
    setup_logging()
    logger = logging.getLogger(__name__)

    # Load environment variables
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(env_path)
    logger.info("=" * 70)
    logger.info("BEROE SOURCING ORCHESTRATOR")
    logger.info("=" * 70)

    # ── Step 1: Seed the SQLite database ──────────────────────────────────
    logger.info("\n[Init] Phase 1 - Seeding Supplier Risk database...")
    from src.db.seed_database import seed_database
    seed_database(force=False)

    # ── Step 2: Pre-warm the market intelligence vector store ─────────────
    logger.info("\n[Init] Phase 2 - Initializing Market Intelligence store...")
    from src.rag.market_data import get_market_collection
    market_col = get_market_collection()
    logger.info(f"[Init] Market store ready: {market_col.count()} reports loaded.")

    # ── Step 3: Initialize episodic memory ────────────────────────────────
    logger.info("\n[Init] Phase 3 - Initializing episodic memory...")
    from src.memory.episodic import get_memory_collection
    memory_col = get_memory_collection()
    logger.info(f"[Init] Episodic memory ready: {memory_col.count()} past episodes.")

    # ── Step 4: Build and run the graph ───────────────────────────────────
    logger.info("\n[Init] Phase 4 - Building orchestrator graph...")
    from src.graph.workflow import build_procurement_graph
    graph = build_procurement_graph()

    request = sourcing_request or DEFAULT_REQUEST
    logger.info(f"\n{'=' * 70}")
    logger.info(f"SOURCING REQUEST:")
    logger.info(f"  {request}")
    logger.info(f"{'=' * 70}\n")

    # Execute the graph
    initial_state = {
        "sourcing_request": request,
        "gathered_data": [],
        "risk_data": {},
        "episodic_context": "",
        "iteration_count": 0,
        "sourcing_report": "",
    }

    logger.info("[Run] Executing orchestrator graph...\n")
    final_state = graph.invoke(initial_state)

    # ── Output Results ────────────────────────────────────────────────────
    logger.info(f"\n{'=' * 70}")
    logger.info("EXECUTION COMPLETE")
    logger.info(f"{'=' * 70}")
    logger.info(f"Iterations used: {final_state.get('iteration_count', '?')}")
    logger.info(f"Data sources gathered: {len(final_state.get('gathered_data', []))}")

    print("\n")
    print("=" * 70)
    print("  FINAL SOURCING REPORT")
    print("=" * 70)
    print()
    print(final_state.get("sourcing_report", "No report was generated."))
    print()
    print("=" * 70)

    return final_state


if __name__ == "__main__":
    # Accept optional CLI argument for custom request
    custom_request = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
    main(custom_request)
