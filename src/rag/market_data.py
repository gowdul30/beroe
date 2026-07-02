"""
Market Intelligence Vector Store
==============================
Initializes an in-memory ChromaDB collection populated with realistic
Q3 Market Reports and Commodity Intelligence snippets for the RAG pipeline.
"""

import chromadb
from chromadb.config import Settings


# ── Market Intelligence Snippets ──────────────────────────────────────────────

MARKET_REPORTS: list[dict[str, str]] = [
    {
        "id": "mi-001",
        "category": "Lithium",
        "text": (
            "Q3 Global Battery Metals Report: Lithium Carbonate Index. "
            "Forecasted price for battery-grade lithium carbonate is expected to "
            "stabilize at $14,500/MT by Q4 2026. Supply gluts from South American "
            "brine projects are offset by surging EV demand in the EU."
        ),
    },
    {
        "id": "mi-002",
        "category": "Lithium",
        "text": (
            "Beroe Intelligence Flash: Lithium Hydroxide Short-Term Outlook. "
            "Spot prices for lithium hydroxide have dipped to $13,200/MT in APAC. "
            "Buyers are advised to lock in long-term contracts now, as pricing is "
            "projected to spike by 15% in early 2027 due to new processing bottlenecks."
        ),
    },
    {
        "id": "mi-003",
        "category": "Cobalt",
        "text": (
            "Cobalt Market Analysis 2026. "
            "Cobalt sulfate prices remain volatile, currently hovering around "
            "$28,000/MT. Geopolitical instability in the DRC continues to threaten "
            "supply chains. We recommend diversifying sourcing to Australian and "
            "Canadian mines despite the 10% premium on spot prices."
        ),
    },
    {
        "id": "mi-004",
        "category": "Packaging",
        "text": (
            "Q3 Packaging Materials Index. "
            "Corrugated cardboard prices have increased by 4% quarter-over-quarter "
            "due to rising energy costs in European mills. Expected price for standard "
            "Kraft paper rolls (200gsm) is $3.80/roll. Negotiation leverage is low."
        ),
    },
    {
        "id": "mi-005",
        "category": "Logistics",
        "text": (
            "Global Freight Forwarding Update Q3. "
            "Ocean freight rates from APAC to North America have dropped 12% since "
            "January. Average transit time is 35 days. Air freight remains elevated at "
            "$4.50/kg. Sourcing managers should prioritize ocean freight for non-urgent "
            "commodities to optimize spend."
        ),
    },
]


# ── ChromaDB Initialization ──────────────────────────────────────────────────

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None


def get_market_collection() -> chromadb.Collection:
    """
    Returns the in-memory ChromaDB collection for market intelligence.
    Lazily initializes on first call.
    """
    global _client, _collection

    if _collection is not None:
        return _collection

    _client = chromadb.Client(Settings(anonymized_telemetry=False))

    _collection = _client.get_or_create_collection(
        name="market_intelligence",
        metadata={"description": "Beroe Market Intelligence Reports and Forecasts"},
    )

    if _collection.count() == 0:
        _collection.add(
            ids=[c["id"] for c in MARKET_REPORTS],
            documents=[c["text"] for c in MARKET_REPORTS],
            metadatas=[{"category": c["category"]} for c in MARKET_REPORTS],
        )
        print(f"[RAG] Loaded {len(MARKET_REPORTS)} market intelligence snippets into ChromaDB.")

    return _collection
