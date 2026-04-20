from __future__ import annotations

"""Optional architecture/story helper for the multi-agent demo.

This module keeps the repo dependency-light and Python-3.14 friendly while
still giving the reviewer a clear description of the orchestration shape.
"""

from typing import Any, Dict, List, Optional

from agents.triage import SupportTriagePipeline
from tools.llm_client import OllamaClient
from tools.mock_tools import MockKnowledgeBase


def build_architecture_story(kb: MockKnowledgeBase, llm: Optional[OllamaClient] = None) -> Dict[str, Any]:
    """Return a concise explanation of the agent architecture."""

    return {
        "framework": "Framework-free / Python standard library orchestration",
        "flow": ["classifier", "resolver", "drafter", "escalation_decider"],
        "tools": ["account_lookup", "order_lookup", "faq_search"],
        "llm": getattr(llm, "model", None) if llm else None,
        "knowledge_base_counts": {
            "accounts": len(kb.accounts),
            "orders": len(kb.orders),
            "faq": len(kb.faq),
        },
        "notes": [
            "Each agent has a single responsibility.",
            "All outputs are structured JSON before report rendering.",
            "The deterministic path works without any third-party orchestration package.",
        ],
    }


def run_architecture_mode(tickets: List[Dict[str, Any]], kb: MockKnowledgeBase, llm: Optional[OllamaClient] = None):
    """Run the same assessment scenario and return a framework story bundle."""

    pipeline = SupportTriagePipeline(kb, llm=llm)
    results = pipeline.process_all(tickets)

    return {
        "framework": "Framework-free orchestrator",
        "results": [r.as_dict for r in results],
        "story": build_architecture_story(kb, llm=llm),
    }
