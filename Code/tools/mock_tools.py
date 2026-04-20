from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class MockKnowledgeBase:
    accounts: List[Dict[str, Any]]
    orders: List[Dict[str, Any]]
    faq: List[Dict[str, Any]]

    @classmethod
    def load(cls, data_dir: Path) -> "MockKnowledgeBase":
        return cls(
            accounts=json.loads((data_dir / "accounts.json").read_text()),
            orders=json.loads((data_dir / "orders.json").read_text()),
            faq=json.loads((data_dir / "faq.json").read_text()),
        )

    def lookup_account(self, account_id: Optional[str] = None, customer: Optional[str] = None) -> Dict[str, Any]:
        for account in self.accounts:
            if account_id and account["account_id"].lower() == account_id.lower():
                return {"found": True, "record": account}
            if customer and account["name"].lower() == customer.lower():
                return {"found": True, "record": account}
        return {"found": False, "record": None}

    def lookup_order(self, order_id: Optional[str] = None, account_id: Optional[str] = None) -> Dict[str, Any]:
        for order in self.orders:
            if order_id and order["order_id"].lower() == order_id.lower():
                return {"found": True, "record": order}
            if account_id and order["account_id"].lower() == account_id.lower():
                return {"found": True, "record": order}
        return {"found": False, "record": None}

    def search_faq(self, query: str) -> Dict[str, Any]:
        stopwords = {
            "the", "and", "for", "our", "with", "from", "that", "this", "will", "need", "please",
            "can", "you", "how", "what", "when", "where", "there", "been", "were", "was", "your",
            "are", "not", "about", "into", "does", "do", "i", "we", "us", "a", "an", "of",
            "to", "in", "on", "it", "is", "as", "by", "be", "or", "at", "if", "last", "month",
        }
        query_l = query.lower().strip()
        tokens = [t.strip("?.,:;()[]{}!\"'\n\r\t") for t in query_l.split()]
        keywords = {t for t in tokens if len(t) > 2 and t not in stopwords and not t.startswith("a-") and not t.startswith("o-")}
        matches = []
        for item in self.faq:
            score = 0
            tags = set(t.lower() for t in item["tags"])
            question_tokens = set(item["question"].lower().replace("?", " ").replace(".", " ").split())
            answer_tokens = set(item["answer"].lower().replace("?", " ").replace(".", " ").split())
            for kw in keywords:
                if kw in tags:
                    score += 3
                if kw in question_tokens:
                    score += 2
                if kw in answer_tokens:
                    score += 1
            if score >= 3:
                matches.append({"score": score, **item})
        matches.sort(key=lambda x: x["score"], reverse=True)
        return {"found": bool(matches), "matches": matches[:3]}


def extract_ids(text: str) -> Dict[str, Optional[str]]:
    import re

    account_match = re.search(r"\bA-\d{4}\b", text, flags=re.IGNORECASE)
    order_match = re.search(r"\bO-\d{4}\b", text, flags=re.IGNORECASE)
    return {
        "account_id": account_match.group(0).upper() if account_match else None,
        "order_id": order_match.group(0).upper() if order_match else None,
    }


@dataclass
class ToolResult:
    tool_name: str
    input: Dict[str, Any]
    output: Dict[str, Any]
