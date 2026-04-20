from __future__ import annotations

import json
from typing import Any


def _record(item: Any) -> dict:
    return item.as_dict if hasattr(item, "as_dict") else item


def render_markdown(results) -> str:
    lines = []
    lines.append("# Autonomous Customer Support Triage Agent")
    lines.append("")
    lines.append(
        "This run processes a local set of mock tickets through a four-step multi-agent pipeline: classifier, resolver, drafter, and escalation decider."
    )
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Ticket | Intent | Decision | Priority | Confidence | Context |")
    lines.append("|---|---|---:|---:|---:|---|")
    for r in results:
        d = _record(r)
        lines.append(
            f"| {d['ticket_id']} | {d['classification']['intent']} | {d['decision']['decision']} | {d['decision']['priority']} | {d['classification']['confidence']:.2f} | {'No' if not d['resolution']['no_relevant_context'] else 'Yes'} |"
        )
    lines.append("")
    for r in results:
        d = _record(r)
        lines.append(f"## {d['ticket_id']} — {d['customer']}")
        lines.append("")
        lines.append(f"**Intent:** {d['classification']['intent']}  ")
        lines.append(f"**Sub-intent:** {d['classification']['sub_intent']}  ")
        lines.append(f"**Decision:** {d['decision']['decision']} ({d['decision']['priority']})  ")
        lines.append(f"**Reason:** {d['decision']['reason']}  ")
        lines.append(f"**Confidence:** {d['classification']['confidence']:.2f}  ")
        lines.append("")
        lines.append("**Resolved context**")
        lines.append("")
        lines.append(f"- {d['resolution']['notes']}")
        if d['resolution']['faq_hits']:
            lines.append(f"- FAQ hit: {d['resolution']['faq_hits'][0]['id']} — {d['resolution']['faq_hits'][0]['question']}")
        if d['resolution']['account'].get('found'):
            account = d['resolution']['account']['record']
            lines.append(f"- Account: {account['account_id']} / {account['name']} / {account['plan']} / {account['status']}")
        if d['resolution']['order'].get('found'):
            order = d['resolution']['order']['record']
            lines.append(f"- Order: {order['order_id']} / {order['product']} / ${order['amount_usd']} / {order['status']}")
        lines.append("")
        lines.append("**Draft reply**")
        lines.append("")
        lines.append(d['draft']['message'])
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def results_to_json(results) -> str:
    records = [_record(r) for r in results]
    return json.dumps({"results": records}, indent=2)
