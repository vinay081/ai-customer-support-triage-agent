from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import streamlit as st

from agents.triage import SupportTriagePipeline
from reporting import render_markdown, results_to_json
from tools.llm_client import OllamaClient
from tools.mock_tools import MockKnowledgeBase


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TICKETS_PATH = DATA_DIR / "tickets.json"
OUTPUT_DIR = BASE_DIR / "outputs"


@st.cache_data
def load_tickets() -> list[dict]:
    return json.loads(TICKETS_PATH.read_text())


@st.cache_resource
def load_kb() -> MockKnowledgeBase:
    return MockKnowledgeBase.load(DATA_DIR)


def build_llm() -> OllamaClient | None:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider in {"", "mock", "none", "off"}:
        return None
    if provider != "ollama":
        return None
    return OllamaClient(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct"),
        temperature=float(os.getenv("TEMPERATURE", "0.2")),
    )


def _record(item):
    return item.as_dict if hasattr(item, "as_dict") else item


def _decision_counts(results: Iterable[dict]) -> tuple[int, int]:
    send_count = 0
    esc_count = 0
    for item in results:
        decision = item["decision"]["decision"] if isinstance(item, dict) else item.decision.decision
        if decision == "SEND":
            send_count += 1
        else:
            esc_count += 1
    return send_count, esc_count


def _intent_counts(results: Iterable[dict]) -> Counter:
    counts: Counter = Counter()
    for item in results:
        record = _record(item)
        counts[record["classification"]["intent"]] += 1
    return counts


def _confidence_avg(results: Iterable[dict]) -> float:
    scores: List[float] = []
    for item in results:
        record = _record(item)
        scores.append(float(record["classification"]["confidence"]))
    return round(sum(scores) / len(scores), 2) if scores else 0.0


def _make_donut_chart(send_count: int, esc_count: int):
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    sizes = [send_count, esc_count]
    labels = ["SEND", "ESCALATE"]

    if sum(sizes) == 0:
        ax.text(0.5, 0.5, "No runs yet", ha="center", va="center", fontsize=9)
        ax.axis("off")
        fig.tight_layout()
        return fig

    wedges, texts, autotexts = ax.pie( # type: ignore
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"width": 0.28, "edgecolor": "white"},
        textprops={"fontsize": 7},
        labeldistance=1.05,
        pctdistance=0.72,
    )

    for t in texts:
        t.set_fontsize(7)
    for at in autotexts:
        at.set_fontsize(6)

    ax.set_title("Decision Split", fontsize=8, pad=4)
    ax.axis("equal")
    fig.tight_layout(pad=0.4)
    return fig


def _make_intent_chart(intent_counts: Counter):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    if not intent_counts:
        ax.text(0.5, 0.5, "No runs yet", ha="center", va="center", fontsize=9)
        ax.axis("off")
        fig.tight_layout()
        return fig

    labels = list(intent_counts.keys())
    values = list(intent_counts.values())
    ax.bar(labels, values)
    ax.set_title("Intent Distribution", fontsize=8, pad=4)
    ax.set_xlabel("Intent", fontsize=7)
    ax.set_ylabel("Count", fontsize=7)
    ax.tick_params(axis="x", rotation=25, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(pad=0.5)
    return fig


def _save_outputs(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "streamlit_run.json").write_text(results_to_json(results))
    (OUTPUT_DIR / "streamlit_report.md").write_text(render_markdown(results))


def _result_rows(results):
    rows = []
    for r in results:
        record = _record(r)
        rows.append(
            {
                "ticket_id": record["ticket_id"],
                "customer": record["customer"],
                "intent": record["classification"]["intent"],
                "decision": record["decision"]["decision"],
                "priority": record["decision"]["priority"],
                "confidence": round(float(record["classification"]["confidence"]), 2),
                "ambiguous": record["classification"]["ambiguous"],
                "abusive": record["classification"]["abusive"],
                "no_context": record["resolution"]["no_relevant_context"],
                "reason": record["decision"]["reason"],
            }
        )
    return rows


def main():
    st.set_page_config(page_title="Support Triage Demo", layout="wide")
    st.title("Autonomous Customer Support Triage")
    st.caption("Open-source multi-agent demo with Python-only orchestration and a compact dashboard")

    kb = load_kb()
    tickets = load_tickets()
    llm = build_llm()
    pipeline = SupportTriagePipeline(kb, llm=llm)

    if "latest_results" not in st.session_state:
        st.session_state.latest_results = []
    if "last_single_result" not in st.session_state:
        st.session_state.last_single_result = None

    with st.sidebar:
        st.header("Run settings")
        selected_ticket = st.selectbox(
            "Preview one ticket",
            [f"{t['ticket_id']} — {t['subject']}" for t in tickets],
            index=0,
        )
        run_selected = st.button("Run selected ticket")
        run_all = st.button("Run all tickets")
        st.divider()
        st.metric("Tickets", len(tickets))
        st.metric("Accounts", len(kb.accounts))
        st.metric("Orders", len(kb.orders))
        st.metric("FAQ docs", len(kb.faq))

    ticket = next(t for t in tickets if f"{t['ticket_id']} — {t['subject']}" == selected_ticket)

    if run_selected:
        st.session_state.last_single_result = pipeline.process_ticket(ticket)

    if run_all:
        with st.spinner("Processing tickets..."):
            results = pipeline.process_all(tickets)
        st.session_state.latest_results = results
        _save_outputs(results)
        send_count, esc_count = _decision_counts(results) # type: ignore
        st.success(f"Done. SEND={send_count}, ESCALATE={esc_count}")
        st.download_button(
            "Download JSON",
            data=results_to_json(results),
            file_name="triage_run.json",
            mime="application/json",
        )
        st.download_button(
            "Download Markdown report",
            data=render_markdown(results),
            file_name="triage_report.md",
            mime="text/markdown",
        )

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Jira Ticket details")
        st.dataframe(
            [
                {
                    "ticket_id": t["ticket_id"],
                    "customer": t["customer"],
                    "subject": t["subject"],
                    "channel": t["channel"],
                }
                for t in tickets
            ],
            use_container_width=True,
            hide_index=True,
        )

    with col2:
        st.subheader("Selected ticket")
        st.write(ticket)

    if st.session_state.last_single_result is not None:
        st.subheader("Single-ticket result")
        single = st.session_state.last_single_result
        st.json(single.as_dict if hasattr(single, "as_dict") else single)
        st.markdown(render_markdown([single]))

    results = st.session_state.latest_results
    if results:
        st.divider()
        st.header("Live dashboard")

        send_count, esc_count = _decision_counts(results) # type: ignore
        intent_counts = _intent_counts(results) # type: ignore
        avg_conf = _confidence_avg(results) # type: ignore
        escalation_rate = round((esc_count / len(results)) * 100, 1) if results else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sent", send_count)
        m2.metric("Escalated", esc_count)
        m3.metric("Escalation rate", f"{escalation_rate:.1f}%")
        m4.metric("Avg confidence", f"{avg_conf:.2f}")

        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(_make_donut_chart(send_count, esc_count), clear_figure=True, use_container_width=False)
        with c2:
            st.pyplot(_make_intent_chart(intent_counts), clear_figure=True, use_container_width=False)

        st.subheader("Filter results")
        all_intents = sorted({r.classification.intent if hasattr(r, "classification") else r["classification"]["intent"] for r in results}) # type: ignore
        all_decisions = sorted({r.decision.decision if hasattr(r, "decision") else r["decision"]["decision"] for r in results}) # type: ignore
        intent_filter = st.multiselect("Intent", all_intents, default=all_intents)
        decision_filter = st.multiselect("Decision", all_decisions, default=all_decisions)
        #only_escalated = st.checkbox("Show only escalated tickets", value=False)
        search_text = st.text_input("Search ticket/customer", value="")

        filtered = []
        for r in results:
            record = _record(r)
            if record["classification"]["intent"] not in intent_filter: # type: ignore
                continue
            if record["decision"]["decision"] not in decision_filter: # type: ignore
                continue
           # if only_escalated and record["decision"]["decision"] != "ESCALATE": # type: ignore
            #    continue
            haystack = f"{record['ticket_id']} {record['customer']} {record['classification']['intent']} {record['decision']['reason']}".lower() # type: ignore
            if search_text.strip() and search_text.lower() not in haystack:
                continue
            filtered.append(record)

        st.caption(f"Showing {len(filtered)} of {len(results)} processed tickets")
        st.dataframe(
            [
                {
                    "ticket_id": r["ticket_id"],
                    "customer": r["customer"],
                    "intent": r["classification"]["intent"],
                    "decision": r["decision"]["decision"],
                    "priority": r["decision"]["priority"],
                    "confidence": round(float(r["classification"]["confidence"]), 2),
                    "abusive": r["classification"]["abusive"],
                    "ambiguous": r["classification"]["ambiguous"],
                }
                for r in filtered
            ],
            use_container_width=True,
            hide_index=True,
        )

        escalated = [r for r in filtered if r["decision"]["decision"] == "ESCALATE"]
        
        st.subheader("Detailed ticket cards")
        for r in filtered:
            with st.expander(f"{r['ticket_id']} — {r['customer']} — {r['decision']['decision']}"):
                left, right = st.columns([1, 1])
                with left:
                    st.markdown(f"**Intent:** {r['classification']['intent']}")
                    st.markdown(f"**Sub-intent:** {r['classification']['sub_intent']}")
                    st.markdown(f"**Decision:** {r['decision']['decision']} ({r['decision']['priority']})")
                    st.markdown(f"**Reason:** {r['decision']['reason']}")
                    st.markdown(f"**Confidence:** {float(r['classification']['confidence']):.2f}")
                with right:
                    st.markdown("**Resolved context**")
                    st.write(r["resolution"]["notes"])
                    if r["resolution"]["faq_hits"]:
                        st.write(f"FAQ hit: {r['resolution']['faq_hits'][0]['id']} — {r['resolution']['faq_hits'][0]['question']}")
                    if r["resolution"]["account"].get("found"):
                        account = r["resolution"]["account"]["record"]
                        st.write(f"Account: {account['account_id']} / {account['name']} / {account['plan']} / {account['status']}")
                    if r["resolution"]["order"].get("found"):
                        order = r["resolution"]["order"]["record"]
                        st.write(f"Order: {order['order_id']} / {order['product']} / ${order['amount_usd']} / {order['status']}")
                st.markdown("**Draft reply**")
                st.write(r["draft"]["message"])

    else:
        st.info("Run all tickets to unlock the dashboard.")


if __name__ == "__main__":
    main()
