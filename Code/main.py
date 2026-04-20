from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agents.triage import SupportTriagePipeline
from framework_story import run_architecture_mode
from reporting import render_markdown, results_to_json
from tools.llm_client import OllamaClient
from tools.mock_tools import MockKnowledgeBase


def load_json(path: Path):
    return json.loads(path.read_text())


def build_llm_from_env() -> OllamaClient | None:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider in {"", "mock", "none", "off"}:
        return None
    if provider != "ollama":
        return None
    return OllamaClient(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        model=os.getenv("OLLAMA_MODEL", "phi3:mini"),
        temperature=float(os.getenv("TEMPERATURE", "0.2")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the autonomous customer support triage demo.")
    parser.add_argument("--data-dir", default="data", help="Path to the mock data directory")
    parser.add_argument("--tickets", default="data/tickets.json", help="Path to the mock tickets file")
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated outputs")
    parser.add_argument(
        "--mode",
        default="pipeline",
        choices=["pipeline", "architecture"],
        help="Execution mode: deterministic pipeline or architecture story mode",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    data_dir = (base_dir / args.data_dir).resolve()
    tickets_path = (base_dir / args.tickets).resolve()
    output_dir = (base_dir / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    kb = MockKnowledgeBase.load(data_dir)
    tickets = load_json(tickets_path)
    llm = build_llm_from_env()

    if args.mode == "architecture":
        payload = run_architecture_mode(tickets, kb, llm=llm)
        structured = payload["results"]
        json_path = output_dir / "sample_run.json"
        md_path = output_dir / "sample_report.md"
        json_path.write_text(json.dumps({"results": structured, "framework": payload["framework"]}, indent=2))
        md_path.write_text(render_markdown(structured))
        print(f"Wrote {json_path}")
        print(f"Wrote {md_path}")
        send_count = sum(1 for r in structured if r["decision"]["decision"] == "SEND")
        esc_count = sum(1 for r in structured if r["decision"]["decision"] == "ESCALATE")
        print(f"Processed {len(structured)} tickets: SEND={send_count}, ESCALATE={esc_count}")
        print(f"Mode: {payload['framework']}")
        return

    pipeline = SupportTriagePipeline(kb, llm=llm)
    results = pipeline.process_all(tickets)

    json_path = output_dir / "sample_run.json"
    md_path = output_dir / "sample_report.md"
    json_path.write_text(results_to_json(results))
    md_path.write_text(render_markdown(results))

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    send_count = sum(1 for r in results if r.decision.decision == 'SEND')
    esc_count = sum(1 for r in results if r.decision.decision == 'ESCALATE')
    print(f"Processed {len(results)} tickets: SEND={send_count}, ESCALATE={esc_count}")
    print(f"LLM provider: {os.getenv('LLM_PROVIDER', 'ollama') if llm else 'mock'}")


if __name__ == "__main__":
    main()
