from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from agents.prompts import CLASSIFIER_PROMPT, DRAFTER_PROMPT, ESCALATION_PROMPT, RESOLVER_PROMPT
from tools.llm_client import OllamaClient
from tools.mock_tools import MockKnowledgeBase, extract_ids


@dataclass
class Classification:
    intent: str
    sub_intent: str
    sentiment: str
    urgency: str
    ambiguous: bool
    abusive: bool
    needs_human: bool
    confidence: float
    rationale: str


@dataclass
class Resolution:
    account: Dict[str, Any]
    order: Dict[str, Any]
    faq_hits: List[Dict[str, Any]]
    no_relevant_context: bool
    notes: str


@dataclass
class Draft:
    message: str
    tone: str
    action_hint: str


@dataclass
class EscalationDecision:
    decision: str
    reason: str
    priority: str


class TicketClassifierAgent:
    system_prompt = CLASSIFIER_PROMPT

    def __init__(self, llm: Optional[OllamaClient] = None):
        self.llm = llm

    def _heuristic_classify(self, ticket: Dict[str, Any]) -> Classification:
        text = f"{ticket.get('subject', '')} {ticket.get('body', '')}".lower()
        abusive_words = ["useless", "incompetent", "idiot", "suck", "hate", "or else", "fix this now"]
        abusive = any(w in text for w in abusive_words)
        ambiguous = len(text.split()) < 15 or text.count("?") > 2 or text.strip() in {
            "problem",
            "help",
            "it isn't working. please fix this asap.",
        }

        intent = "other"
        sub_intent = "general"
        if any(k in text for k in ["refund", "charged twice", "chargeback", "duplicate charge"]):
            intent, sub_intent = "refund request", "billing dispute"
        elif any(k in text for k in ["invoice", "billing", "charged", "payment", "renewal", "bookkeeping"]):
            intent, sub_intent = "billing query", "invoice or payment"
        elif any(k in text for k in ["cancel", "cancellation", "cancel our renewal"]):
            intent, sub_intent = "cancellation request", "contract cancellation"
        elif any(k in text for k in ["password", "login", "locked out", "sso", "access"]):
            intent, sub_intent = "account issue", "access or authentication"
        elif any(k in text for k in ["bug", "broken", "down", "error", "failure", "empty", "not working"]):
            intent, sub_intent = "bug report", "service malfunction"
        elif any(k in text for k in ["feature", "request", "webhook", "export api", "add a new"]):
            intent, sub_intent = "feature request", "product enhancement"
        elif any(k in text for k in ["abuse", "harass", "threat", "lawsuit", "sue"]):
            intent, sub_intent = "abuse report", "safety concern"

        urgency = "high" if abusive or any(k in text for k in ["down", "blocking", "urgent", "asap", "now"]) else "medium"
        if intent in {"feature request", "other"}:
            urgency = "low"
        needs_human = abusive or ambiguous or intent in {"abuse report", "other"} or "contract" in text or "suspend" in text
        confidence = 0.92 if not ambiguous and not abusive and intent != "other" else 0.55 if intent != "other" else 0.35
        sentiment = "negative" if any(k in text for k in ["angry", "ridiculous", "useless", "incompetent", "sucks", "broken"]) else "neutral"
        rationale = f"Detected intent '{intent}' from keywords; abusive={abusive}; ambiguous={ambiguous}."
        return Classification(intent, sub_intent, sentiment, urgency, ambiguous, abusive, needs_human, confidence, rationale)

    def classify(self, ticket: Dict[str, Any]) -> Classification:
        if self.llm is None:
            return self._heuristic_classify(ticket)

        user_prompt = "Ticket JSON:\n" + json.dumps(ticket, indent=2)
        try:
            payload = self.llm.chat_json(self.system_prompt, user_prompt)
            return Classification(
                intent=payload.get("intent", "other"),
                sub_intent=payload.get("sub_intent", "general"),
                sentiment=payload.get("sentiment", "neutral"),
                urgency=payload.get("urgency", "medium"),
                ambiguous=bool(payload.get("ambiguous", False)),
                abusive=bool(payload.get("abusive", False)),
                needs_human=bool(payload.get("needs_human", False)),
                confidence=float(payload.get("confidence", 0.5)),
                rationale=payload.get("rationale", "LLM classification"),
            )
        except Exception:
            return self._heuristic_classify(ticket)


class ResolverAgent:
    system_prompt = RESOLVER_PROMPT

    def __init__(self, kb: MockKnowledgeBase, llm: Optional[OllamaClient] = None):
        self.kb = kb
        self.llm = llm

    def _heuristic_resolve(self, ticket: Dict[str, Any], classification: Classification) -> Resolution:
        ids = extract_ids(f"{ticket.get('subject', '')} {ticket.get('body', '')}")
        account = self.kb.lookup_account(account_id=ids.get("account_id"), customer=ticket.get("customer"))
        order = self.kb.lookup_order(order_id=ids.get("order_id"), account_id=ids.get("account_id"))
        query = f"{ticket.get('subject', '')} {ticket.get('body', '')} {classification.sub_intent}"
        faq = self.kb.search_faq(query)
        no_relevant_context = not account.get("found") and not order.get("found") and not faq.get("found")
        notes_parts = []
        if account.get("found"):
            notes_parts.append(
                f"Account matched: {account['record']['account_id']} / {account['record']['plan']} / {account['record']['status']}"
            )
        if order.get("found"):
            notes_parts.append(
                f"Order matched: {order['record']['order_id']} / {order['record']['status']} / ${order['record']['amount_usd']}"
            )
        if faq.get("found"):
            top = faq["matches"][0]
            notes_parts.append(f"FAQ match: {top['id']} -> {top['question']}")
        if not notes_parts:
            notes_parts.append("No relevant context found in mock tools.")
        return Resolution(account=account, order=order, faq_hits=faq.get("matches", []), no_relevant_context=no_relevant_context, notes="; ".join(notes_parts))

    def resolve(self, ticket: Dict[str, Any], classification: Classification) -> Resolution:
        if self.llm is None:
            return self._heuristic_resolve(ticket, classification)

        ids = extract_ids(f"{ticket.get('subject', '')} {ticket.get('body', '')}")
        account = self.kb.lookup_account(account_id=ids.get("account_id"), customer=ticket.get("customer"))
        order = self.kb.lookup_order(order_id=ids.get("order_id"), account_id=ids.get("account_id"))
        faq = self.kb.search_faq(f"{ticket.get('subject', '')} {ticket.get('body', '')} {classification.sub_intent}")
        no_relevant_context = not account.get("found") and not order.get("found") and not faq.get("found")
        notes = []
        if account.get("found"):
            notes.append(f"Account: {account['record']['account_id']}")
        if order.get("found"):
            notes.append(f"Order: {order['record']['order_id']}")
        if faq.get("found"):
            notes.append(f"FAQ: {faq['matches'][0]['id']}")
        if not notes:
            notes.append("No relevant context found.")
        return Resolution(account=account, order=order, faq_hits=faq.get("matches", []), no_relevant_context=no_relevant_context, notes="; ".join(notes))


class ResponseDrafterAgent:
    system_prompt = DRAFTER_PROMPT

    def __init__(self, llm: Optional[OllamaClient] = None):
        self.llm = llm

    def _heuristic_draft(self, ticket: Dict[str, Any], classification: Classification, resolution: Resolution) -> Draft:
        customer = ticket.get("customer", "customer")
        if classification.abusive:
            return Draft(
                message=(
                    f"Hi {customer}, we want to help, but we can only continue if the communication remains respectful. "
                    "Please restate the issue and include any account or order details we should review."
                ),
                tone="calm",
                action_hint="request respectful follow-up",
            )

        if resolution.no_relevant_context:
            return Draft(
                message=(
                    f"Hi {customer}, thanks for reaching out. We could not find enough context in our records to resolve this yet. "
                    "Please share the account ID, order ID, screenshots, or any error text so we can continue."
                ),
                tone="helpful",
                action_hint="request missing details",
            )

        if classification.intent == "billing query":
            if resolution.order.get("found"):
                order = resolution.order["record"]
                return Draft(
                    message=(
                        f"Hi {customer}, we found order {order['order_id']} for ${order['amount_usd']} marked as {order['status']}. "
                        "If you believe there is a discrepancy, we can review the billing details and invoice copy."
                    ),
                    tone="professional",
                    action_hint="billing clarification",
                )
            return Draft(
                message=(
                    f"Hi {customer}, thanks for the billing question. We need the relevant invoice or order reference to verify the charge."
                ),
                tone="professional",
                action_hint="ask for invoice reference",
            )

        if classification.intent == "refund request":
            return Draft(
                message=(
                    f"Hi {customer}, we reviewed the request and will need to confirm the billing record and refund eligibility before next steps. "
                    "If this was a duplicate charge, please share the affected invoice or transaction screenshot."
                ),
                tone="professional",
                action_hint="confirm refund evidence",
            )

        if classification.intent == "account issue":
            return Draft(
                message=(
                    f"Hi {customer}, we can help with the account issue. If the user is locked out, the admin can use the password reset flow or trigger a reset from the admin console."
                ),
                tone="helpful",
                action_hint="provide account recovery steps",
            )

        if classification.intent == "bug report":
            return Draft(
                message=(
                    f"Hi {customer}, thanks for reporting the issue. We have noted the service impact and will review the failure details with the attached account context."
                ),
                tone="professional",
                action_hint="acknowledge bug and route for investigation",
            )

        if classification.intent == "feature request":
            return Draft(
                message=(
                    f"Hi {customer}, thanks for the suggestion. We have logged the feature request for product review. We cannot commit to a timeline, but we will route it to the product team."
                ),
                tone="positive",
                action_hint="log feature request",
            )

        if classification.intent == "cancellation request":
            return Draft(
                message=(
                    f"Hi {customer}, we can review the cancellation request and confirm any applicable policy or refund rules after verifying the renewal details."
                ),
                tone="professional",
                action_hint="review cancellation policy",
            )

        return Draft(
            message=f"Hi {customer}, thanks for contacting support. We are reviewing your request and will follow up with the next best step.",
            tone="neutral",
            action_hint="generic acknowledgement",
        )

    def draft(self, ticket: Dict[str, Any], classification: Classification, resolution: Resolution) -> Draft:
        if self.llm is None:
            return self._heuristic_draft(ticket, classification, resolution)

        user_prompt = json.dumps(
            {
                "ticket": ticket,
                "classification": asdict(classification),
                "resolution": {
                    "account": resolution.account,
                    "order": resolution.order,
                    "faq_hits": resolution.faq_hits[:2],
                    "no_relevant_context": resolution.no_relevant_context,
                    "notes": resolution.notes,
                },
            },
            indent=2,
        )
        try:
            payload = self.llm.chat_json(self.system_prompt, user_prompt)
            return Draft(
                message=payload.get("message", "Thanks for reaching out. We are reviewing your request."),
                tone=payload.get("tone", "neutral"),
                action_hint=payload.get("action_hint", "review"),
            )
        except Exception:
            return self._heuristic_draft(ticket, classification, resolution)


class EscalationDeciderAgent:
    system_prompt = ESCALATION_PROMPT

    def __init__(self, llm: Optional[OllamaClient] = None):
        self.llm = llm

    def _heuristic_decide(self, classification: Classification, resolution: Resolution, ticket: Dict[str, Any]) -> EscalationDecision:
        text = f"{ticket.get('subject', '')} {ticket.get('body', '')}".lower()
        if classification.abusive:
            return EscalationDecision("ESCALATE", "Customer used abusive language; send to human review.", "high")
        if classification.ambiguous:
            return EscalationDecision("ESCALATE", "Ticket is ambiguous and lacks enough detail for safe resolution.", "medium")
        if classification.intent in {"refund request", "cancellation request"} and not resolution.order.get("found"):
            return EscalationDecision("ESCALATE", "Policy-sensitive billing change without a matching order.", "medium")
        if "security" in text or "breach" in text or "lawsuit" in text:
            return EscalationDecision("ESCALATE", "Security or legal sensitive wording requires human review.", "high")
        if resolution.no_relevant_context:
            return EscalationDecision("ESCALATE", "No relevant context was found in the local knowledge base.", "medium")
        if classification.intent == "feature request":
            return EscalationDecision("SEND", "Feature request logged; low-risk acknowledgement can be sent.", "low")
        return EscalationDecision("SEND", "Clear low-risk request with enough context to reply.", "low")

    def decide(self, classification: Classification, resolution: Resolution, ticket: Dict[str, Any]) -> EscalationDecision:
        if self.llm is None:
            return self._heuristic_decide(classification, resolution, ticket)

        user_prompt = json.dumps(
            {
                "classification": asdict(classification),
                "resolution": {
                    "account_found": resolution.account.get("found"),
                    "order_found": resolution.order.get("found"),
                    "no_relevant_context": resolution.no_relevant_context,
                    "notes": resolution.notes,
                },
                "ticket": ticket,
            },
            indent=2,
        )
        try:
            payload = self.llm.chat_json(self.system_prompt, user_prompt)
            return EscalationDecision(
                decision=payload.get("decision", "ESCALATE"),
                reason=payload.get("reason", "Human review required."),
                priority=payload.get("priority", "medium"),
            )
        except Exception:
            return self._heuristic_decide(classification, resolution, ticket)


@dataclass
class TriageResult:
    ticket_id: str
    customer: str
    classification: Classification
    resolution: Resolution
    draft: Draft
    decision: EscalationDecision

    @property
    def as_dict(self) -> Dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "customer": self.customer,
            "classification": asdict(self.classification),
            "resolution": {
                "account": self.resolution.account,
                "order": self.resolution.order,
                "faq_hits": self.resolution.faq_hits,
                "no_relevant_context": self.resolution.no_relevant_context,
                "notes": self.resolution.notes,
            },
            "draft": asdict(self.draft),
            "decision": asdict(self.decision),
        }


class SupportTriagePipeline:
    def __init__(self, kb: MockKnowledgeBase, llm: Optional[OllamaClient] = None):
        self.classifier = TicketClassifierAgent(llm=llm)
        self.resolver = ResolverAgent(kb, llm=llm)
        self.drafter = ResponseDrafterAgent(llm=llm)
        self.decider = EscalationDeciderAgent(llm=llm)

    def process_ticket(self, ticket: Dict[str, Any]) -> TriageResult:
        classification = self.classifier.classify(ticket)
        resolution = self.resolver.resolve(ticket, classification)
        draft = self.drafter.draft(ticket, classification, resolution)
        decision = self.decider.decide(classification, resolution, ticket)
        return TriageResult(ticket["ticket_id"], ticket.get("customer", "Unknown"), classification, resolution, draft, decision)

    def process_all(self, tickets: List[Dict[str, Any]]) -> List[TriageResult]:
        return [self.process_ticket(ticket) for ticket in tickets]
