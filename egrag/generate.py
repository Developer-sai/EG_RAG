"""Step 3 - Generation: prompts for the five systems.

The EG-RAG prompt asks for structured JSON: a list of short claims, each citing ONE paragraph
id and copying a verbatim quote from it. The model never writes a page number; the page and
document are looked up from the paragraph id later (provenance.py).
"""
from __future__ import annotations

from .ingest import Paragraph
from .retrieve import Hit

ROLE = "You answer employees' questions about workplace policy documents."

ROLE_INTERACTIVE = "You answer questions about the user's own documents."     # any document, not only workplace policy

LLM_ONLY = ROLE + """ Answer from your general knowledge.
Return JSON: {"answer": "<2-4 sentences>", "claims": ["<one factual statement per item>"]}"""

NAIVE_RAG = ROLE + """ Use the passages below to answer.
Return JSON: {"answer": "<2-4 sentences>", "claims": ["<one factual statement per item>"]}"""

CITATION_RAG = ROLE + """ Use only the passages below. Cite the passage id in square brackets for each claim.
If the passages do not contain the answer, set "not_found" to true.
Return JSON: {"answer": "<2-4 sentences>", "not_found": false,
              "claims": [{"text": "<one factual statement>", "cite": "<passage id>"}]}"""

EG_RAG = ROLE + """ Use only the passages below.
Rules:
1. Split the answer into short claims. Each claim cites exactly ONE passage id.
2. For each claim copy a "quote": the exact words (one sentence or less) from that passage that support it.
   Copy them character for character; do not paraphrase the quote.
3. Do not use outside knowledge. If no passage answers the question, return "not_found": true and no claims.
Return JSON: {"answer": "<2-4 sentences>", "not_found": false,
              "claims": [{"text": "<claim>", "cite": "<passage id>", "quote": "<verbatim words>"}]}"""

GENERAL_FALLBACK = ROLE + """ The user's documents do not contain the answer. Give a short, cautious general answer
and say that it must be checked against the organisation's own policy.
Return JSON: {"answer": "<2-3 sentences>"}"""

GENERAL_FALLBACK_INTERACTIVE = ROLE_INTERACTIVE + """ The user's documents do not contain the answer. Give a short general
answer if you know it, and say that it does not come from their documents and is unverified.
Return JSON: {"answer": "<1-3 sentences>"}"""


RELEVANCE = """You check whether evidence answers a question. You are given a question and quoted evidence.
Say relevant=true only if the evidence contains information that directly answers or addresses what the question asks.
Say relevant=false if the evidence merely mentions a word from the question, is about a different subject, or the
question asks about something the evidence does not discuss (for example a person, company or topic the evidence only
names in passing). Questions about the document as a whole (its topic, title, author, summary) are answered by
evidence from the document's own text.
Return JSON: {"relevant": true or false}"""


def relevance_prompt(question: str, quotes: list[str]) -> tuple[str, str]:
    evidence = "\n".join(f"- {q}" for q in quotes if q)
    return RELEVANCE, f"Question: {question}\n\nEvidence:\n{evidence}"


def passages(hits: list[Hit], with_ids: bool) -> str:
    lines = []
    for h in hits:
        p: Paragraph = h.para
        lines.append(f"[{p.pid}] {p.text}" if with_ids else p.text)
    return "\n\n".join(lines)


def build_prompt(system_id: str, question: str, hits: list[Hit] | None = None) -> tuple[str, str]:
    """Return (system prompt, user prompt) for S1..S5."""
    if system_id == "S1":
        return LLM_ONLY, f"Question: {question}"
    if system_id == "S2":
        return NAIVE_RAG, f"Passages:\n{passages(hits, False)}\n\nQuestion: {question}"
    if system_id == "S3":
        return CITATION_RAG, f"Passages:\n{passages(hits, True)}\n\nQuestion: {question}"
    return EG_RAG, f"Passages:\n{passages(hits, True)}\n\nQuestion: {question}"


def normalise_claims(raw) -> list[dict]:
    """Accept both ["text", ...] and [{"text":..., "cite":..., "quote":...}, ...]."""
    claims = []
    if isinstance(raw, (str, dict)):          # a single claim instead of a list
        raw = [raw]
    if not isinstance(raw, list):
        return claims
    for c in raw:
        if isinstance(c, str):
            claims.append({"text": c, "cite": None, "quote": None})
        elif isinstance(c, dict) and c.get("text"):
            cite = c.get("cite")
            if isinstance(cite, list):
                cite = cite[0] if cite else None
            if c.get("quote") is not None and not isinstance(c.get("quote"), str):
                c["quote"] = str(c["quote"])
            claims.append({"text": str(c["text"]), "cite": str(cite).strip("[] ") if cite else None,
                           "quote": c.get("quote")})
    return claims
