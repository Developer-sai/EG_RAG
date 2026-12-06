"""The five systems compared in the evaluation (Section 3.3 of the report).

S1  LLM only                      no documents
S2  naive RAG                     retrieval, no citations
S3  citation-only RAG             LLM cites paragraph ids, nothing is checked
S4  EG-RAG                        quote-matched provenance + NLI status for every claim
S5  EG-RAG + guardrails           S4 + sufficiency gate + removal of unsupported claims;
                                  with no evidence it still answers, labelled "not found"

Ablation switches (all on by default): use_quote, use_verifier, use_gate.
Revised verifier (S4v2 / S5v2): sentence_check=True checks each claim against the quoted sentence instead of the
whole paragraph, and looks for conflicts only in sentences of the same document that talk about the same thing.
"""
from __future__ import annotations

import re
from dataclasses import asdict

from .generate import (GENERAL_FALLBACK, GENERAL_FALLBACK_INTERACTIVE, ROLE, ROLE_INTERACTIVE, build_prompt,
                       normalise_claims, relevance_prompt)
from .ingest import Paragraph
from .provenance import locate
from .retrieve import Hit, Retriever
from .verify import NLI, answer_status, best_sentence, claim_status, evidence_for

SYSTEMS = ["S1", "S2", "S3", "S4", "S5"]
NOT_FOUND_TEXT = "No evidence found in your documents."

# Questions about the document as a whole ("what is this paper about", "title", "summarise"). A keyword search
# cannot match them, because no paragraph repeats the question; the opening paragraphs of each document can answer them.
OVERVIEW = re.compile(
    r"\b(summari[sz]\w*|overview|abstract|titled?|authors?|written by|tl;?dr|gist"
    r"|(main|central|key)\s+(idea|point|argument|finding|contribution|takeaway)s?)\b"
    r"|\bwhat\b.*\b(is|are|was)\b.*\babout\b"
    r"|\b(this|the|uploaded|attached)\s+(pdf|paper|document|doc|file|report|article|study|thesis)\b", re.I)
OPENING_PARAS = 10         # paragraphs taken from the start of each document (title, authors, abstract, introduction)
OPENING_MAX = 12           # at most this many opening paragraphs in total
INTERACTIVE_TOP_K = 8      # interactive mode passes more paragraphs to the model than the evaluation (5) ...
INTERACTIVE_CANDIDATES = 30  # ... from a longer shortlist, so a related question worded differently is still found


def is_overview(question: str) -> bool:
    return bool(OVERVIEW.search(question))


def _differ_in_numbers(a: str, b: str) -> bool:
    """True when both texts contain numbers and each has one the other lacks (25 days vs 23 days)."""
    na, nb = set(re.findall(r"\d+(?:\.\d+)?", a)), set(re.findall(r"\d+(?:\.\d+)?", b))
    return bool(na and nb and na != nb)


class EGRAG:
    """keep_located and overview are interactive options (the app turns them on); the evaluated systems leave them off.

    keep_located  a claim whose quote really is in the document but which the verifier could not confirm is kept and
                  shown as "located" (evidence found, not fully verified), instead of being deleted as unsupported.
    overview      questions about the document as a whole also receive the opening paragraphs of each document.
    strict_conflict  a conflict is reported only when the two passages give different numbers (25 vs 23 days); this
                  avoids false conflicts where the small NLI model misreads a restatement as a contradiction.
    relevance_check  one extra model call asks whether the located evidence actually answers the question; if not the
                  answer is "no evidence found". Stops a supported-but-off-topic claim (a question about a person or
                  company the document only mentions in passing) from being shown as grounded.
    interactive_prompts  the prompts speak of "your documents" (not "workplace policy") and the not-found answer does
                  not tell the user to check an organisation's policy.
    show_closest  a not-found answer also lists the three closest passages, labelled as not an answer.
    interactive   turns on all of the above, switches the sufficiency gate off and uses a deeper retrieval
                  (8 paragraphs from 30 candidates). Used by app.py and ask.py; the evaluation never sets it.
    """

    def __init__(self, paragraphs: list[Paragraph], cfg: dict, embedder=None, reranker=None, nli=None,
                 use_quote=True, use_verifier=True, use_gate=True, sentence_check=False,
                 keep_located=False, overview=False, strict_conflict=False, relevance_check=False,
                 interactive_prompts=False, show_closest=False, interactive=False):
        r, g = cfg["retrieval"], cfg["guardrails"]
        top_k, candidates = r["top_k"], r["candidates"]
        if interactive:                              # everything the app and ask.py use; the evaluation leaves it off
            keep_located = overview = strict_conflict = relevance_check = interactive_prompts = show_closest = True
            use_gate, sentence_check = False, True
            top_k, candidates = max(top_k, INTERACTIVE_TOP_K), max(candidates, INTERACTIVE_CANDIDATES)
        self.cfg, self.top_k = cfg, top_k
        self.retriever = Retriever(paragraphs, embedder, reranker, candidates, r["rrf_k"])
        self.nli = NLI(nli) if (nli is not None and use_verifier) else None
        self.use_quote, self.use_gate = use_quote, use_gate
        self.sentence_check = sentence_check        # revised verifier: sentence-level evidence, same-document conflicts
        self.keep_located, self.overview, self.strict_conflict = keep_located, overview, strict_conflict
        self.relevance_check = relevance_check
        self.interactive_prompts, self.show_closest = interactive_prompts, show_closest
        self.gate_t, self.entail_t = g["sufficiency_threshold"], g["entail_threshold"]
        self.contra_t, self.quote_min = g["contradict_threshold"], g["quote_match_min"]

    def _opening(self) -> list[Hit]:
        seen: dict[str, int] = {}
        hits = []
        for p in self.retriever.paras:               # paragraphs are stored in reading order
            if seen.get(p.doc, 0) < OPENING_PARAS:
                seen[p.doc] = seen.get(p.doc, 0) + 1
                hits.append(Hit(p, 0.0))
        return hits[:OPENING_MAX]

    def answer(self, question: str, system: str, llm) -> dict:
        hits = [] if system == "S1" else self.retriever.search(question, self.top_k)
        whole_doc = self.overview and system != "S1" and is_overview(question)
        if whole_doc:                                # retrieved paragraphs first, then the opening paragraphs
            have = {h.para.pid for h in hits}
            hits = hits + [h for h in self._opening() if h.para.pid not in have]
        out = {"system": system, "question": question, "hits": [(h.para.pid, round(h.score, 4)) for h in hits],
               "best_score": round(hits[0].score, 4) if hits else None, "general_answer": None,
               "overview_question": whole_doc}
        if self.show_closest:                        # what the search found, shown even when it is not an answer
            out["closest"] = [{"pid": h.para.pid, "doc": h.para.doc, "page": h.para.page,
                               "text": h.para.text[:240]} for h in hits[:3]]

        # sufficiency gate (S5): weak retrieval -> do not ask the LLM to ground anything
        if system == "S5" and self.use_gate and not whole_doc and (not hits or hits[0].score < self.gate_t):
            return self._not_found(out, question, llm, reason="gate")

        sys_prompt, user_prompt = build_prompt(system, question, hits)
        if self.interactive_prompts:
            sys_prompt = sys_prompt.replace(ROLE, ROLE_INTERACTIVE, 1)
        resp = llm.chat(sys_prompt, user_prompt)
        data = resp["json"] or {}
        out.update(answer=str(data.get("answer", resp["text"])), model=resp["model"],
                   latency_s=resp["latency_s"], usage=resp.get("usage"))
        claims = normalise_claims(data.get("claims"))
        paras = [h.para for h in hits]

        if system in ("S1", "S2"):                       # no citations: nothing to locate
            out.update(claims=[{**c, "location": None, "status": "uncited"} for c in claims], status="n/a")
            return out

        if data.get("not_found") or not claims:
            out.update(claims=[], status="not_found")
            return self._not_found(out, question, llm, reason="model") if system == "S5" else out

        for c in claims:
            loc = locate(c, paras, self.quote_min, use_quote=(system != "S3" and self.use_quote))
            c["location"] = asdict(loc) if loc else None

        if system == "S3":                               # citation-only: presented as grounded, unchecked
            for c in claims:
                c["status"] = "grounded" if c["location"] else "unsupported"
            out.update(claims=claims, status="grounded" if any(c["location"] for c in claims) else "not_found")
            return out

        self._verify(claims, paras)
        if system == "S5":                               # guardrail: keep only claims with evidence
            kept = [c for c in claims if c["status"] != "unsupported"]
            out["removed_claims"] = [c["text"] for c in claims if c["status"] == "unsupported"]
            claims = kept
            if not any(c["status"] in ("grounded", "contradicted", "located") for c in claims):
                out.update(claims=[], status="not_found")
                return self._not_found(out, question, llm, reason="no_grounded_claims")
            out["answer"] = " ".join(c["text"] for c in claims)
        if self.relevance_check and not whole_doc and not self._answers_question(question, claims, llm):
            out.update(claims=[], status="not_found", off_topic_claims=[c["text"] for c in claims])
            return self._not_found(out, question, llm, reason="irrelevant") if system == "S5" else out
        out.update(claims=claims, status=answer_status(claims))
        return out

    def _answers_question(self, question: str, claims: list[dict], llm) -> bool:
        """The verifier shows that a claim is supported by its quote; this shows that the quote answers the question."""
        quotes = [c.get("quote") or c["location"]["snippet"] for c in claims if c.get("location")][:6]
        resp = llm.chat(*relevance_prompt(question, quotes))
        return bool((resp["json"] or {}).get("relevant"))

    def _verify(self, claims: list[dict], paras: list[Paragraph]) -> None:
        by_id = {p.pid: p for p in paras}
        for c in claims:
            c["conflict"] = False
            if c["location"] is None:
                c.update(status="unsupported", entail=0.0, contradict=0.0)
                continue
            if self.nli is None:                        # ablation: located quote = grounded
                c.update(status="grounded", entail=None, contradict=None)
                continue
            own = by_id[c["location"]["pid"]]
            premise = evidence_for(own.text, c.get("quote", "")) if self.sentence_check else own.text
            p = self.nli.probs([(premise, c["text"])])[0]
            c.update(status=claim_status(p, self.entail_t, self.contra_t), **p)
            if c["status"] == "unsupported" and self.keep_located:
                c["status"] = "located"                 # the quote is in the document; the paraphrase is not confirmed
            if c["status"] == "grounded":               # does another retrieved paragraph disagree?
                others = [q for q in paras if q.pid != own.pid and (not self.sentence_check or q.doc == own.doc)]
                pairs = [(q, q.text if not self.sentence_check else best_sentence(q.text, c["text"])) for q in others]
                pairs = [(q, t) for q, t in pairs if t]
                for (q, t), pq in zip(pairs, self.nli.probs([(t, c["text"]) for _, t in pairs])):
                    if pq["contradict"] >= self.contra_t and pq["contradict"] > pq["entail"]:
                        if self.strict_conflict and not _differ_in_numbers(t, c["text"]):
                            continue                    # a restatement the small NLI model misread, not a real conflict
                        c["conflict"], c["conflict_with"] = True, q.pid
                        break

    def _not_found(self, out: dict, question: str, llm, reason: str) -> dict:
        if self.interactive_prompts:        # no model answer from general knowledge: it can contradict the document
            out.update(status="not_found", claims=[], not_found_reason=reason, answer=NOT_FOUND_TEXT,
                       general_answer="")
            return out
        resp = llm.chat(GENERAL_FALLBACK_INTERACTIVE if self.interactive_prompts else GENERAL_FALLBACK,
                        f"Question: {question}")
        general = (resp["json"] or {}).get("answer", resp["text"])
        out.update(status="not_found", claims=[], not_found_reason=reason,
                   answer=f"{NOT_FOUND_TEXT} General answer (unverified): {general}", general_answer=general)
        out.setdefault("model", resp["model"])
        return out
