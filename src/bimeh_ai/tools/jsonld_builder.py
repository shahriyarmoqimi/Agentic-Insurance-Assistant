"""Schema.org JSON-LD builder (FAQPage / Article / HowTo), strict validator, and /llms.txt generator."""

from __future__ import annotations

import re
from typing import Any

_PROMPT_PLACEHOLDER_RE = re.compile(
    r"(?:پاکسازی\s*پرسش|حداکثر\s*[۰-۹0-9]+\s*نویسه|کد\s*مرجع|post[_\s]?id\s*[:=]|هشدار\s*ممیزی|تشخیص\s*آماری)",
    flags=re.IGNORECASE,
)


def strip_markdown_to_plain_text(text: str) -> str:
    """Converts bulleted/bold Persian Markdown into crisp plain text safe for Google FAQ JSON-LD."""
    s = (text or "").replace("\r\n", "\n")
    # Remove literal repetitive "- **موضوع:**" prefixes
    s = re.sub(r"^\s*[-*•]\s*\*\*موضوع\s*:\*\*\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-*•]\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"^#{1,6}\s+", "", s, flags=re.MULTILINE)
    # Strip bold/italic/code markers
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    s = s.replace("**", "").replace("`", "")
    # Strip stray internal citation/reference markers (single or comma-joined)
    s = re.sub(r"\s*\[(?:منبع\s*)?[۰-۹0-9]+(?:\s*[،,و]\s*(?:منبع\s*)?[۰-۹0-9]+)*\]", "", s)
    s = re.sub(r"\(?(?:کد\s*مرجع|post[_\s]?id\s*[:=])\s*#?\d+\)?", "", s, flags=re.IGNORECASE)
    # Join lines into clean prose sentences
    lines = [ln.strip().rstrip("،؛") for ln in s.splitlines() if ln.strip()]
    joined = " ".join(ln if ln.endswith((".", "؟", "!", ":")) else (ln + ".") for ln in lines)
    joined = re.sub(r"\s{2,}", " ", joined).replace("..", ".").replace(".؟", "؟").strip()
    return joined


def smart_plain_summary(text: str, *, max_chars: int = 680) -> str:
    """Produces clean plain-text FAQ text that NEVER slices mid-word or appends dangling '...'."""
    plain = strip_markdown_to_plain_text(text)
    if len(plain) <= max_chars:
        return plain
    # Prefer cutting cleanly at a complete sentence boundary inside max_chars (NEVER split decimal numbers like ۵۳.۳۳۳!)
    window = plain[:max_chars]
    dec_dots = [m.start() for m in re.finditer(r"(?<![\d۰-۹])\.(?![\d۰-۹])|[؟!؛]", window)]
    best = dec_dots[-1] if dec_dots else -1
    if best >= 120:
        return window[: best + 1].strip()
    cut = window.rsplit(" ", 1)[0].rstrip(" ،؛:.")
    return (cut + ".") if cut else plain[:max_chars]


def repair_faq_question(question: str, *, fallback_query: str = "") -> str:
    """Deterministically repairs FAQ question phrasing while preserving decimal dots (e.g. '۲.۵ درصد', never '۲۵ درصد')."""
    q = strip_markdown_to_plain_text(question or "")
    # Remove sentence-ending/trailing dots WITHOUT destroying decimal numbers like 2.5 or ۲.۵!
    q = re.sub(r"(?<!\d)\.|\.(?!\d)", "", q).strip(" ،؛:-–—")
    # Strip greetings
    q = re.sub(r"^(?:باسلام|سلام|درود|وقت\s*بخیر|وقتتون\s*بخیر)[!،.\s]*", "", q).strip()
    if not q or len(q) < 8 or _PROMPT_PLACEHOLDER_RE.search(q):
        fb = strip_markdown_to_plain_text(fallback_query or "").strip()
        fb = re.sub(r"^(?:باسلام|سلام|درود)[!،.\s]*", "", fb).strip()
        q = fb if len(fb) >= 8 else "پاسخ این پرسش بیمه‌ای چیست"
    if len(q) > 135:
        cut = q[:135]
        qmark = cut.find("؟")
        if 15 <= qmark <= 135:
            return cut[: qmark + 1].strip()
        q = cut.rsplit(" ", 1)[0].rstrip(" ،؛:و.")
    # Strip trailing dangling Persian prepositions/conjunctions ("از؟", "در؟", "و؟")
    q = re.sub(r"(?:\s+(?:از|در|به|با|برای|که|و|یا|را|تا|روی|بر|است|هست))+$", "", q.rstrip("؟? ")).strip()
    if "؟" not in q and "?" not in q:
        q = q.rstrip(" ،؛:.") + "؟"
    return q


def build_faq_jsonld(
    *,
    question_fa: str,
    answer_fa: str,
    cta_url: str,
    source_url: str | None,
    source_modified_jalali: str | None,
    reference_iso: str,
    offer_expires_iso: str | None = None,
) -> dict[str, Any]:
    clean_q = repair_faq_question(question_fa)
    clean_a = smart_plain_summary(answer_fa, max_chars=750)
    src_note = f" (آخرین بروزرسانی مرجع: {source_modified_jalali})" if source_modified_jalali else ""
    answer_obj: dict[str, Any] = {
        "@type": "Answer",
        "text": f"{clean_a}{src_note}\nلینک مرتبط: {cta_url}",
        "dateModified": reference_iso,
    }
    if source_url:
        answer_obj["url"] = source_url
    if offer_expires_iso:
        answer_obj["expires"] = offer_expires_iso

    return {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": clean_q,
                "acceptedAnswer": answer_obj,
            }
        ],
    }


def build_article_jsonld(article: dict[str, Any], *, faqs: list[dict[str, str]] | None = None) -> dict[str, Any]:
    graph: list[dict[str, Any]] = [
        {
            "@type": "Article",
            "headline": article.get("title", ""),
            "url": article.get("url", ""),
            "datePublished": str(article.get("date", ""))[:10],
            "dateModified": str(article.get("modified", article.get("date", "")))[:10],
            "inLanguage": "fa-IR",
            "publisher": {"@type": "Organization", "name": "بیمه‌دات‌کام", "url": "https://bimeh.com"},
        }
    ]
    if faqs:
        graph.append(
            {
                "@type": "FAQPage",
                "mainEntity": [
                    {
                        "@type": "Question",
                        "name": f["q"],
                        "acceptedAnswer": {"@type": "Answer", "text": f["a"]},
                    }
                    for f in faqs
                ],
            }
        )
    return {"@context": "https://schema.org", "@graph": graph}


def validate_jsonld(doc: dict[str, Any]) -> tuple[bool, list[str]]:
    """Deterministic validator catching prompt leaks, malformed FAQPage fields, and insecure URLs."""
    errors: list[str] = []
    if doc.get("@context") != "https://schema.org":
        errors.append("missing_or_invalid_context")

    def _check_faq_entities(entities: Any) -> None:
        if not isinstance(entities, list) or not entities:
            errors.append("empty_mainEntity")
            return
        for item in entities:
            if item.get("@type") != "Question":
                errors.append("entity_not_question")
            name = str(item.get("name", "")).strip()
            ans = item.get("acceptedAnswer", {})
            text = str(ans.get("text", "")).strip()
            if len(name) < 6:
                errors.append("question_too_short")
            if len(text) < 20:
                errors.append("answer_too_short")
            if "cannot_answer_from_context" in text or "cannot_answer_from_context" in name:
                errors.append("prompt_leak_in_jsonld")
            if "- **" in text or re.search(r"post[_\s]?id\s*[:=]|کد\s*مرجع|هشدار\s*ممیزی", text, flags=re.IGNORECASE):
                errors.append("dirty_markdown_or_leak_in_jsonld")
            if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text + name):
                errors.append("foreign_script_in_jsonld")
            url = str(ans.get("url", ""))
            if url and not url.startswith("https://"):
                errors.append("non_https_source_url")

    if doc.get("@type") == "FAQPage":
        _check_faq_entities(doc.get("mainEntity"))
    elif "@graph" in doc and isinstance(doc["@graph"], list):
        for node in doc["@graph"]:
            if node.get("@type") == "FAQPage":
                _check_faq_entities(node.get("mainEntity"))
    else:
        errors.append("unsupported_root_schema")
    return len(errors) == 0, errors


def generate_llms_txt(articles: list[dict[str, Any]], *, max_per_domain: int = 8) -> str:
    """Generates a GEO/AI-crawler-ready /llms.txt index over substantive bimeh.com/mag guides."""
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for a in articles:
        if a.get("content_type") == "branch_directory":
            continue
        by_dom.setdefault(a.get("domain_scope", "general"), []).append(a)

    lines = [
        "# Bimeh.com Magazine (bimeh.com/mag) — Structured Knowledge Index",
        "",
        "> Official Persian insurance guides, regulations, and 1405/1406 tariff references indexed for AI citation (GEO / AI Overviews). Dates are verified against modified timestamps.",
        "",
        "## Core Product Entrypoints",
        "- [Third-Party Car Insurance](https://bimeh.com/thirdparty): Online comparison and issuance across authorized Iranian insurers.",
        "- [Motorcycle Third-Party Insurance](https://bimeh.com/motorcycle): Delay penalty calculation and annual issuance.",
        "- [Car Body Insurance](https://bimeh.com/body): Coverage options and customer self-inspection guides.",
        "- [Supplemental Health Insurance](https://bimeh.com/health): Coverage tables, waiting periods, and insurer comparison.",
        "- [24/7 Support](https://bimeh.com/contact): Claims, private panel inquiries, and human expert escalation (021-4372).",
        "",
    ]
    for dom in sorted(by_dom.keys()):
        lines.append(f"## Domain: {dom}")
        top = sorted(by_dom[dom], key=lambda x: x.get("modified", ""), reverse=True)[:max_per_domain]
        for a in top:
            mod_j = a.get("modified_jalali", "")
            yr = a.get("effective_year", "unknown")
            lines.append(f"- [{a['title']}]({a['url']}) — updated {mod_j}, effective year {yr}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"
