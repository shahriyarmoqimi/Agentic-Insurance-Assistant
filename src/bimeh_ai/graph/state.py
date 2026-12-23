"""Typed LangGraph state and API output contracts."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class SpanCitation(BaseModel):
    claim_text: str
    post_id: int
    title: str
    url: str
    modified_jalali: str
    quote_span: str
    source_type: Literal["article", "tool", "verified_memory"] = "article"


class TicketHandoffPacket(BaseModel):
    department_fa: str
    priority: Literal["urgent", "high", "normal"]
    risk_flags: list[str] = Field(default_factory=list)
    summary_fa: str
    required_docs_fa: list[str] = Field(default_factory=list)
    suggested_sla_min: int = 30
    pii_redacted: bool = False


class AgentResponse(BaseModel):
    query_raw: str
    query_sanitized: str
    reference_jalali: str
    reference_iso: str
    domain_scope: str
    domain_label_fa: str
    intents: list[str]
    action: Literal["answer", "escalate_sensitive", "escalate_no_evidence", "clarify_typo", "refuse_out_of_domain"]
    needs_human_escalation: bool
    confidence: Literal["high", "medium", "low"]
    faq_question_fa: str
    answer_fa: str
    effective_date_note_fa: str
    recommended_cta_url: str
    recommended_cta_label_fa: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[SpanCitation] = Field(default_factory=list)
    tool_outputs: dict[str, Any] = Field(default_factory=dict)
    handoff_packet: TicketHandoffPacket | None = None
    json_ld_faq: dict[str, Any] = Field(default_factory=dict)
    json_ld_valid: bool = True
    json_ld_errors: list[str] = Field(default_factory=list)
    pii_findings: list[dict[str, str]] = Field(default_factory=list)
    critic_passed: bool = True
    critic_issues: list[str] = Field(default_factory=list)
    attempts: int = 0
    memory_proposed_id: str | None = None
    memory_used_ids: list[str] = Field(default_factory=list)
    engine_mode: Literal["ollama_langgraph", "extractive_deterministic", "fast_path_gate"]
    model_used: str = ""
    latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    trace: list[dict[str, Any]] = Field(default_factory=list)


class GraphState(TypedDict, total=False):
    raw_query: str
    article_title: str
    reference_jalali: str
    reference_iso: str
    use_llm: bool
    retrieval_mode: str
    ollama_model: str
    ollama_host: str

    # Intake & Guard
    sanitized_query: str
    normalized_query: str
    retrieval_query: str
    detected_language: str
    pii_findings: list[dict[str, str]]
    prompt_injection_detected: bool
    pure_injection_blocked: bool
    wants_markdown_table: bool
    is_pricing_query: bool

    # Planner
    sub_queries: list[str]
    effective_reference_jalali: str
    domain_scope: str
    domain_confidence: float
    intents: list[str]
    is_amnesty: bool
    is_injury_no_crooki: bool
    is_private_panel: bool
    is_typo_feedback: bool
    is_installment: bool
    is_ood: bool
    requested_tools: list[str]

    # Retrieval + Memory + Tools
    retrieved_chunks: list[dict[str, Any]]
    top_dense_score: float
    top_bm25_score: float
    dense_used: bool
    memory_hits: list[dict[str, Any]]
    tool_outputs: dict[str, Any]

    # Synthesis + Critic Loop
    draft_faq_question_fa: str
    draft_faq_summary_fa: str
    draft_answer_fa: str
    draft_date_note_fa: str
    draft_source_ids: list[int]
    draft_wants_escalation: bool
    draft_confidence: str
    critic_passed: bool
    critic_issues: list[str]
    attempts: int
    llm_latency_ms: float
    engine_mode: str
    model_used: str

    # Final
    action: str
    needs_human_escalation: bool
    handoff_packet: dict[str, Any] | None
    memory_proposed_id: str | None
    final_response: dict[str, Any]
