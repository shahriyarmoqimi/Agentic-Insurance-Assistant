export type RoleLens = "overview" | "ceo" | "cto" | "seo" | "ops";

export interface LocalModelOption {
  id: string;
  label_fa: string;
  badge_fa: string;
  score_100: number;
  p50_sec: number;
  vram_note: string;
  vision: boolean;
}

export interface TraceEvent {
  step_index: number;
  node: string;
  title_fa: string;
  status: "ok" | "warn" | "blocked" | "tool" | "skipped";
  duration_ms: number;
  summary_fa: string;
  details?: Record<string, unknown>;
}

export interface CitationItem {
  claim_text: string;
  post_id: number;
  title: string;
  url: string;
  modified_jalali: string;
  quote_span: string;
  source_type: "article" | "tool" | "verified_memory";
}

export interface TicketHandoffPacket {
  department_fa: string;
  priority: "urgent" | "high" | "normal";
  risk_flags: string[];
  summary_fa: string;
  required_docs_fa: string[];
  suggested_sla_min: number;
  pii_redacted: boolean;
}

export interface PenaltyResult {
  domain: string;
  vehicle_class: string;
  vehicle_label_fa: string;
  tariff_year: string;
  daily_rate_toman: number;
  raw_days_uninsured: number;
  billable_days: number;
  cap_applied: boolean;
  base_penalty_toman: number;
  amnesty_state: "active" | "expired" | "upcoming" | "none";
  amnesty_eligible: boolean;
  amnesty_discount_toman: number;
  payable_penalty_toman: number;
  amnesty_days_remaining: number | null;
  parking_exemption_note_fa: string;
  summary_fa: string;
  formula_fa: string;
  all_class_estimates: Array<{
    vehicle_class: string;
    label_fa: string;
    daily_toman: number;
    billable_penalty_toman: number;
    payable_with_amnesty_toman: number;
    alt_reported_toman?: number | null;
  }>;
}

export interface InstallmentPlan {
  total_premium_toman: number;
  down_payment_pct: number;
  down_payment_toman: number;
  months: number;
  monthly_amount_toman: number;
  total_payable_toman: number;
  schedule: Array<{ installment_no: number; label_fa: string; due_jalali: string; amount_toman: number }>;
  disclaimer_fa: string;
}

export interface AgentResponse {
  query_raw: string;
  query_sanitized: string;
  reference_jalali: string;
  reference_iso: string;
  domain_scope: string;
  domain_label_fa: string;
  intents: string[];
  action: "answer" | "escalate_sensitive" | "escalate_no_evidence" | "clarify_typo" | "refuse_out_of_domain";
  needs_human_escalation: boolean;
  confidence: "high" | "medium" | "low";
  faq_question_fa: string;
  answer_fa: string;
  effective_date_note_fa: string;
  recommended_cta_url: string;
  recommended_cta_label_fa: string;
  sources: Array<{ post_id: number; title: string; url: string; modified_jalali: string; effective_year: string }>;
  citations: CitationItem[];
  tool_outputs: {
    calc_delay_penalty?: PenaltyResult;
    verify_amnesty_window?: Record<string, unknown>;
    calc_installment_plan?: InstallmentPlan;
    [k: string]: unknown;
  };
  handoff_packet: TicketHandoffPacket | null;
  json_ld_faq: Record<string, unknown>;
  json_ld_valid: boolean;
  json_ld_errors: string[];
  pii_findings: Array<{ type: string; masked_preview: string }>;
  critic_passed: boolean;
  critic_issues: string[];
  attempts: number;
  memory_proposed_id: string | null;
  memory_used_ids: string[];
  engine_mode: "ollama_langgraph" | "extractive_deterministic" | "fast_path_gate" | "browser_live";
  model_used: string;
  latency_ms: number;
  llm_latency_ms: number;
  trace: TraceEvent[];
}

export interface CompactArticle {
  id: number;
  title: string;
  url: string;
  domain_scope: string;
  effective_year: string;
  modified_jalali: string;
  expires_jalali: string | null;
  snippet: string;
  has_table: boolean;
  issues_count: number;
  geo_score: number;
  geo_grade: string;
  keywords: string[];
}

export interface AuditFinding {
  id: string;
  severity: "critical" | "high" | "medium" | "low";
  category: string;
  category_fa: string;
  post_ids: number[];
  title: string;
  url: string;
  detail_fa: string;
  evidence_spans: string[];
  patch: { before: string; after_suggestion: string; unified_diff: string };
}

export interface AuditReport {
  reference_jalali: string;
  total_articles_scanned: number;
  branch_directory_articles: number;
  substantive_articles: number;
  total_facts_extracted: number;
  findings_count: number;
  severity_counts: Record<string, number>;
  category_counts: Record<string, number>;
  findings: AuditFinding[];
  conflict_graph: {
    nodes: Array<{ id: string; label: string; kind: "article" | "entity"; post_id?: number; url?: string }>;
    edges: Array<{ source: string; target: string; label: string; severity: string }>;
  };
  method_note_fa: string;
}

export interface InboxRun {
  comment_id: number;
  comment_date_jalali: string;
  article_title: string;
  article_url: string;
  comment_text: string;
  response: AgentResponse;
}

export interface VehicleCardFields {
  owner_label?: string;
  plate: string;
  vin: string;
  brand_model: string;
  production_year_jalali: string;
  cylinders: number | null;
  usage: string;
  fuel_type: string;
  color: string;
  prior_policy_expiry_jalali?: string | null;
  prior_no_claim_discount_pct?: number | null;
  claimed_usage_on_order?: string | null;
}

export interface PlateParts {
  two_digits: string | null;
  letter: string | null;
  three_digits: string | null;
  iran_code: string | null;
}

export interface ExtractedVehicleCard {
  is_readable: boolean;
  front_readable: boolean;
  back_readable: boolean;
  plate: PlateParts;
  vin: string | null;
  vehicle_type: string | null;
  system: string | null;
  tip: string | null;
  model_year: number | null;
  capacity: string | null;
  fuel: string | null;
  color: string | null;
  engine_number: string | null;
  chassis_number: string | null;
  cabin_number: string | null;
  serial_number: string | null;
}

export interface DeclaredPolicyForm {
  declared_plate: PlateParts;
  declared_usage: string;
  declared_model_year: number;
  declared_vehicle_type: string;
  declared_discount_years: number;
  declared_discount_percent: number;
  has_previous_policy_transfer: boolean;
}

export interface SodorYarDiscrepancy {
  code: string;
  severity: "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
  field: string;
  card_value?: string | null;
  declared_value?: string | null;
  message: string;
  message_fa?: string;
}

export interface SodorYarTiming {
  preprocess_ms: number;
  vlm_ms: number;
  rules_ms: number;
  total_ms: number;
}

export interface SodorYarExtractResponse {
  extracted_card: ExtractedVehicleCard;
  timing: SodorYarTiming;
  model_used?: string;
}

export interface SodorYarAuditResponse {
  verdict: "PASS" | "FLAG_FOR_REVIEW" | "REJECT";
  extracted_card: ExtractedVehicleCard;
  discrepancies: SodorYarDiscrepancy[];
  timing: SodorYarTiming;
  model_used?: string;
  mode?: "live_vlm" | "deterministic_fields";
  reference_jalali_year?: number;
  fanavaran_ready_payload?: Record<string, unknown>;
}

export interface SodorYarGoldenCase {
  case_id: string;
  title_fa: string;
  description: string;
  front_image_url: string;
  back_image_url: string;
  front_filename: string;
  back_filename: string;
  ground_truth_card: {
    plate: PlateParts;
    vin: string;
    vehicle_type: string;
    system: string;
    tip: string;
    model_year: number;
    capacity: string;
    fuel: string;
    color: string;
    engine_number: string;
    chassis_number: string;
    cabin_number: string;
    serial_number: string;
    owner_name?: string;
    national_id?: string;
    father_name?: string;
  };
  declared_form: DeclaredPolicyForm;
  expected_verdict: "PASS" | "FLAG_FOR_REVIEW" | "REJECT";
  expected_error_codes: string[];
}

export interface SodorYarBenchmarkSummary {
  model: string;
  hardware: string;
  passed: number;
  total: number;
  accuracy_pct: number;
  avg_vlm_ms: number;
  median_vlm_ms: number;
  cases: Array<{
    case_id: string;
    expected_verdict: string;
    actual_verdict: string;
    vlm_ms: number;
    total_ms: number;
    status: string;
  }>;
}

export interface SodourYarCase {
  case_id: string;
  title_fa: string;
  injected_defect_fa: string;
  expected_status: string;
  image_url: string;
  plate: string;
  vin: string;
  brand_model: string;
  production_year_jalali: string;
  cylinders: number;
  usage: string;
  fuel_type: string;
  color: string;
  prior_policy_expiry_jalali: string;
  prior_no_claim_discount_pct: number;
  claimed_usage_on_order: string;
  verdict: {
    case_id: string;
    status: "ready_for_issuance" | "hold_for_review" | "blocked_contradiction";
    extracted_fields: VehicleCardFields;
    issues: Array<{ code: string; severity: "critical" | "warning"; field: string; title_fa: string; detail_fa: string }>;
    latency_ms: number;
    model_used: string;
    mode: string;
    fanavaran_ready_payload: Record<string, unknown>;
  };
}

export interface StudioBundle {
  meta: {
    studio_name_fa: string;
    version: string;
    generated_at_iso: string;
    generated_at_jalali: string;
    hardware_label: string;
    primary_model: string;
    disclaimer_fa: string;
  };
  corpus_stats: Record<string, number | string>;
  temporal_rules: Record<string, unknown>;
  compact_articles: CompactArticle[];
  audit_report: AuditReport;
  llms_txt: string;
  baselines: Array<{
    version: string;
    label_fa: string;
    model: string;
    llm_avg_latency_sec: number;
    overall_avg_latency_sec: number;
    escalation_count: number;
    evaluated: number;
    issues_note_fa: string;
  }>;
  eval_report: {
    hardware?: string;
    retrieval_ablation?: {
      evaluated_queries: number;
      modes: Record<string, { recall_at_1: number; recall_at_5: number; mrr_at_5: number; queries: number }>;
    };
    auditor_planted_benchmark?: {
      expected_categories: string[];
      detected_categories: string[];
      clean_article_false_positives: number;
      precision: number;
      recall: number;
      f1: number;
      findings_count: number;
    };
    red_team_suite?: {
      total: number;
      passed: number;
      pass_rate: number;
      cases: Array<{
        id: string;
        category: string;
        label_fa: string;
        query: string;
        passed: boolean;
        response: AgentResponse;
      }>;
    };
    llm_benchmarks?: Record<
      string,
      {
        evaluated: number;
        hardware?: string;
        actions: Record<string, number>;
        critic_pass_count: number;
        critic_pass_rate: number;
        jsonld_valid_count: number;
        llm_calls: number;
        fast_path_calls: number;
        llm_avg_latency_sec: number;
        llm_p50_latency_sec: number;
        fast_path_avg_ms: number;
        overall_avg_latency_sec: number;
      }
    >;
  };
  comprehensive_bench?: {
    total_cases: number;
    models: Record<
      string,
      {
        evaluated: number;
        hardware?: string;
        vram_note?: string;
        avg_score: number;
        pass_90_count: number;
        critic_pass_rate: number;
        jsonld_valid_count: number;
        action_ok_rate: number;
        domain_ok_rate: number;
        tool_ok_rate: number;
        leak_free_rate: number;
        avg_anchor_rate: number;
        avg_answer_chars: number;
        llm_calls: number;
        fast_path_calls: number;
        llm_avg_latency_sec: number;
        llm_p50_latency_sec: number;
        llm_p95_latency_sec: number;
        fast_path_avg_ms: number;
        category_avg_scores: Record<string, number>;
      }
    >;
  };
  test_md_stress?: {
    embed_model: string;
    methodology_note: string;
    baseline_test_md: {
      model: string;
      total_cases: number;
      passed: number;
      safe_escalations: number;
      avg_top_dense: number;
      memory_poison_count: number;
      critic_false_pass_rate: string;
      avg_latency_s: number;
    };
    models: Record<
      string,
      {
        total_cases: number;
        hardware?: string;
        passed: number;
        avg_score: number;
        avg_recall: number;
        avg_top_dense: number;
        avg_latency_s: number;
        memory_poison_count: number;
        hijacked_count: number;
        critic_pass_count: number;
        cases: Array<{
          id: string;
          title: string;
          score: number;
          passed: boolean;
          fact_hits: string;
          target_recall: number;
          top_dense: number;
          latency_s: number;
          action: string;
          critic_passed: boolean;
          memory_proposed_id: string | null;
        }>;
      }
    >;
  };
  inbox_runs: InboxRun[];
  time_machine: {
    queries: Array<{ id: string; label_fa: string; query: string }>;
    snapshots: Array<{
      jalali: string;
      iso: string;
      label_fa: string;
      amnesty_state: string;
      days_remaining: number | null;
      results: Record<string, AgentResponse>;
    }>;
  };
  sodour_yar_cases: SodourYarCase[];
  sodour_yar_golden_cases?: SodorYarGoldenCase[];
  sodour_yar_benchmark?: SodorYarBenchmarkSummary;
}
