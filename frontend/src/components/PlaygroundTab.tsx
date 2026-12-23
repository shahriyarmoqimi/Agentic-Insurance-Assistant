import { ArrowUpLeft, BookOpen, CheckCircle2, Loader2, PhoneCall, Send, X } from "lucide-react";
import { useMemo, useState } from "react";
import { runBrowserAgent } from "../lib/browserEngine";
import { buildServiceHeaders } from "../lib/serviceHeaders";
import type { AgentResponse, StudioBundle } from "../types";
import { SafeMarkdown } from "./SafeMarkdown";

const SAMPLE_QUESTIONS = [
  "موتورم از سال ۹۸ تا الان بیمه نشده؛ جریمه دیرکرد آن چطور محاسبه می‌شود؟",
  "ماشین پرایدم دو سال در پارکینگ منزل خراب بود؛ آیا جریمه دیرکرد دارد؟",
  "شرایط خرید اقساطی بیمه شخص ثالث چیست؟",
  "در تصادف بدون کروکی و برخورد با جدول چه مدارکی برای دریافت خسارت لازم است؟",
];

function cleanDateNote(note: string | undefined): string {
  if (!note) return "";
  return note
    .replace(/\s*\|\s*[^|]*$/g, (m) => (/جدیدترین|بروزرسانی|مرجع/.test(m) ? m : ""))
    .trim();
}

export function PlaygroundTab({
  bundle,
  serviceUrl,
  liveReady,
  accessKey,
  defaultModel,
  onDisconnected,
}: {
  bundle: StudioBundle;
  serviceUrl: string;
  liveReady: boolean;
  accessKey: string;
  defaultModel: string;
  onDisconnected: () => void;
}) {
  const refDate = bundle.meta.generated_at_jalali || "1405/09/30";
  const refIso = bundle.meta.generated_at_iso || "2026-12-21";

  const [query, setQuery] = useState("");
  const [articleFilter, setArticleFilter] = useState("");
  const [selectedArticleTitle, setSelectedArticleTitle] = useState("");
  const [showArticlePicker, setShowArticlePicker] = useState(false);
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<AgentResponse | null>(null);

  const filteredArticles = useMemo(() => {
    const f = articleFilter.trim().toLowerCase();
    if (!f) return bundle.compact_articles.slice(0, 40);
    return bundle.compact_articles.filter((a) => a.title.toLowerCase().includes(f)).slice(0, 40);
  }, [bundle.compact_articles, articleFilter]);

  async function handleAsk(inputText?: string) {
    const q = (inputText ?? query).trim();
    if (!q) return;
    if (inputText) setQuery(inputText);
    setLoading(true);
    try {
      if (liveReady && serviceUrl) {
        const cleanBase = serviceUrl.trim().replace(/\/+$/, "");
        const headers = buildServiceHeaders(cleanBase, accessKey, { "Content-Type": "application/json" });
        const body: Record<string, unknown> = {
          query: q,
          article_title: selectedArticleTitle,
          reference_jalali: refDate,
          use_llm: true,
          retrieval_mode: "hybrid",
        };
        if (defaultModel) body.model = defaultModel;

        const res = await fetch(`${cleanBase}/api/v1/ask`, {
          method: "POST",
          headers,
          signal: AbortSignal.timeout(180000),
          body: JSON.stringify(body),
        });
        if (!res.ok) {
          setResponse(runBrowserAgent(q, bundle.compact_articles, refDate, refIso, selectedArticleTitle));
          return;
        }
        const data: AgentResponse = await res.json();
        setResponse(data);
      } else {
        setResponse(runBrowserAgent(q, bundle.compact_articles, refDate, refIso, selectedArticleTitle));
      }
    } catch {
      setResponse(runBrowserAgent(q, bundle.compact_articles, refDate, refIso, selectedArticleTitle));
      if (liveReady) onDisconnected();
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <section className="card-surface p-6 sm:p-8">
        <div className="mb-6 space-y-1.5">
          <h2 className="text-xl font-extrabold text-[#FFFFFF]">پرسش از مقالات بیمه</h2>
          <p className="text-sm text-[#A1A1AA]">
            سؤال خود را درباره قوانین، پوشش‌ها، جریمه دیرکرد یا خرید بیمه بنویسید تا پاسخ دقیق و مستند دریافت کنید.
          </p>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleAsk();
          }}
          className="space-y-4"
        >
          <textarea
            rows={3}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                void handleAsk();
              }
            }}
            placeholder="پرسش خود را اینجا بنویسید..."
            className="input-dark w-full resize-none px-4 py-3.5 text-sm leading-7"
          />

          <div className="flex flex-wrap items-center justify-between gap-3">
            <button
              type="button"
              onClick={() => setShowArticlePicker((v) => !v)}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#A1A1AA] transition hover:text-[#FACC15]"
            >
              <BookOpen className="h-3.5 w-3.5" />
              {selectedArticleTitle
                ? `مقاله انتخاب‌شده: ${selectedArticleTitle}`
                : "تمرکز روی یک مقاله مشخص (اختیاری)"}
            </button>

            <button
              type="submit"
              disabled={loading || !query.trim()}
              className="btn-primary min-w-[150px] px-6 py-3"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              {loading ? "در حال بررسی..." : "دریافت پاسخ"}
            </button>
          </div>

          {showArticlePicker && (
            <div className="card-muted space-y-2.5 p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[#F4F4F5]">انتخاب مقاله مرجع</span>
                {selectedArticleTitle && (
                  <button
                    type="button"
                    onClick={() => setSelectedArticleTitle("")}
                    className="inline-flex items-center gap-1 rounded-lg bg-[#2A2A32] px-2 py-1 text-[11px] font-semibold text-[#F4F4F5] hover:text-[#FACC15]"
                  >
                    <X className="h-3 w-3" />
                    حذف انتخاب
                  </button>
                )}
              </div>
              <div className="grid gap-2.5 sm:grid-cols-2">
                <input
                  value={articleFilter}
                  onChange={(e) => setArticleFilter(e.target.value)}
                  placeholder="جستجو در عنوان مقالات..."
                  className="input-dark px-3 py-2 text-xs"
                />
                <select
                  value={selectedArticleTitle}
                  onChange={(e) => setSelectedArticleTitle(e.target.value)}
                  className="input-dark px-3 py-2 text-xs"
                >
                  <option value="">همه مقالات</option>
                  {filteredArticles.map((a) => (
                    <option key={a.id} value={a.title}>
                      {a.title}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}
        </form>

        <div className="mt-6 border-t border-[#2A2A32] pt-5">
          <div className="mb-2.5 text-xs font-semibold text-[#A1A1AA]">پرسش‌های پیشنهادی</div>
          <div className="flex flex-wrap gap-2">
            {SAMPLE_QUESTIONS.map((sample) => (
              <button
                key={sample}
                type="button"
                onClick={() => void handleAsk(sample)}
                className="rounded-xl border border-[#2A2A32] bg-[#1D1D22] px-3.5 py-2 text-right text-xs text-[#F4F4F5] transition hover:border-[#FACC15]/50 hover:text-[#FACC15]"
              >
                {sample}
              </button>
            ))}
          </div>
        </div>
      </section>

      {loading && (
        <div className="card-surface flex items-center gap-3 p-6 text-sm text-[#F4F4F5]">
          <Loader2 className="h-5 w-5 shrink-0 animate-spin text-[#FACC15]" />
          در حال جستجو در مقالات و آماده‌سازی پاسخ...
        </div>
      )}

      {!loading && response && (
        <article className="panel-fade card-surface space-y-5 p-6 sm:p-8">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#2A2A32] pb-4">
            <h3 className="flex items-center gap-2 text-base font-extrabold text-[#FFFFFF]">
              <CheckCircle2 className="h-5 w-5 text-[#FACC15]" />
              پاسخ
            </h3>
            {response.effective_date_note_fa && (
              <span className="text-xs text-[#A1A1AA]">{cleanDateNote(response.effective_date_note_fa)}</span>
            )}
          </div>

          <SafeMarkdown content={response.answer_fa} />

          {response.needs_human_escalation && (
            <div className="status-warn flex items-start gap-2.5 rounded-xl p-4 text-xs leading-6">
              <PhoneCall className="mt-0.5 h-4 w-4 shrink-0" />
              <span>برای بررسی دقیق‌تر این موضوع، می‌توانید با پشتیبانی بیمه‌دات‌کام (۰۲۱-۴۳۷۲) تماس بگیرید.</span>
            </div>
          )}

          {response.sources && response.sources.length > 0 && (
            <div className="border-t border-[#2A2A32] pt-4">
              <div className="mb-2.5 text-xs font-bold text-[#A1A1AA]">منابع مرتبط</div>
              <ul className="space-y-2">
                {response.sources.map((src, idx) => (
                  <li key={`${src.url}-${idx}`}>
                    <a
                      href={src.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="flex items-center justify-between gap-3 rounded-xl border border-[#2A2A32] bg-[#1D1D22] px-4 py-3 text-xs font-medium text-[#F4F4F5] transition hover:border-[#FACC15]/50 hover:text-[#FACC15]"
                    >
                      <span>{src.title}</span>
                      <ArrowUpLeft className="h-4 w-4 shrink-0 text-[#A1A1AA]" />
                    </a>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {response.recommended_cta_url && response.recommended_cta_label_fa && (
            <div className="pt-1">
              <a
                href={response.recommended_cta_url}
                target="_blank"
                rel="noopener noreferrer"
                className="btn-primary inline-flex px-5 py-2.5 text-xs"
              >
                {response.recommended_cta_label_fa}
                <ArrowUpLeft className="h-4 w-4" />
              </a>
            </div>
          )}
        </article>
      )}
    </div>
  );
}
