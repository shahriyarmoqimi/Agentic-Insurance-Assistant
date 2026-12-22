import {
  ArrowLeft,
  Clock,
  FileSearch,
  Inbox,
  ScanLine,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RoleLens, StudioBundle } from "../types";
import { toFaDigits } from "../lib/persian";

export function OverviewTab({
  bundle,
  role,
  onNavigate,
}: {
  bundle: StudioBundle;
  role: RoleLens;
  onNavigate: (tab: string) => void;
}) {
  const stats = bundle.corpus_stats;
  const audit = bundle.audit_report;
  const evalRep = bundle.eval_report;
  const comp4b = bundle.comprehensive_bench?.models?.["qwen3.5:4b"];
  const comp9bNew = bundle.comprehensive_bench?.models?.["qwen3.5-9b"];
  const comp9b = comp9bNew ?? bundle.comprehensive_bench?.models?.["qwen3.5-9b-q4_k_m"];
  const primaryBench = evalRep.llm_benchmarks?.[bundle.meta.primary_model] ?? Object.values(evalRep.llm_benchmarks ?? {})[0];
  const headlineComp = comp9bNew ?? comp4b;
  const headlineAvgSec = headlineComp?.llm_avg_latency_sec ?? primaryBench?.llm_avg_latency_sec ?? 0;

  const versionChartData = [
    ...bundle.baselines.map((b) => ({
      name: b.version,
      llmSec: b.llm_avg_latency_sec,
      overallSec: b.overall_avg_latency_sec,
    })),
    ...(comp4b
      ? [
          {
            name: "v1.0 (4B)",
            llmSec: comp4b.llm_avg_latency_sec,
            overallSec: Number(
              (
                (comp4b.llm_avg_latency_sec * comp4b.llm_calls + (comp4b.fast_path_avg_ms / 1000) * comp4b.fast_path_calls) /
                Math.max(comp4b.evaluated, 1)
              ).toFixed(2),
            ),
          },
        ]
      : []),
    ...(comp9b
      ? [
          {
            name: comp9bNew ? "v1.1 (9B GPU)" : "v1.0 (9B)",
            llmSec: comp9b.llm_avg_latency_sec,
            overallSec: Number(
              (
                (comp9b.llm_avg_latency_sec * comp9b.llm_calls + (comp9b.fast_path_avg_ms / 1000) * comp9b.fast_path_calls) /
                Math.max(comp9b.evaluated, 1)
              ).toFixed(2),
            ),
          },
        ]
      : []),
  ];

  const sevData = [
    { name: "بحرانی", value: audit.severity_counts.critical ?? 0, color: "#dc2626" },
    { name: "مهم", value: audit.severity_counts.high ?? 0, color: "#d97706" },
    { name: "متوسط", value: audit.severity_counts.medium ?? 0, color: "#2563eb" },
  ];

  const roleHighlight: Record<RoleLens, string> = {
    overview: "نمای کامل پلتفرم بومی چندعاملی، ممیزی خودکار GEO و آزمایشگاه صدور-یار.",
    ceo: "تمرکز بر بازگشت سرمایه روی GPU مشترک، مقایسه شفاف با معیار ازکی (۳۵٪ ← ۹٪) و صفر وابستگی به API خارجی.",
    cto: "تمرکز بر معماری LangGraph + FastMCP، قرارداد Drop-in دات‌نت (.NET 8)، مهار Prompt Injection و بنچمارک واقعی RTX 5060 / 4050.",
    seo: "تمرکز بر کشف بدون هاردکد تناقض‌های عددی/زمانی در مقالات مجله، نمره AI Overviews / GEO و تولید /llms.txt.",
    ops: "تمرکز بر کاهش تماس تکراری با ابزار محاسبه دقیق جریمه، بسته ارجاع هوشمند پرونده جرحی و کنترل پیش‌صدور صدور-یار.",
  };

  const kpis = [
    {
      label: "مقالات عمومی پایش‌شده",
      value: toFaDigits(stats.substantive_articles ?? audit.substantive_articles),
      sub: `${toFaDigits(stats.total_articles ?? audit.total_articles_scanned)} کل (فیلتر ${toFaDigits(audit.branch_directory_articles)} دایرکتوری شعب)`,
      tone: "text-brand-700 dark:text-blue-400",
    },
    {
      label: "تناقض و خطای کشف‌شده (بدون هاردکد)",
      value: toFaDigits(audit.findings_count),
      sub: `${toFaDigits(audit.total_facts_extracted)} فکت ساختارمند استخراج‌شده`,
      tone: "text-rose-700 dark:text-rose-400",
    },
    {
      label: "قبولی تست تیم قرمز (Red-Team)",
      value: `${toFaDigits(evalRep.red_team_suite?.passed ?? 0)} / ${toFaDigits(evalRep.red_team_suite?.total ?? 12)}`,
      sub: "تزریق دستور، PII، OOD، جرحی و ریاضی دقیق",
      tone: "text-emerald-700 dark:text-emerald-400",
    },
    {
      label: headlineAvgSec > 0
        ? (comp9bNew ? "مدل فعال qwen3.5-9b (RTX 5060)" : "سریع‌ترین مدل (بنچمارک RTX 4050)")
        : "سرعت موتور محلی مرورگر",
      value: headlineAvgSec > 0 ? `${toFaDigits(headlineAvgSec)} ثانیه` : "زیر ۵ ms",
      sub: headlineAvgSec > 0
        ? (comp9bNew
            ? `9B: ${toFaDigits(comp9bNew.avg_score)}/۱۰۰ (۱۰۰٪ GPU) • صدور-یار: ۷/۷`
            : `4B: ۹۸.۲/۱۰۰ (۱۰۰٪ GPU) • 9B: ۹۹.۶/۱۰۰`)
        : "BM25 + PII + ماشین‌حساب قطعی (آماده اتصال Ollama)",
      tone: "text-indigo-700 dark:text-indigo-400",
    },
  ];

  const launchers = [
    { id: "sodouryar", title: "صدور-یار — آپلود و ممیزی کارت خودرو", desc: "آپلود دو طرف کارت خودرو، استخراج با VLM محلی روی GPU (پیش‌فرض gemma4:12b-it-qat)، پلاک ۴بخشی ایران، ۹ قاعده قطعی و مولد کارت مصنوعی.", icon: ScanLine },
    { id: "playground", title: "پرسش از مقالات + GPU زنده", desc: "هر سؤالی از مقالات بپرسید؛ پاک‌سازی PII، محاسبه دقیق و ردپای گراف LangGraph زنده اجرا می‌شود.", icon: Sparkles },
    { id: "timemachine", title: "سفر در زمان مقررات", desc: "اسلایدر تاریخ شمسی را از ۲۵ آذر تا ۱ دی و ۱۴۰۶ بکشید و تغییر زنده احکام را ببینید.", icon: Clock },
    { id: "auditor", title: "ممیزی خودکار + آزمایش پیش‌نویس", desc: "گراف تناقض مقالات مجله + تست زنده روی هر متن پیش‌نویس جدید.", icon: FileSearch },
    { id: "inbox", title: "کارتابل عملیات و HITL", desc: "پاسخ‌دهی به کامنت‌های واقعی، بسته ارجاع فوری و صف تأیید انسانی.", icon: Inbox },
    { id: "sidecar", title: "پکیج Sidecar (.NET / ۱۱ ابزار MCP)", desc: "قرارداد OpenAPI، کلاینت C# دات‌نت ۸، تونل HTTPS لینوکس/ویندوز و تحلیل ROI.", icon: ShieldCheck },
  ];

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-brand-100 bg-gradient-to-l from-brand-50 via-white to-teal-50/60 p-5 dark:border-slate-800 dark:from-slate-900 dark:via-slate-900 dark:to-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-extrabold text-slate-900 dark:text-white">
              زیرساخت بومی چندعاملی صنعت بیمه — آماده استقرار در کنار هسته{" "}
              <bdi dir="ltr" className="inline-block font-mono">.NET Core</bdi>
            </h2>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">{roleHighlight[role]}</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => onNavigate("sodouryar")} className="btn-primary">
              <ScanLine className="h-4 w-4" />
              آپلود کارت (صدور-یار)
            </button>
            <button type="button" onClick={() => onNavigate("playground")} className="btn-secondary">
              پرسش از مقالات
              <ArrowLeft className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map((k) => (
          <div key={k.label} className="card-surface p-5">
            <div className="text-xs font-medium text-slate-500 dark:text-slate-400">{k.label}</div>
            <div className={`mt-2 text-2xl font-extrabold ${k.tone}`}>{k.value}</div>
            <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">{k.sub}</div>
          </div>
        ))}
      </div>

      {/* Charts */}
      <div className="grid gap-5 lg:grid-cols-5">
        <div className="card-surface p-5 lg:col-span-3">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            مقایسه صادقانه زمان پاسخ (جداسازی LLM واقعی از گیت سریع ۰ میلی‌ثانیه‌ای)
          </h3>
          <p className="mb-4 mt-1 text-xs text-slate-500">
            در نسخه‌های قبلی میانگین کلی با احتساب ارجاع‌های ۰ ثانیه‌ای گزارش می‌شد؛ این نمودار هر دو شاخص را شفاف تفکیک می‌کند.
          </p>
          <div className="h-64 w-full" dir="ltr">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={versionChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.25)" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis unit="s" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} formatter={(value) => <span dir="rtl" className="mr-1 inline-block">{value}</span>} />
                <Bar dataKey="llmSec" name="میانگین واقعی LLM (ثانیه)" fill="#1e40af" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="overallSec" name="میانگین کل با گیت سریع (ثانیه)" fill="#0f766e" radius={[6, 6, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card-surface p-5 lg:col-span-2">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">توزیع شدت تناقض‌های واقعی کشف‌شده</h3>
          <p className="mb-4 mt-1 text-xs text-slate-500">ممیزی خودکار Fact-Graph بدون هیچ شناسه پست هاردکدشده</p>
          <div className="h-64 w-full" dir="ltr">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={sevData} layout="vertical" margin={{ top: 8, right: 20, left: 10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.25)" />
                <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={60} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="value" name="تعداد یافته" radius={[0, 6, 6, 0]} isAnimationActive={false}>
                  {sevData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Quick launchers */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {launchers.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onNavigate(item.id)}
              className="card-surface group flex flex-col items-start gap-2 p-5 text-right transition hover:-translate-y-0.5 hover:border-brand-500/50 hover:shadow-md"
            >
              <div className="rounded-xl bg-brand-50 p-2.5 text-brand-700 transition group-hover:bg-brand-700 group-hover:text-white dark:bg-slate-800 dark:text-blue-400">
                <Icon className="h-5 w-5" />
              </div>
              <div className="text-sm font-bold text-slate-900 dark:text-white">{item.title}</div>
              <p className="text-xs leading-6 text-slate-600 dark:text-slate-400">{item.desc}</p>
            </button>
          );
        })}
      </div>
    </div>
  );
}
