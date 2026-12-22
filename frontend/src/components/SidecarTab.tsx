import { Copy, Cpu, Lock, Server, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { copyToClipboard, toFaDigits } from "../lib/persian";

const DOTNET_SNIPPET = `// ASP.NET Core Program.cs — Drop-in Sidecar (< 2 person-days integration)
builder.Services.AddHttpClient<BimehAiSidecarClient>(client =>
{
    client.BaseAddress = new Uri(builder.Configuration["AiSidecar:BaseUrl"]!);
    client.Timeout = TimeSpan.FromSeconds(45);
});

// Usage inside a controller or CQRS handler:
var verdict = await sidecar.AskAdvisorAsync(new AgentAskRequest(
    Query: userComment,
    RetrievalMode: "hybrid",
    UseLlm: true
));`;

const COMPOSE_SNIPPET = `# Air-gapped Sovereign Stack (Zero external API keys)
docker compose up -d
# Services:
#   - qdrant :6333  (bimeh_mag_hybrid + temporal_fact_graph)
#   - api    :8000  (FastAPI + OpenAPI 3.1 + LangGraph + Sodor-Yar v2)
#   - mcp    stdio  (FastMCP Server — 11 typed bimeh.* tools)

# Share this laptop's GPU over HTTPS (Cloudflare Tunnel):
# Linux/macOS:
./scripts/start_public_tunnel.sh --demo-key "code"
# Windows:
.\\scripts\\start_public_tunnel.ps1 -DemoKey "code"`;

const MCP_TOOLS = [
  ["bimeh.calc_delay_penalty", "محاسبه دقیق جریمه دیرکرد با سقف ۳۶۵ روز و وضعیت زنده بخشودگی"],
  ["bimeh.verify_amnesty_window", "بررسی تاریخ شمسی طرح‌های فعال یا منقضی‌شده"],
  ["bimeh.calc_installment_plan", "محاسبه جدول اقساط ماهانه و پیش‌پرداخت"],
  ["bimeh.search_mag_hybrid", "جستجوی ترکیبی BM25 + Dense E5 روی راهنماهای عمومی"],
  ["bimeh.audit_article_draft", "ممیزی زنده پیش‌نویس جدید برای کشف تناقض و نمره GEO"],
  ["bimeh.redact_iranian_pii", "ماسک‌سازی کد ملی (Mod-11)، موبایل، پلاک، شبا و ایمیل"],
  ["bimeh.validate_jsonld", "اعتبارسنجی قطعی اسکیمای FAQPage و مهار نشت پرامپت"],
  ["bimeh.sodour_yar_validate_card", "کنترل منطقی فیلدهای کارت خودرو پیش از ارسال به میز صدور فناوران"],
  ["bimeh.sodour_yar_health", "بررسی سلامت صدور-یار و دسترسی به مدل بینایی محلی (پیش‌فرض gemma4:12b-it-qat) روی Ollama"],
  ["bimeh.sodour_yar_extract_card", "استخراج مستقیم پلاک ۴بخشی و مشخصات از روی/پشت کارت خودرو با VLM محلی"],
  ["bimeh.sodour_yar_audit_pre_issuance", "ممیزی کامل ۹ قاعده‌ای تصاویر روی/پشت کارت خودرو در برابر فرم اظهارشده متقاضی"],
];

export function SidecarTab({ onToast }: { onToast: (msg: string) => void }) {
  const [conservative60, setConservative60] = useState(false);
  const factor = conservative60 ? 0.6 : 1.0;

  const scenarios = [
    {
      name: "مشاور مجله + GEO (مجزا روی GPU 48GB)",
      buildM: 400,
      annualValueM: Math.round(672 * factor),
      paybackMo: conservative60 ? 25.6 : 4.5,
      note: "به‌تنهایی حساس به هزینه ثابت A6000 در سناریوی بدبینانه",
      warn: conservative60,
    },
    {
      name: "صدور-یار مستقل (میز صدور ۳۰۰ فقره روزانه)",
      buildM: 550,
      annualValueM: Math.round(1322 * factor),
      paybackMo: conservative60 ? 12.1 : 3.5,
      note: "کاهش خطا و بازکاری دستی صدور",
      warn: false,
    },
    {
      name: "پلاس-یار (دستیار MCP بازاریابان)",
      buildM: 550,
      annualValueM: Math.round(1380 * factor),
      paybackMo: conservative60 ? 12.9 : 3.4,
      note: "کاهش تأخیر پاسخگویی تیکت‌های شبکه فروش",
      warn: false,
    },
    {
      name: "وصول-یار (ریسک اقساط و وصول مطالبات)",
      buildM: 500,
      annualValueM: Math.round(2003 * factor),
      paybackMo: conservative60 ? 5.7 : 2.4,
      note: "بالاترین بازگشت سرمایه سریع تک‌ماژول",
      warn: false,
    },
    {
      name: "بسته اشتراکی روی یک RTX A6000 (هم‌میزبانی)",
      buildM: 1050,
      annualValueM: Math.round(4473 * factor),
      paybackMo: conservative60 ? 5.6 : 2.3,
      note: "پیشنهاد اقتصادی بهینه: بهره‌برداری کامل از یک سرور بومی",
      warn: false,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Architecture & Firewall */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="card-surface p-5">
          <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
            <Server className="h-4 w-4 text-brand-700 dark:text-blue-400" />
            معماری Sidecar بدون تغییر در هسته{" "}
            <bdi dir="ltr" className="inline-block font-mono">.NET Core / Next.js</bdi>
          </h3>
          <div className="mt-3 rounded-xl bg-slate-950 p-3">
            <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
              <span>integrations/dotnet/BimehAiSidecarClient.cs</span>
              <button
                type="button"
                onClick={async () => {
                  if (await copyToClipboard(DOTNET_SNIPPET)) onToast("کد دات‌نت ۸ کپی شد.");
                }}
                className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-0.5 text-slate-100"
              >
                <Copy className="h-3 w-3" /> کپی
              </button>
            </div>
            <pre className="ltr-box overflow-auto text-[11px] leading-5 text-sky-300">{DOTNET_SNIPPET}</pre>
          </div>
          <div className="mt-3 rounded-xl bg-slate-950 p-3">
            <pre className="ltr-box overflow-x-auto whitespace-pre-wrap break-words text-[11px] leading-5 text-emerald-300">{COMPOSE_SNIPPET}</pre>
          </div>
        </div>

        <div className="card-surface p-5">
          <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
            <ShieldCheck className="h-4 w-4 text-emerald-700" />
            سرور واقعی FastMCP (۱۱ ابزار تایپ‌شده)
          </h3>
          <div className="mt-3 space-y-2">
            {MCP_TOOLS.map(([name, desc]) => (
              <div key={name} className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs dark:border-slate-800 dark:bg-slate-950">
                <div className="ltr-box font-mono font-bold text-brand-700 dark:text-blue-400">{name}</div>
                <div className="mt-0.5 text-slate-600 dark:text-slate-300">{desc}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Portable GPU Tiers + Conservative TCO Stress Test */}
      <div className="card-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
              <Cpu className="h-4 w-4 text-indigo-600" />
              ماتریس شفاف اقتصاد استقرار بومی (هم‌راستا با مدل مالی آذر ۱۴۰۵)
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              ارقام برآوردی سناریوی پایه و آزمون فشار ۶۰٪ تحقق ارزش روی سرور GPU بومی هستند (بدون وابستگی به ارز/API خارجی).
            </p>
          </div>
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2 text-xs font-bold text-amber-900 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
            <input
              type="checkbox"
              checked={conservative60}
              onChange={(e) => setConservative60(e.target.checked)}
              className="accent-amber-600"
            />
            تست فشار بدبینانه (تحقق ۶۰٪ ارزش)
          </label>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-right text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950">
              <tr>
                <th className="p-3">ماژول / بسته استقرار</th>
                <th className="p-3">برآورد ساخت (میلیون تومان)</th>
                <th className="p-3">ارزش سال اول (میلیون تومان)</th>
                <th className="p-3">دوره بازگشت سرمایه</th>
                <th className="p-3">یادداشت تصمیم‌گیری</th>
              </tr>
            </thead>
            <tbody>
              {scenarios.map((s) => (
                <tr key={s.name} className="border-b border-slate-100 dark:border-slate-800">
                  <td className="p-3 font-bold">{s.name}</td>
                  <td className="p-3">{toFaDigits(s.buildM.toLocaleString("en-US"))}</td>
                  <td className="p-3 font-bold text-emerald-700 dark:text-emerald-400">
                    {toFaDigits(s.annualValueM.toLocaleString("en-US"))}
                  </td>
                  <td className="p-3">
                    <span
                      className={`rounded-full px-2.5 py-0.5 font-bold ${
                        s.warn
                          ? "bg-rose-100 text-rose-800 dark:bg-rose-950/60 dark:text-rose-300"
                          : "bg-emerald-50 text-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300"
                      }`}
                    >
                      {toFaDigits(s.paybackMo)} ماه
                    </span>
                  </td>
                  <td className="p-3 text-slate-600 dark:text-slate-300">{s.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Conflict of Interest Legal Firewall */}
      <div className="rounded-2xl border border-emerald-200 bg-emerald-50/60 p-5 dark:border-emerald-900 dark:bg-emerald-950/30">
        <h3 className="flex items-center gap-2 text-sm font-bold text-emerald-900 dark:text-emerald-200">
          <Lock className="h-4 w-4" />
          فایروال محرمانگی و شفافیت تعارض منافع (Entity-Scoped Clean-Room)
        </h3>
        <div className="mt-3 grid gap-3 text-xs sm:grid-cols-3">
          <div className="rounded-xl bg-white p-3 dark:bg-slate-900">
            <div className="font-bold text-emerald-700">ناحیه سبز (ارائه‌شده در همین پلتفرم)</div>
            <p className="mt-1 leading-6 text-slate-600 dark:text-slate-300">اتوماسیون سئو/GEO و مشاور مجله، صدور-یار (OCR و منتقد منطقی پیش از صدور) و مسیر وصول-یار / پلاس-یار.</p>
          </div>
          <div className="rounded-xl bg-white p-3 dark:bg-slate-900">
            <div className="font-bold text-amber-700">ناحیه زرد (مشروط به قرارداد مجزا)</div>
            <p className="mt-1 leading-6 text-slate-600 dark:text-slate-300">پایلوت بازدید آنلاین بدنه صرفاً با مجوز محدود به شخصیت حقوقی و محیط ایزوله.</p>
          </div>
          <div className="rounded-xl bg-white p-3 dark:bg-slate-900">
            <div className="font-bold text-rose-700">ناحیه قرمز (کاملاً خارج از محدوده)</div>
            <p className="mt-1 leading-6 text-slate-600 dark:text-slate-300">هیچ ماژول قیمت‌گذاری خودروی کارکرده، برآورد هزینه تعمیرات یا بازارچه تعمیرگاه در این مخزن وجود ندارد.</p>
          </div>
        </div>
      </div>
    </div>
  );
}
