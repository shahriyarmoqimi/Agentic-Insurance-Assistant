import { ChevronDown, ChevronUp, Loader2, MessageSquareText, ScanLine, Server, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { PlaygroundTab } from "./components/PlaygroundTab";
import { SodourYarTab } from "./components/SodourYarTab";
import type { StudioBundle } from "./types";

type ActiveSection = "articles" | "sodouryar";
type ConnStatus = { kind: "ok" | "warn" | "error"; text: string } | null;

const DEFAULT_BASE_URL = "http://127.0.0.1:8000";

function isAllowedServiceUrl(raw: string): boolean {
  try {
    const u = new URL(raw);
    if (u.protocol === "https:") return true;
    return u.protocol === "http:" && (u.hostname === "127.0.0.1" || u.hostname === "localhost");
  } catch {
    return false;
  }
}

export default function App() {
  const [bundle, setBundle] = useState<StudioBundle | null>(null);
  const [loadError, setLoadError] = useState("");
  const [section, setSection] = useState<ActiveSection>("articles");
  const [toast, setToast] = useState("");

  // Silent backend connectivity state (preserves ?api=... and ?demo_key=... / ?key=... links)
  const [serviceUrl, setServiceUrl] = useState(() => {
    try {
      return sessionStorage.getItem("bimeh_service_url") || DEFAULT_BASE_URL;
    } catch {
      return DEFAULT_BASE_URL;
    }
  });
  const [accessKey, setAccessKey] = useState(() => {
    try {
      return sessionStorage.getItem("bimeh_access_key") || "";
    } catch {
      return "";
    }
  });
  const [serviceOnline, setServiceOnline] = useState(false);
  const [liveModelReady, setLiveModelReady] = useState(false);
  const [visionReady, setVisionReady] = useState(false);
  const [defaultModel, setDefaultModel] = useState("");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [draftUrl, setDraftUrl] = useState(serviceUrl);
  const [draftKey, setDraftKey] = useState(accessKey);
  const [checkingConn, setCheckingConn] = useState(false);
  const [connStatus, setConnStatus] = useState<ConnStatus>(null);

  useEffect(() => {
    document.documentElement.classList.add("dark");
  }, []);

  useEffect(() => {
    fetch("./data/studio_bundle.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: StudioBundle) => setBundle(data))
      .catch(() => setLoadError("بارگذاری اطلاعات با خطا مواجه شد. لطفاً صفحه را دوباره بارگذاری کنید."));
  }, []);

  function persistServiceUrl(val: string) {
    setServiceUrl(val);
    try {
      if (val) sessionStorage.setItem("bimeh_service_url", val);
      else sessionStorage.removeItem("bimeh_service_url");
    } catch {
      // ignore storage restrictions
    }
  }

  function persistAccessKey(val: string) {
    setAccessKey(val);
    try {
      if (val) sessionStorage.setItem("bimeh_access_key", val);
      else sessionStorage.removeItem("bimeh_access_key");
    } catch {
      // ignore storage restrictions
    }
  }

  async function probeService(urlInput: string, keyInput: string, manual = false) {
    const clean = urlInput.trim().replace(/\/$/, "");
    const cleanKey = keyInput.trim();
    if (!isAllowedServiceUrl(clean)) {
      if (manual) {
        setConnStatus({ kind: "error", text: "فقط آدرس HTTPS یا localhost مجاز است." });
      }
      return;
    }

    if (manual) {
      setCheckingConn(true);
      setConnStatus(null);
      persistServiceUrl(clean);
      persistAccessKey(cleanKey);
    }

    try {
      const headers: Record<string, string> = {};
      if (cleanKey) headers["X-Demo-Key"] = cleanKey;
      const res = await fetch(`${clean}/api/v1/health`, {
        headers,
        signal: AbortSignal.timeout(15000),
      });
      if (!res.ok) throw new Error(String(res.status));
      const data = await res.json();
      const needKey = Boolean(data.auth_required);
      const validKey = data.key_valid !== false;

      setServiceOnline(true);
      persistServiceUrl(clean);
      setDraftUrl(clean);
      if (needKey && !validKey) {
        setLiveModelReady(false);
        setVisionReady(false);
        setConnStatus({ kind: "warn", text: "رمز دسترسی نامعتبر است یا وارد نشده." });
        return;
      }
      const modelOk = Boolean(data.ollama_connected);
      const visionOk = Boolean(data.ollama_connected && data.vision_available);
      setLiveModelReady(modelOk);
      setVisionReady(visionOk);
      if (typeof data.default_model === "string" && data.default_model) {
        setDefaultModel(data.default_model);
      }
      if (modelOk) {
        setConnStatus({
          kind: "ok",
          text: visionOk ? "اتصال برقرار است؛ سرور آماده پاسخ‌گویی و بررسی کارت است." : "اتصال برقرار است؛ سرور آماده پاسخ‌گویی است.",
        });
      } else {
        setConnStatus({ kind: "warn", text: "سرور در دسترس است اما موتور پردازش پاسخ نداد." });
      }
    } catch {
      setServiceOnline(false);
      setLiveModelReady(false);
      setVisionReady(false);
      if (manual) {
        setConnStatus({ kind: "error", text: "اتصال برقرار نشد. آدرس سرور و رمز دسترسی را بررسی کنید." });
      }
    } finally {
      if (manual) setCheckingConn(false);
    }
  }

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const qApi = (params.get("api") || "").trim();
    const qKey = (params.get("demo_key") || params.get("key") || "").trim();
    const initialKey = qKey || accessKey;

    if (qKey) {
      persistAccessKey(qKey);
      setDraftKey(qKey);
      params.delete("demo_key");
      params.delete("key");
      const nextSearch = params.toString();
      const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
      window.history.replaceState(null, "", nextUrl);
    }

    if (qApi && isAllowedServiceUrl(qApi)) {
      const cleanApi = qApi.replace(/\/$/, "");
      persistServiceUrl(cleanApi);
      setDraftUrl(cleanApi);
      void probeService(cleanApi, initialKey);
      return;
    }

    fetch("./runtime_config.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((cfg: { public_api_url?: string } | null) => {
        const cfgUrl = (cfg?.public_api_url || "").trim();
        if (cfgUrl && isAllowedServiceUrl(cfgUrl)) {
          const cleanCfg = cfgUrl.replace(/\/$/, "");
          persistServiceUrl(cleanCfg);
          setDraftUrl(cleanCfg);
          void probeService(cleanCfg, initialKey);
        } else if (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") {
          void probeService(serviceUrl, initialKey);
        }
      })
      .catch(() => {
        // Offline standalone mode
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function notify(msg: string) {
    setToast(msg);
    window.setTimeout(() => setToast(""), 3200);
  }

  function handleDisconnected() {
    setServiceOnline(false);
    setLiveModelReady(false);
    setVisionReady(false);
  }

  if (loadError) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#09090B] p-6 text-center text-sm text-[#F87171]">
        {loadError}
      </div>
    );
  }

  if (!bundle) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 bg-[#09090B] p-6 text-sm text-[#A1A1AA]">
        <div className="h-8 w-8 animate-spin rounded-full border-2 border-[#FACC15] border-t-transparent" />
        در حال بارگذاری...
      </div>
    );
  }

  const isReady = serviceOnline && liveModelReady;
  const dotClass = isReady
    ? "bg-[#34D399] shadow-[0_0_8px_rgba(52,211,153,0.7)]"
    : serviceOnline
      ? "bg-[#FACC15]"
      : "bg-[#F59E0B]/70";

  return (
    <div className="flex min-h-screen flex-col bg-[#09090B] text-[#F4F4F5]">
      <header className="sticky top-0 z-30 border-b border-[#2A2A32] bg-[#09090B]/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-4 md:flex-row md:items-center md:justify-between sm:px-6">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#FACC15] text-[#09090B]">
                <ShieldCheck className="h-5 w-5" strokeWidth={2.3} />
              </div>
              <h1 className="text-base font-extrabold tracking-tight text-[#FFFFFF] sm:text-lg">
                دستیار هوشمند مشاوره و صدور بیمه
              </h1>
            </div>

            <button
              type="button"
              aria-expanded={drawerOpen}
              aria-controls="gpu-connection-drawer"
              onClick={() => setDrawerOpen((v) => !v)}
              className={`inline-flex shrink-0 items-center gap-2 rounded-xl border px-3 py-2 text-xs font-bold transition md:hidden ${
                drawerOpen
                  ? "border-[#FACC15]/60 bg-[#1D1D22] text-[#FACC15]"
                  : "border-[#2A2A32] bg-[#141417] text-[#F4F4F5] hover:border-[#FACC15]/45 hover:text-[#FACC15]"
              }`}
            >
              <span className={`h-2 w-2 rounded-full ${dotClass}`} aria-hidden="true" />
              <Server className="h-3.5 w-3.5 shrink-0" />
              <span>اتصال GPU</span>
              {drawerOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              aria-expanded={drawerOpen}
              aria-controls="gpu-connection-drawer"
              onClick={() => setDrawerOpen((v) => !v)}
              className={`hidden shrink-0 items-center gap-2 rounded-xl border px-3.5 py-2.5 text-xs font-bold transition md:inline-flex ${
                drawerOpen
                  ? "border-[#FACC15]/60 bg-[#1D1D22] text-[#FACC15]"
                  : "border-[#2A2A32] bg-[#141417] text-[#F4F4F5] hover:border-[#FACC15]/45 hover:text-[#FACC15]"
              }`}
            >
              <span className={`h-2 w-2 rounded-full ${dotClass}`} aria-hidden="true" />
              <Server className="h-3.5 w-3.5 shrink-0" />
              <span>اتصال سرور GPU</span>
              {drawerOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>

            <nav
              role="tablist"
              aria-label="بخش‌های اصلی"
              className="grid flex-1 grid-cols-2 gap-1 rounded-2xl border border-[#2A2A32] bg-[#141417] p-1 md:inline-flex md:flex-none"
            >
              <button
                type="button"
                role="tab"
                aria-selected={section === "articles"}
                onClick={() => setSection("articles")}
                className={`inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-xl px-4 py-2.5 text-sm font-bold transition sm:px-5 ${
                  section === "articles"
                    ? "bg-[#FACC15] text-[#09090B]"
                    : "text-[#A1A1AA] hover:bg-[#1D1D22] hover:text-[#F4F4F5]"
                }`}
              >
                <MessageSquareText className="h-4 w-4 shrink-0" />
                پرسش از مقالات
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={section === "sodouryar"}
                onClick={() => setSection("sodouryar")}
                className={`inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-xl px-4 py-2.5 text-sm font-bold transition sm:px-5 ${
                  section === "sodouryar"
                    ? "bg-[#FACC15] text-[#09090B]"
                    : "text-[#A1A1AA] hover:bg-[#1D1D22] hover:text-[#F4F4F5]"
                }`}
              >
                <ScanLine className="h-4 w-4 shrink-0" />
                صدور-یار
              </button>
            </nav>
          </div>
        </div>

        {drawerOpen && (
          <div id="gpu-connection-drawer" className="panel-fade border-t border-[#2A2A32] bg-[#141417]">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void probeService(draftUrl, draftKey, true);
              }}
              className="mx-auto max-w-6xl space-y-2.5 px-4 py-3.5 sm:px-6"
            >
              <div className="flex flex-col gap-2.5 md:flex-row md:items-end">
                <div className="flex-1 space-y-1">
                  <label htmlFor="server-url-input" className="block text-xs font-semibold text-[#F4F4F5]">
                    آدرس سرور (localhost یا تونل HTTPS):
                  </label>
                  <input
                    id="server-url-input"
                    type="text"
                    dir="ltr"
                    value={draftUrl}
                    onChange={(e) => setDraftUrl(e.target.value)}
                    placeholder="http://127.0.0.1:8000"
                    className="input-dark w-full px-3.5 py-2 text-left font-mono text-xs"
                  />
                </div>

                <div className="space-y-1 md:w-56">
                  <label htmlFor="server-key-input" className="sr-only">
                    رمز دسترسی (اختیاری)
                  </label>
                  <input
                    id="server-key-input"
                    type="password"
                    dir="ltr"
                    value={draftKey}
                    onChange={(e) => setDraftKey(e.target.value)}
                    placeholder="رمز دسترسی (اختیاری)"
                    autoComplete="off"
                    className="input-dark w-full px-3.5 py-2 text-left text-xs"
                  />
                </div>

                <button
                  type="submit"
                  disabled={checkingConn || !draftUrl.trim()}
                  className="btn-primary shrink-0 px-5 py-2 text-xs"
                >
                  {checkingConn && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  بررسی اتصال
                </button>
              </div>

              {connStatus && (
                <div
                  role="status"
                  className={`text-xs font-medium ${
                    connStatus.kind === "ok"
                      ? "text-[#34D399]"
                      : connStatus.kind === "warn"
                        ? "text-[#FACC15]"
                        : "text-[#F87171]"
                  }`}
                >
                  {connStatus.text}
                </div>
              )}
            </form>
          </div>
        )}
      </header>

      <main key={section} className="panel-fade mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6">
        {section === "articles" ? (
          <PlaygroundTab
            bundle={bundle}
            serviceUrl={serviceUrl}
            liveReady={liveModelReady}
            accessKey={accessKey}
            defaultModel={defaultModel}
            onDisconnected={handleDisconnected}
          />
        ) : (
          <SodourYarTab
            bundle={bundle}
            serviceUrl={serviceUrl}
            serviceOnline={serviceOnline}
            visionReady={visionReady}
            accessKey={accessKey}
            onDisconnected={handleDisconnected}
            onToast={notify}
          />
        )}
      </main>

      <footer className="border-t border-[#2A2A32] bg-[#09090B]">
        <div className="mx-auto flex max-w-6xl items-center justify-center gap-2.5 px-4 py-5 text-xs text-[#A1A1AA] sm:px-6">
          <span className="inline-flex h-6 items-center justify-center rounded-md bg-[#FACC15] px-1.5 text-[10px] font-extrabold tracking-tight text-[#09090B]">
            NHB
          </span>
          <span>طراحی و توسعه توسط NHB</span>
        </div>
      </footer>

      {toast && (
        <div
          role="status"
          className="fixed bottom-5 left-5 z-50 max-w-sm rounded-xl border border-[#FACC15]/40 bg-[#1D1D22] px-4 py-2.5 text-xs font-semibold text-[#F4F4F5] shadow-xl"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
