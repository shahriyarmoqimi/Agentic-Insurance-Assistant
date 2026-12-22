import { MessageSquareText, ScanLine, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { PlaygroundTab } from "./components/PlaygroundTab";
import { SodourYarTab } from "./components/SodourYarTab";
import type { StudioBundle } from "./types";

type ActiveSection = "articles" | "sodouryar";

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

  async function probeService(urlInput: string, keyInput: string) {
    const clean = urlInput.trim().replace(/\/$/, "");
    if (!isAllowedServiceUrl(clean)) return;
    try {
      const headers: Record<string, string> = {};
      if (keyInput.trim()) headers["X-Demo-Key"] = keyInput.trim();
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
      if (needKey && !validKey) {
        setLiveModelReady(false);
        setVisionReady(false);
        return;
      }
      setLiveModelReady(Boolean(data.ollama_connected));
      setVisionReady(Boolean(data.ollama_connected && data.vision_available));
      if (typeof data.default_model === "string" && data.default_model) {
        setDefaultModel(data.default_model);
      }
    } catch {
      setServiceOnline(false);
      setLiveModelReady(false);
      setVisionReady(false);
    }
  }

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const qApi = (params.get("api") || "").trim();
    const qKey = (params.get("demo_key") || params.get("key") || "").trim();
    const initialKey = qKey || accessKey;

    if (qKey) {
      persistAccessKey(qKey);
      params.delete("demo_key");
      params.delete("key");
      const nextSearch = params.toString();
      const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
      window.history.replaceState(null, "", nextUrl);
    }

    if (qApi && isAllowedServiceUrl(qApi)) {
      persistServiceUrl(qApi.replace(/\/$/, ""));
      void probeService(qApi, initialKey);
      return;
    }

    fetch("./runtime_config.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((cfg: { public_api_url?: string } | null) => {
        const cfgUrl = (cfg?.public_api_url || "").trim();
        if (cfgUrl && isAllowedServiceUrl(cfgUrl)) {
          persistServiceUrl(cfgUrl.replace(/\/$/, ""));
          void probeService(cfgUrl, initialKey);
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

  return (
    <div className="min-h-screen bg-[#09090B] text-[#F4F4F5]">
      <header className="sticky top-0 z-30 border-b border-[#2A2A32] bg-[#09090B]/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#FACC15] text-[#09090B]">
              <ShieldCheck className="h-5 w-5" strokeWidth={2.3} />
            </div>
            <h1 className="text-base font-extrabold tracking-tight text-[#FFFFFF] sm:text-lg">
              دستیار هوشمند مشاوره و صدور بیمه
            </h1>
          </div>

          <nav
            role="tablist"
            aria-label="بخش‌های اصلی"
            className="grid grid-cols-2 gap-1 rounded-2xl border border-[#2A2A32] bg-[#141417] p-1 sm:inline-flex"
          >
            <button
              type="button"
              role="tab"
              aria-selected={section === "articles"}
              onClick={() => setSection("articles")}
              className={`inline-flex items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-sm font-bold transition ${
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
              className={`inline-flex items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-sm font-bold transition ${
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
      </header>

      <main key={section} className="panel-fade mx-auto max-w-6xl px-4 py-8 sm:px-6">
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
