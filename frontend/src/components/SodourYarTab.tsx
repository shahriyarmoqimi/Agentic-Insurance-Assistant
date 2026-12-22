import {
  AlertOctagon,
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  Download,
  ImagePlus,
  Loader2,
  ScanLine,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  evaluatePreIssuanceClient,
  normalizePlateClient,
  renderSyntheticCardPairCanvasBlobs,
} from "../lib/browserEngine";
import { toEnDigits, toFaDigits } from "../lib/persian";
import type {
  ExtractedVehicleCard,
  PlateParts,
  SodorYarAuditResponse,
  SodorYarExtractResponse,
  SodorYarGoldenCase,
  StudioBundle,
} from "../types";

const PLATE_LETTERS = ["ب", "ت", "ج", "د", "س", "ص", "ط", "ع", "ق", "ک", "ل", "م", "ن", "و", "ه", "ی", "الف"];
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const UPLOAD_MAX_DIMENSION = 1280;
const UPLOAD_TARGET_BYTES = 350 * 1024;
const UPLOAD_TIMEOUT_MS = 180_000;

function canvasToJpegBlob(canvas: HTMLCanvasElement, quality: number): Promise<Blob | null> {
  return new Promise((resolve) => {
    canvas.toBlob((blob) => resolve(blob), "image/jpeg", quality);
  });
}

function loadImageElement(file: Blob): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("image_decode_failed"));
    };
    img.src = url;
  });
}

async function compressCardImageForUpload(file: File): Promise<File> {
  try {
    let source: CanvasImageSource;
    let srcW = 0;
    let srcH = 0;
    let bitmap: ImageBitmap | null = null;

    if (typeof createImageBitmap === "function") {
      try {
        bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      } catch {
        bitmap = await createImageBitmap(file);
      }
      source = bitmap;
      srcW = bitmap.width;
      srcH = bitmap.height;
    } else {
      const img = await loadImageElement(file);
      source = img;
      srcW = img.naturalWidth || img.width;
      srcH = img.naturalHeight || img.height;
    }

    try {
      if (!srcW || !srcH) return file;
      const maxSide = Math.max(srcW, srcH);
      const scale = maxSide > UPLOAD_MAX_DIMENSION ? UPLOAD_MAX_DIMENSION / maxSide : 1;
      const dstW = Math.max(1, Math.round(srcW * scale));
      const dstH = Math.max(1, Math.round(srcH * scale));

      const canvas = document.createElement("canvas");
      canvas.width = dstW;
      canvas.height = dstH;
      const ctx = canvas.getContext("2d");
      if (!ctx) return file;

      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(0, 0, dstW, dstH);
      ctx.drawImage(source, 0, 0, dstW, dstH);

      let blob = await canvasToJpegBlob(canvas, 0.85);
      if (blob && blob.size > UPLOAD_TARGET_BYTES) {
        const smaller = await canvasToJpegBlob(canvas, 0.72);
        if (smaller && smaller.size < blob.size) blob = smaller;
      }
      if (!blob) return file;

      // Keep already-compact, within-bounds JPEGs untouched to avoid needless re-compression.
      if (file.type === "image/jpeg" && maxSide <= UPLOAD_MAX_DIMENSION && blob.size >= file.size) {
        return file;
      }

      const stem = file.name.replace(/\.[^.]+$/, "") || "card";
      return new File([blob], `${stem}.jpg`, { type: "image/jpeg", lastModified: file.lastModified });
    } finally {
      bitmap?.close();
    }
  } catch {
    return file;
  }
}

async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timer);
  }
}

function formatHttpError(status: number, data: unknown, fallback: string): string {
  if (status === 413) {
    return "حجم تصویر بیش از حد مجاز تونل یا سرور است. لطفاً تصویر با حجم کمتر انتخاب کنید.";
  }
  if (status === 401) {
    return "رمز دسترسی نامعتبر یا وارد نشده است. آن را در بخش «اتصال سرور GPU» بررسی کنید.";
  }
  if (status === 504) {
    return "زمان پاسخ سرور به پایان رسید. لطفاً چند لحظه بعد دوباره تلاش کنید.";
  }
  if (status === 429) {
    return "تعداد درخواست‌ها در دقیقه بیش از حد مجاز است؛ لطفاً چند ثانیه صبر کنید.";
  }
  if (data && typeof data === "object" && "detail" in data) {
    const detail = (data as { detail?: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) return detail.trim();
    if (Array.isArray(detail) && detail.length > 0) {
      const msgs = detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            const loc = Array.isArray((item as { loc?: unknown[] }).loc)
              ? (item as { loc: unknown[] }).loc.slice(1).join(".")
              : "";
            const msg = String((item as { msg: unknown }).msg || "");
            return loc ? `${loc}: ${msg}` : msg;
          }
          return "";
        })
        .filter(Boolean);
      if (msgs.length > 0) return `خطای اعتبارسنجی ورودی: ${msgs.join(" | ")}`;
    }
  }
  if (status === 502 || status === 503) {
    return "سرویس خواندن تصویر موقتاً در دسترس نیست؛ لطفاً اتصال سرور را بررسی کنید.";
  }
  return fallback;
}

function classifyUploadError(err: unknown): { message: string; disconnected: boolean } {
  if (err instanceof DOMException && (err.name === "AbortError" || err.name === "TimeoutError")) {
    return {
      message: "زمان پاسخ سرور به پایان رسید؛ لطفاً دوباره تلاش کنید.",
      disconnected: false,
    };
  }
  if (err instanceof Error) {
    if (err.name === "AbortError" || err.name === "TimeoutError") {
      return {
        message: "زمان پاسخ سرور به پایان رسید؛ لطفاً دوباره تلاش کنید.",
        disconnected: false,
      };
    }
    const raw = err.message || "";
    if (/Failed to fetch|NetworkError|Load failed/i.test(raw)) {
      return {
        message: "ارتباط با سرور یا تونل برقرار نشد. وضعیت سرور، آدرس تونل و حجم تصاویر را بررسی کنید.",
        disconnected: true,
      };
    }
    if (raw) {
      return { message: raw, disconnected: false };
    }
  }
  return { message: "خطا در ارتباط با سرویس.", disconnected: false };
}

const FA_TO_EN_USAGE: Record<string, string> = {
  "شخصی": "personal",
  "تاکسی": "taxi",
  "عمومی": "public",
  "باری": "cargo",
  "کشاورزی": "agricultural",
  "دولتی": "government",
};

const FA_TO_EN_TYPE: Record<string, string> = {
  "سواری-هاچ بک": "sedan",
  "هاچ بک": "sedan",
  "سواری": "sedan",
  "تاکسی": "sedan",
  "وانت": "pickup",
  "کامیون": "truck",
  "اتوبوس": "bus",
  "موتورسیکلت": "motorcycle",
};

const EN_TYPE_LABEL_FA: Record<string, string> = {
  sedan: "سواری",
  pickup: "وانت",
  truck: "کامیون",
  bus: "اتوبوس",
  minibus: "مینی‌بوس",
  motorcycle: "موتورسیکلت",
};

const SEVERITY_LABEL_FA: Record<string, { label: string; cls: string }> = {
  CRITICAL: { label: "مغایرت جدی", cls: "status-error" },
  HIGH: { label: "نیازمند توجه", cls: "status-warn" },
  MEDIUM: { label: "نیاز به بررسی", cls: "status-warn" },
  LOW: { label: "یادآوری", cls: "border border-[#2A2A32] bg-[#1D1D22] text-[#A1A1AA]" },
};

function inferUsageFromPlateLetter(letter: string | null | undefined): string {
  if (letter === "ت") return "taxi";
  if (letter === "ع") return "public";
  if (letter === "ک") return "agricultural";
  if (letter === "الف") return "government";
  return "personal";
}

function base64ToJpegBlob(b64: string): Blob {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: "image/jpeg" });
}

function cleanCardLabel(val: string | number | null | undefined): string {
  if (val === null || val === undefined || val === "") return "—";
  const s = String(val);
  return EN_TYPE_LABEL_FA[s] || s;
}

const SAMPLE_PRESETS: Record<
  string,
  {
    label: string;
    plate: [string, string, string, string];
    vehicle_type: string;
    system: string;
    tip: string;
    color: string;
    model_year: number;
    capacity: string;
    fuel: string;
    vin: string;
    engine_number: string;
    chassis_number: string;
    cabin_number: string;
    serial_number: string;
    heavy_blur_front: boolean;
    heavy_blur_back: boolean;
  }
> = {
  clean: {
    label: "هاچ‌بک عادی",
    plate: ["12", "ب", "345", "66"],
    vehicle_type: "سواری-هاچ بک",
    system: "پژو",
    tip: "206TU3",
    color: "سفید روغنی",
    model_year: 1401,
    capacity: "جمعا ۵ نفر",
    fuel: "بنزین",
    vin: "NAAP03EE4HJ505980",
    engine_number: "165A0135456",
    chassis_number: "NAAP03EE4HJ505980",
    cabin_number: "-",
    serial_number: "61069180246",
    heavy_blur_front: false,
    heavy_blur_back: false,
  },
  taxi: {
    label: "تاکسی (زرد)",
    plate: ["44", "ت", "210", "11"],
    vehicle_type: "سواری",
    system: "ایران خودرو",
    tip: "SAMAND SOREN",
    color: "زرد",
    model_year: 1400,
    capacity: "جمعا ۵ نفر",
    fuel: "دوگانه سوز",
    vin: "NAZ91123456789034",
    engine_number: "14800112233",
    chassis_number: "NAZ91123456789034",
    cabin_number: "-",
    serial_number: "61069180247",
    heavy_blur_front: false,
    heavy_blur_back: false,
  },
  public: {
    label: "پلاک عمومی",
    plate: ["22", "ع", "555", "77"],
    vehicle_type: "سواری",
    system: "ایران خودرو",
    tip: "405GLX",
    color: "نقره‌ای",
    model_year: 1399,
    capacity: "جمعا ۵ نفر",
    fuel: "بنزین",
    vin: "NAZ77123456789056",
    engine_number: "11900445566",
    chassis_number: "NAZ77123456789056",
    cabin_number: "-",
    serial_number: "61069180248",
    heavy_blur_front: false,
    heavy_blur_back: false,
  },
  mismatch: {
    label: "مغایرت شناسه و شاسی",
    plate: ["75", "ج", "894", "77"],
    vehicle_type: "سواری-هاچ بک",
    system: "پژو",
    tip: "206TU3",
    color: "سفید روغنی",
    model_year: 1396,
    capacity: "جمعا ۵ نفر",
    fuel: "بنزین",
    vin: "NAAP03EE4HJ505980",
    engine_number: "165A0135456",
    chassis_number: "NAS99999999999999",
    cabin_number: "-",
    serial_number: "61069180253",
    heavy_blur_front: false,
    heavy_blur_back: false,
  },
  blur: {
    label: "تصویر تار",
    plate: ["63", "س", "901", "33"],
    vehicle_type: "سواری",
    system: "سایپا",
    tip: "QUICK R",
    color: "سفید",
    model_year: 1402,
    capacity: "جمعا ۵ نفر",
    fuel: "بنزین",
    vin: "NAS33123456789022",
    engine_number: "14020332211",
    chassis_number: "NAS33123456789022",
    cabin_number: "-",
    serial_number: "61069180252",
    heavy_blur_front: true,
    heavy_blur_back: true,
  },
};

function plateSurfaceClass(letter: string | null | undefined) {
  if (letter && ["ت", "ع", "ک"].includes(letter)) {
    return "bg-[#FACC15] text-[#09090B]";
  }
  if (letter === "الف") {
    return "bg-[#B91C1C] text-[#FFFFFF]";
  }
  return "bg-[#F4F4F5] text-[#09090B]";
}

function PlateDisplay({ plate }: { plate: PlateParts }) {
  const hasAny = Boolean(plate.two_digits || plate.letter || plate.three_digits || plate.iran_code);
  if (!hasAny) {
    return (
      <div className="rounded-xl border border-dashed border-[#2A2A32] bg-[#1D1D22] px-4 py-3 text-center text-xs text-[#A1A1AA]">
        پلاک قابل خواندن نیست
      </div>
    );
  }
  return (
    <div
      dir="ltr"
      className={`mx-auto grid h-14 w-full max-w-[330px] grid-cols-[40px_1fr_1fr_1.3fr_76px] items-stretch overflow-hidden rounded-xl border-2 border-[#09090B] ring-1 ring-[#2A2A32] ${plateSurfaceClass(plate.letter)}`}
    >
      <div className="flex flex-col items-center justify-end bg-[#1441A5] pb-1.5 text-[9px] font-extrabold leading-tight text-[#FFFFFF]">
        <span>I.R.</span>
        <span>IRAN</span>
      </div>
      <div className="grid place-items-center text-lg font-extrabold">{plate.two_digits ? toFaDigits(plate.two_digits) : "—"}</div>
      <div className="grid place-items-center text-lg font-extrabold" dir="rtl">
        {plate.letter || "—"}
      </div>
      <div className="grid place-items-center text-lg font-extrabold">{plate.three_digits ? toFaDigits(plate.three_digits) : "—"}</div>
      <div className="flex flex-col items-center justify-center border-l-2 border-[#09090B]/80 px-1">
        <span className="text-[9px] font-bold leading-none" dir="rtl">
          ایران
        </span>
        <span className="text-base font-extrabold leading-tight">{plate.iran_code ? toFaDigits(plate.iran_code) : "—"}</span>
      </div>
    </div>
  );
}

function PlateInput({
  value,
  onChange,
}: {
  value: PlateParts;
  onChange: (next: PlateParts) => void;
}) {
  const isRed = value.letter === "الف";
  const fg = isRed ? "#FFFFFF" : "#09090B";
  const transparentControl = { backgroundColor: "transparent", color: fg, borderColor: "transparent" };

  return (
    <div
      dir="ltr"
      className={`grid h-14 w-full grid-cols-[40px_1fr_1fr_1.3fr_78px] items-stretch overflow-hidden rounded-xl border-2 border-[#09090B] ring-1 ring-[#2A2A32] focus-within:ring-2 focus-within:ring-[#FACC15] ${plateSurfaceClass(value.letter)}`}
    >
      <div className="flex flex-col items-center justify-end bg-[#1441A5] pb-1.5 text-[9px] font-extrabold leading-tight text-[#FFFFFF]">
        <span>I.R.</span>
        <span>IRAN</span>
      </div>
      <input
        aria-label="دو رقم چپ پلاک"
        maxLength={2}
        value={value.two_digits ?? ""}
        onChange={(e) => onChange({ ...value, two_digits: toEnDigits(e.target.value).replace(/\D/g, "") })}
        placeholder="12"
        style={transparentControl}
        className="min-w-0 text-center text-lg font-extrabold outline-none placeholder:opacity-45"
      />
      <select
        aria-label="حرف پلاک"
        value={value.letter ?? "ب"}
        onChange={(e) => onChange({ ...value, letter: e.target.value })}
        style={transparentControl}
        className="min-w-0 cursor-pointer text-center text-base font-extrabold outline-none"
      >
        {PLATE_LETTERS.map((l) => (
          <option key={l} value={l} style={{ backgroundColor: "#1D1D22", color: "#F4F4F5" }}>
            {l}
          </option>
        ))}
      </select>
      <input
        aria-label="سه رقم وسط پلاک"
        maxLength={3}
        value={value.three_digits ?? ""}
        onChange={(e) => onChange({ ...value, three_digits: toEnDigits(e.target.value).replace(/\D/g, "") })}
        placeholder="345"
        style={transparentControl}
        className="min-w-0 text-center text-lg font-extrabold outline-none placeholder:opacity-45"
      />
      <div className="flex flex-col items-center justify-center border-l-2 border-[#09090B]/80 px-1">
        <span className="text-[9px] font-bold leading-none" dir="rtl">
          ایران
        </span>
        <input
          aria-label="کد ایران پلاک"
          maxLength={2}
          value={value.iran_code ?? ""}
          onChange={(e) => onChange({ ...value, iran_code: toEnDigits(e.target.value).replace(/\D/g, "") })}
          placeholder="66"
          style={transparentControl}
          className="h-6 w-full min-w-0 text-center text-base font-extrabold outline-none placeholder:opacity-45"
        />
      </div>
    </div>
  );
}

function CardSpecsGrid({ card }: { card: ExtractedVehicleCard }) {
  const fields: Array<[string, string, boolean]> = [
    ["نوع خودرو", cleanCardLabel(card.vehicle_type), false],
    ["سیستم", card.system || "—", false],
    ["تیپ", card.tip || "—", true],
    ["مدل (سال ساخت)", card.model_year !== null && card.model_year !== undefined ? toFaDigits(card.model_year) : "—", false],
    ["ظرفیت", card.capacity || "—", false],
    ["سوخت", card.fuel || "—", false],
    ["رنگ", card.color || "—", false],
    [
      "خوانایی تصاویر",
      `رو: ${card.front_readable ? "خوانا" : "ناخوانا"} | پشت: ${card.back_readable ? "خوانا" : "ناخوانا"}`,
      false,
    ],
    ["شناسه خودرو (روی کارت)", card.vin || "—", true],
    ["شماره شاسی (پشت کارت)", card.chassis_number || "—", true],
    ["شماره موتور", card.engine_number || "—", true],
    ["شماره اتاق", card.cabin_number || "—", true],
    ["شماره مسلسل", card.serial_number || "—", true],
  ];

  return (
    <div className="space-y-4">
      <PlateDisplay plate={card.plate} />
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
        {fields.map(([lbl, val, isCode], idx) => (
          <div
            key={lbl}
            className={`rounded-xl border border-[#2A2A32] bg-[#1D1D22] px-3 py-2.5 ${
              idx === fields.length - 1 ? "col-span-2 sm:col-span-3" : ""
            }`}
          >
            <div className="text-[11px] font-medium text-[#A1A1AA]">{lbl}</div>
            <div
              className={`mt-1 break-words text-xs font-bold text-[#F4F4F5] ${
                isCode ? "ltr-box font-mono text-[11px] text-[#FACC15]" : ""
              }`}
            >
              {val}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function ImageDropzone({
  label,
  previewUrl,
  filename,
  fileSizeKb,
  onFile,
  onClear,
}: {
  label: string;
  previewUrl: string | null;
  filename: string;
  fileSizeKb: number;
  onFile: (f: File) => void;
  onClear: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);

  return (
    <div className="space-y-2">
      <div className="text-xs font-bold text-[#F4F4F5]">{label}</div>
      <div
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          const f = e.dataTransfer.files?.[0];
          if (f) onFile(f);
        }}
        className={`flex min-h-[156px] cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed p-3 text-center transition ${
          drag
            ? "border-[#FACC15] bg-[#FACC15]/10"
            : "border-[#2A2A32] bg-[#1D1D22] hover:border-[#FACC15]/60"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onFile(f);
            e.target.value = "";
          }}
        />
        {previewUrl ? (
          <img
            src={previewUrl}
            alt={label}
            className="max-h-40 w-full rounded-lg object-contain"
          />
        ) : (
          <div className="flex flex-col items-center gap-2 text-xs text-[#A1A1AA]">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-[#141417] text-[#FACC15] ring-1 ring-[#2A2A32]">
              <ImagePlus className="h-5 w-5" />
            </div>
            <strong className="text-[#F4F4F5]">انتخاب یا کشیدن تصویر</strong>
            <span className="text-[11px]">حداکثر ۱۰ مگابایت</span>
          </div>
        )}
      </div>
      {previewUrl && (
        <div className="flex items-center justify-between gap-2 text-[11px] text-[#A1A1AA]">
          {/^CASE_\d+_/i.test(filename) ? (
            <span className="truncate font-medium text-[#F4F4F5]">
              نمونه آماده ({toFaDigits(fileSizeKb.toFixed(0))} کیلوبایت)
            </span>
          ) : (
            <span className="ltr-box truncate font-mono">
              {filename} ({fileSizeKb.toFixed(0)} KB)
            </span>
          )}
          <button
            type="button"
            onClick={onClear}
            className="inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-[#F87171] transition hover:bg-[#EF4444]/15"
          >
            <Trash2 className="h-3 w-3" />
            حذف
          </button>
        </div>
      )}
    </div>
  );
}

export function SodourYarTab({
  bundle,
  serviceUrl,
  serviceOnline,
  visionReady,
  accessKey,
  onDisconnected,
  onToast,
}: {
  bundle: StudioBundle;
  serviceUrl: string;
  serviceOnline: boolean;
  visionReady: boolean;
  accessKey: string;
  onDisconnected: () => void;
  onToast: (msg: string) => void;
}) {
  const [subTab, setSubTab] = useState<"audit" | "extract" | "generator">("audit");
  const sampleCases: SodorYarGoldenCase[] = bundle.sodour_yar_golden_cases ?? [];
  const currentJalaliYear = Number(toEnDigits(bundle.meta.generated_at_jalali || "1405/09/30").split("/")[0]) || 1405;
  const cleanBaseUrl = serviceUrl.trim().replace(/\/+$/, "");

  // Dual upload state (Audit)
  const [auditFrontFile, setAuditFrontFile] = useState<File | null>(null);
  const [auditBackFile, setAuditBackFile] = useState<File | null>(null);
  const [auditFrontPreview, setAuditFrontPreview] = useState<string | null>(null);
  const [auditBackPreview, setAuditBackPreview] = useState<string | null>(null);
  const [auditSampleMeta, setAuditSampleMeta] = useState<SodorYarGoldenCase | null>(null);
  const [auditCardOverride, setAuditCardOverride] = useState<ExtractedVehicleCard | null>(null);

  // Dual upload state (Extract)
  const [extractFrontFile, setExtractFrontFile] = useState<File | null>(null);
  const [extractBackFile, setExtractBackFile] = useState<File | null>(null);
  const [extractFrontPreview, setExtractFrontPreview] = useState<string | null>(null);
  const [extractBackPreview, setExtractBackPreview] = useState<string | null>(null);
  const [extractSampleMeta, setExtractSampleMeta] = useState<SodorYarGoldenCase | null>(null);

  // ObjectURL lifecycle management
  useEffect(() => {
    if (!auditFrontFile) {
      setAuditFrontPreview(null);
      return;
    }
    const u = URL.createObjectURL(auditFrontFile);
    setAuditFrontPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [auditFrontFile]);

  useEffect(() => {
    if (!auditBackFile) {
      setAuditBackPreview(null);
      return;
    }
    const u = URL.createObjectURL(auditBackFile);
    setAuditBackPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [auditBackFile]);

  useEffect(() => {
    if (!extractFrontFile) {
      setExtractFrontPreview(null);
      return;
    }
    const u = URL.createObjectURL(extractFrontFile);
    setExtractFrontPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [extractFrontFile]);

  useEffect(() => {
    if (!extractBackFile) {
      setExtractBackPreview(null);
      return;
    }
    const u = URL.createObjectURL(extractBackFile);
    setExtractBackPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [extractBackFile]);

  function validateUploadFile(file: File): boolean {
    if (!file.type.startsWith("image/")) {
      onToast("لطفاً فقط فایل تصویر انتخاب کنید.");
      return false;
    }
    if (file.size === 0 || file.size > MAX_UPLOAD_BYTES) {
      onToast("حجم تصویر باید حداکثر ۱۰ مگابایت باشد.");
      return false;
    }
    return true;
  }

  // Declared policy form
  const [dPlate, setDPlate] = useState<PlateParts>({
    two_digits: "12",
    letter: "ب",
    three_digits: "345",
    iran_code: "66",
  });
  const [dType, setDType] = useState("sedan");
  const [dUsage, setDUsage] = useState("personal");
  const [dYear, setDYear] = useState(1401);
  const [dDiscYears, setDDiscYears] = useState(3);
  const [dDiscPct, setDDiscPct] = useState(15);
  const [dTransfer, setDTransfer] = useState(false);

  const [auditLoading, setAuditLoading] = useState(false);
  const [auditError, setAuditError] = useState("");
  const [auditResult, setAuditResult] = useState<SodorYarAuditResponse | null>(null);

  const [extractLoading, setExtractLoading] = useState(false);
  const [extractError, setExtractError] = useState("");
  const [extractResult, setExtractResult] = useState<SodorYarExtractResponse | null>(null);

  // Sample card generator state
  const [gPlate, setGPlate] = useState<PlateParts>({
    two_digits: "12",
    letter: "ب",
    three_digits: "345",
    iran_code: "66",
  });
  const [gType, setGType] = useState("سواری-هاچ بک");
  const [gSystem, setGSystem] = useState("پژو");
  const [gTip, setGTip] = useState("206TU3");
  const [gColor, setGColor] = useState("سفید روغنی");
  const [gYear, setGYear] = useState(1401);
  const [gCapacity, setGCapacity] = useState("جمعا ۵ نفر");
  const [gFuel, setGFuel] = useState("بنزین");
  const [gCabin, setGCabin] = useState("-");
  const [gSerial, setGSerial] = useState("61069180246");
  const [gVin, setGVin] = useState("NAAP03EE4HJ505980");
  const [gEngine, setGEngine] = useState("165A0135456");
  const [gChassis, setGChassis] = useState("NAAP03EE4HJ505980");
  const [gBlurFront, setGBlurFront] = useState(false);
  const [gBlurBack, setGBlurBack] = useState(false);
  const [genLoading, setGenLoading] = useState(false);
  const [genError, setGenError] = useState("");
  const [genFrontBlob, setGenFrontBlob] = useState<Blob | null>(null);
  const [genBackBlob, setGenBackBlob] = useState<Blob | null>(null);
  const [genFrontPreview, setGenFrontPreview] = useState<string | null>(null);
  const [genBackPreview, setGenBackPreview] = useState<string | null>(null);

  useEffect(() => {
    if (!genFrontBlob) {
      setGenFrontPreview(null);
      return;
    }
    const u = URL.createObjectURL(genFrontBlob);
    setGenFrontPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [genFrontBlob]);

  useEffect(() => {
    if (!genBackBlob) {
      setGenBackPreview(null);
      return;
    }
    const u = URL.createObjectURL(genBackBlob);
    setGenBackPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [genBackBlob]);

  async function loadSampleCase(sample: SodorYarGoldenCase, target: "audit" | "extract") {
    try {
      const [fResp, bResp] = await Promise.all([fetch(sample.front_image_url), fetch(sample.back_image_url)]);
      if (!fResp.ok || !bResp.ok) throw new Error("fetch_failed");
      const [fBlob, bBlob] = await Promise.all([fResp.blob(), bResp.blob()]);
      const frontFile = new File([fBlob], sample.front_filename || "front.jpg", { type: "image/jpeg" });
      const backFile = new File([bBlob], sample.back_filename || "back.jpg", { type: "image/jpeg" });
      if (target === "audit") {
        setAuditFrontFile(frontFile);
        setAuditBackFile(backFile);
        setAuditSampleMeta(sample);
        setAuditCardOverride(null);
        setAuditResult(null);
        setAuditError("");
        setDPlate({ ...sample.declared_form.declared_plate });
        setDType(FA_TO_EN_TYPE[sample.declared_form.declared_vehicle_type] || sample.declared_form.declared_vehicle_type);
        setDUsage(FA_TO_EN_USAGE[sample.declared_form.declared_usage] || sample.declared_form.declared_usage);
        setDYear(sample.declared_form.declared_model_year);
        setDDiscYears(sample.declared_form.declared_discount_years);
        setDDiscPct(sample.declared_form.declared_discount_percent);
        setDTransfer(Boolean(sample.declared_form.has_previous_policy_transfer));
      } else {
        setExtractFrontFile(frontFile);
        setExtractBackFile(backFile);
        setExtractSampleMeta(sample);
        setExtractResult(null);
        setExtractError("");
      }
      onToast("نمونه آماده بارگذاری شد.");
    } catch {
      onToast("بارگذاری تصویر نمونه ناموفق بود.");
    }
  }

  function buildSampleCardData(sample: SodorYarGoldenCase): ExtractedVehicleCard {
    const gt = sample.ground_truth_card;
    const isBlur = sample.case_id === "CASE_07_BLURRY_CARD";
    return {
      is_readable: !isBlur,
      front_readable: !isBlur,
      back_readable: !isBlur,
      plate: isBlur ? { two_digits: null, letter: null, three_digits: null, iran_code: null } : gt.plate,
      vin: isBlur ? null : gt.vin,
      vehicle_type: isBlur ? null : gt.vehicle_type,
      system: isBlur ? null : gt.system,
      tip: isBlur ? null : gt.tip,
      model_year: isBlur ? null : gt.model_year,
      capacity: isBlur ? null : gt.capacity,
      fuel: isBlur ? null : gt.fuel,
      color: isBlur ? null : gt.color,
      engine_number: isBlur ? null : gt.engine_number,
      chassis_number: isBlur ? null : gt.chassis_number,
      cabin_number: isBlur ? null : gt.cabin_number,
      serial_number: isBlur ? null : gt.serial_number,
    };
  }

  async function handleExtract() {
    if (!extractFrontFile || !extractBackFile) return;
    setExtractError("");
    setExtractLoading(true);
    try {
      if (visionReady && cleanBaseUrl) {
        const [frontUpload, backUpload] = await Promise.all([
          compressCardImageForUpload(extractFrontFile),
          compressCardImageForUpload(extractBackFile),
        ]);
        const fd = new FormData();
        fd.append("front_image", frontUpload);
        fd.append("back_image", backUpload);
        const headers: Record<string, string> = {};
        if (accessKey.trim()) headers["X-Demo-Key"] = accessKey.trim();
        const res = await fetchWithTimeout(
          `${cleanBaseUrl}/api/v1/sodour-yar/extract`,
          { method: "POST", headers, body: fd },
          UPLOAD_TIMEOUT_MS,
        );
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(formatHttpError(res.status, data, "استخراج مشخصات کارت انجام نشد."));
        }
        setExtractResult(data as SodorYarExtractResponse);
      } else if (extractSampleMeta) {
        setExtractResult({
          extracted_card: buildSampleCardData(extractSampleMeta),
          timing: { preprocess_ms: 0, vlm_ms: 0, rules_ms: 0, total_ms: 0 },
        });
      } else {
        setExtractError("در حال حاضر سرویس خواندن تصویر در دسترس نیست. می‌توانید از نمونه‌های آماده استفاده کنید یا بعداً دوباره تلاش نمایید.");
      }
    } catch (err) {
      const { message, disconnected } = classifyUploadError(err);
      setExtractError(message);
      if (disconnected) onDisconnected();
    } finally {
      setExtractLoading(false);
    }
  }

  async function handleAudit(e: React.FormEvent) {
    e.preventDefault();
    if (!auditFrontFile || !auditBackFile) {
      setAuditError("لطفاً هر دو تصویر روی کارت و پشت کارت خودرو را انتخاب کنید.");
      return;
    }
    setAuditError("");
    setAuditLoading(true);
    try {
      if (visionReady && cleanBaseUrl) {
        const [frontUpload, backUpload] = await Promise.all([
          compressCardImageForUpload(auditFrontFile),
          compressCardImageForUpload(auditBackFile),
        ]);
        const fd = new FormData();
        fd.append("front_image", frontUpload);
        fd.append("back_image", backUpload);
        fd.append("declared_plate_two_digits", toEnDigits(dPlate.two_digits ?? "").trim());
        fd.append("declared_plate_letter", dPlate.letter ?? "ب");
        fd.append("declared_plate_three_digits", toEnDigits(dPlate.three_digits ?? "").trim());
        fd.append("declared_plate_iran_code", toEnDigits(dPlate.iran_code ?? "").trim());
        fd.append("declared_vehicle_type", dType);
        fd.append("declared_usage", dUsage);
        fd.append("declared_model_year", String(dYear));
        fd.append("declared_discount_years", String(dDiscYears));
        fd.append("declared_discount_percent", String(dDiscPct));
        fd.append("has_previous_policy_transfer", dTransfer ? "true" : "false");

        const headers: Record<string, string> = {};
        if (accessKey.trim()) headers["X-Demo-Key"] = accessKey.trim();

        const res = await fetchWithTimeout(
          `${cleanBaseUrl}/api/v1/sodour-yar/audit`,
          { method: "POST", headers, body: fd },
          UPLOAD_TIMEOUT_MS,
        );
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(formatHttpError(res.status, data, "بررسی کارت خودرو ناموفق بود."));
        }
        setAuditResult(data as SodorYarAuditResponse);
      } else if (auditCardOverride || auditSampleMeta) {
        const cardData = auditCardOverride ?? buildSampleCardData(auditSampleMeta!);
        const res = evaluatePreIssuanceClient(
          cardData,
          {
            declared_plate: dPlate,
            declared_usage: dUsage,
            declared_vehicle_type: dType,
            declared_model_year: dYear,
            declared_discount_years: dDiscYears,
            declared_discount_percent: dDiscPct,
            has_previous_policy_transfer: dTransfer,
          },
          currentJalaliYear,
        );
        setAuditResult(res);
      } else {
        setAuditError("در حال حاضر سرویس بررسی تصویر در دسترس نیست. می‌توانید از نمونه‌های آماده یا ساخت کارت نمونه استفاده کنید.");
      }
    } catch (err) {
      const { message, disconnected } = classifyUploadError(err);
      setAuditError(message);
      if (disconnected) onDisconnected();
    } finally {
      setAuditLoading(false);
    }
  }

  function applyPreset(key: string) {
    const p = SAMPLE_PRESETS[key];
    if (!p) return;
    setGPlate({ two_digits: p.plate[0], letter: p.plate[1], three_digits: p.plate[2], iran_code: p.plate[3] });
    setGType(p.vehicle_type);
    setGSystem(p.system);
    setGTip(p.tip);
    setGColor(p.color);
    setGYear(p.model_year);
    setGCapacity(p.capacity);
    setGFuel(p.fuel);
    setGCabin(p.cabin_number);
    setGSerial(p.serial_number);
    setGVin(p.vin);
    setGEngine(p.engine_number);
    setGChassis(p.chassis_number);
    setGBlurFront(p.heavy_blur_front);
    setGBlurBack(p.heavy_blur_back);
  }

  async function handleGenerate(e: React.FormEvent) {
    e.preventDefault();
    setGenError("");
    const norm = normalizePlateClient(gPlate);
    if (!norm.two_digits || !norm.letter || !norm.three_digits || !norm.iran_code) {
      setGenError("شماره پلاک باید کامل باشد (۲ رقم چپ، حرف فارسی، ۳ رقم وسط و ۲ رقم کد ایران).");
      return;
    }
    setGenLoading(true);
    try {
      const payload = {
        plate: norm,
        vehicle_type: gType,
        system: gSystem.trim(),
        tip: gTip.trim(),
        model_year: gYear,
        capacity: gCapacity.trim(),
        fuel: gFuel.trim(),
        color: gColor.trim(),
        vin: gVin.trim(),
        engine_number: gEngine.trim(),
        chassis_number: gChassis.trim(),
        cabin_number: gCabin.trim(),
        serial_number: gSerial.trim(),
        heavy_blur_front: gBlurFront,
        heavy_blur_back: gBlurBack,
      };
      if (serviceOnline && cleanBaseUrl) {
        const res = await fetchWithTimeout(
          `${cleanBaseUrl}/api/v1/sodour-yar/generate-card`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          },
          UPLOAD_TIMEOUT_MS,
        );
        if (!res.ok) {
          throw new Error("ساخت کارت نمونه ناموفق بود.");
        }
        const data = (await res.json()) as { front_image_base64: string; back_image_base64: string };
        setGenFrontBlob(base64ToJpegBlob(data.front_image_base64));
        setGenBackBlob(base64ToJpegBlob(data.back_image_base64));
      } else {
        const { front, back } = await renderSyntheticCardPairCanvasBlobs(payload);
        setGenFrontBlob(front);
        setGenBackBlob(back);
      }
      onToast("تصاویر روی کارت و پشت کارت آماده شد.");
    } catch {
      setGenError("ساخت تصاویر کارت با خطا مواجه شد.");
    } finally {
      setGenLoading(false);
    }
  }

  function sendGeneratedTo(target: "extract" | "audit") {
    if (!genFrontBlob || !genBackBlob) return;
    const base = `card_${toEnDigits(gPlate.two_digits || "00")}_${toEnDigits(gPlate.three_digits || "000")}`;
    const frontFile = new File([genFrontBlob], `${base}_front.jpg`, { type: "image/jpeg" });
    const backFile = new File([genBackBlob], `${base}_back.jpg`, { type: "image/jpeg" });
    if (target === "extract") {
      setExtractFrontFile(frontFile);
      setExtractBackFile(backFile);
      setExtractSampleMeta(null);
      setExtractResult(null);
      setExtractError("");
      setSubTab("extract");
    } else {
      const normPlate = normalizePlateClient(gPlate);
      setAuditFrontFile(frontFile);
      setAuditBackFile(backFile);
      setAuditSampleMeta(null);
      setAuditCardOverride({
        is_readable: !gBlurFront && !gBlurBack,
        front_readable: !gBlurFront,
        back_readable: !gBlurBack,
        plate: gBlurFront ? { two_digits: null, letter: null, three_digits: null, iran_code: null } : normPlate,
        vin: gBlurFront ? null : gVin.trim().toUpperCase(),
        vehicle_type: gBlurBack ? null : gType,
        system: gBlurBack ? null : gSystem.trim(),
        tip: gBlurBack ? null : gTip.trim(),
        model_year: gBlurBack ? null : gYear,
        capacity: gBlurBack ? null : gCapacity.trim(),
        fuel: gBlurBack ? null : gFuel.trim(),
        color: gBlurBack ? null : gColor.trim(),
        engine_number: gBlurBack ? null : gEngine.trim(),
        chassis_number: gBlurBack ? null : gChassis.trim().toUpperCase(),
        cabin_number: gBlurBack ? null : gCabin.trim(),
        serial_number: gBlurBack ? null : gSerial.trim(),
      });
      setAuditResult(null);
      setAuditError("");
      setDPlate({ ...gPlate });
      setDType(FA_TO_EN_TYPE[gType] || "sedan");
      setDUsage(inferUsageFromPlateLetter(normPlate.letter));
      setDYear(gYear);
      setSubTab("audit");
    }
  }

  function sendExtractedToAudit() {
    if (!extractFrontFile || !extractBackFile || !extractResult) return;
    setAuditFrontFile(extractFrontFile);
    setAuditBackFile(extractBackFile);
    setAuditSampleMeta(extractSampleMeta);
    setAuditCardOverride(extractResult.extracted_card);
    const c = extractResult.extracted_card;
    if (c.plate.two_digits || c.plate.three_digits) {
      setDPlate({
        two_digits: c.plate.two_digits ?? "12",
        letter: c.plate.letter ?? "ب",
        three_digits: c.plate.three_digits ?? "345",
        iran_code: c.plate.iran_code ?? "66",
      });
      setDUsage(inferUsageFromPlateLetter(c.plate.letter));
    }
    if (c.vehicle_type) setDType(FA_TO_EN_TYPE[c.vehicle_type] || c.vehicle_type);
    if (c.model_year) setDYear(c.model_year);
    setAuditResult(null);
    setSubTab("audit");
  }

  const verdictInfo = (v: string) => {
    if (v === "PASS") {
      return {
        cls: "status-pass",
        title: "تایید",
        desc: "اطلاعات روی کارت و پشت کارت با مشخصات واردشده مطابقت کامل دارد.",
        Icon: CheckCircle2,
      };
    }
    if (v === "FLAG_FOR_REVIEW") {
      return {
        cls: "status-warn",
        title: "نیاز به بررسی کارشناس",
        desc: "برخی موارد یا کیفیت تصویر نیاز به بررسی دقیق‌تر توسط کارشناس دارد.",
        Icon: AlertTriangle,
      };
    }
    return {
      cls: "status-error",
      title: "رد",
      desc: "یک یا چند مغایرت مهم میان تصاویر کارت و اطلاعات واردشده شناسایی شد.",
      Icon: AlertOctagon,
    };
  };

  return (
    <div className="space-y-6">
      {/* Clean section header & 3-pill sub-navigation */}
      <section className="card-surface p-6">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="space-y-1">
            <h2 className="flex items-center gap-2 text-xl font-extrabold text-[#FFFFFF]">
              <ScanLine className="h-5 w-5 text-[#FACC15]" />
              صدور-یار
            </h2>
            <p className="text-sm text-[#A1A1AA]">
              تصاویر روی کارت و پشت کارت خودرو را بارگذاری کنید تا مشخصات استخراج و پیش از صدور بیمه‌نامه بررسی شود.
            </p>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap gap-2 border-t border-[#2A2A32] pt-4">
          {[
            { id: "audit", label: "بررسی و تطبیق", Icon: ShieldCheck },
            { id: "extract", label: "استخراج مشخصات", Icon: Sparkles },
            { id: "generator", label: "ساخت کارت نمونه", Icon: Wand2 },
          ].map(({ id, label, Icon }) => {
            const active = subTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setSubTab(id as typeof subTab)}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-bold transition ${
                  active
                    ? "bg-[#FACC15] text-[#09090B]"
                    : "border border-[#2A2A32] bg-[#1D1D22] text-[#A1A1AA] hover:border-[#FACC15]/45 hover:text-[#F4F4F5]"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            );
          })}
        </div>
      </section>

      {/* SUB-TAB 1: AUDIT */}
      {subTab === "audit" && (
        <div className="space-y-5">
          {sampleCases.length > 0 && (
            <section className="card-surface p-4">
              <div className="mb-2.5 text-xs font-bold text-[#A1A1AA]">نمونه‌های آماده</div>
              <div className="flex flex-wrap gap-2">
                {sampleCases.map((sample) => {
                  const selected = auditSampleMeta?.case_id === sample.case_id;
                  return (
                    <button
                      key={sample.case_id}
                      type="button"
                      onClick={() => void loadSampleCase(sample, "audit")}
                      className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                        selected
                          ? "border-[#FACC15] bg-[#FACC15]/15 text-[#FACC15]"
                          : "border-[#2A2A32] bg-[#1D1D22] text-[#F4F4F5] hover:border-[#FACC15]/45 hover:text-[#FACC15]"
                      }`}
                    >
                      {sample.title_fa}
                    </button>
                  );
                })}
              </div>
            </section>
          )}

          <div className="grid gap-6 lg:grid-cols-12">
            <form onSubmit={handleAudit} className="card-surface space-y-5 p-6 lg:col-span-6">
              <h3 className="text-sm font-extrabold text-[#FFFFFF]">۱. تصاویر کارت خودرو</h3>
              <div className="grid gap-3 sm:grid-cols-2">
                <ImageDropzone
                  label="روی کارت (پلاک و شناسه خودرو)"
                  previewUrl={auditFrontPreview}
                  filename={auditFrontFile?.name ?? ""}
                  fileSizeKb={(auditFrontFile?.size ?? 0) / 1024}
                  onFile={(f) => {
                    if (!validateUploadFile(f)) return;
                    setAuditFrontFile(f);
                    setAuditSampleMeta(null);
                    setAuditCardOverride(null);
                    setAuditResult(null);
                    setAuditError("");
                  }}
                  onClear={() => {
                    setAuditFrontFile(null);
                    setAuditSampleMeta(null);
                    setAuditCardOverride(null);
                    setAuditResult(null);
                  }}
                />
                <ImageDropzone
                  label="پشت کارت (مشخصات فنی)"
                  previewUrl={auditBackPreview}
                  filename={auditBackFile?.name ?? ""}
                  fileSizeKb={(auditBackFile?.size ?? 0) / 1024}
                  onFile={(f) => {
                    if (!validateUploadFile(f)) return;
                    setAuditBackFile(f);
                    setAuditSampleMeta(null);
                    setAuditCardOverride(null);
                    setAuditResult(null);
                    setAuditError("");
                  }}
                  onClear={() => {
                    setAuditBackFile(null);
                    setAuditSampleMeta(null);
                    setAuditCardOverride(null);
                    setAuditResult(null);
                  }}
                />
              </div>

              <button
                type="button"
                disabled={!auditFrontFile && !auditBackFile}
                onClick={() => {
                  const prev = auditFrontFile;
                  setAuditFrontFile(auditBackFile);
                  setAuditBackFile(prev);
                  setAuditResult(null);
                }}
                className="btn-secondary w-full"
              >
                <ArrowLeftRight className="h-4 w-4" />
                جابه‌جایی روی کارت و پشت کارت
              </button>

              <hr className="border-[#2A2A32]" />
              <h3 className="text-sm font-extrabold text-[#FFFFFF]">۲. مشخصات اعلام‌شده توسط متقاضی</h3>

              <div className="space-y-1.5">
                <span className="text-xs font-semibold text-[#A1A1AA]">پلاک خودرو</span>
                <PlateInput value={dPlate} onChange={setDPlate} />
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>نوع خودرو</span>
                  <select
                    value={dType}
                    onChange={(e) => setDType(e.target.value)}
                    className="input-dark w-full px-3 py-2.5 text-xs font-medium"
                  >
                    <option value="sedan">سواری</option>
                    <option value="pickup">وانت</option>
                    <option value="truck">کامیون</option>
                    <option value="bus">اتوبوس</option>
                    <option value="motorcycle">موتورسیکلت</option>
                  </select>
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>کاربری</span>
                  <select
                    value={dUsage}
                    onChange={(e) => setDUsage(e.target.value)}
                    className="input-dark w-full px-3 py-2.5 text-xs font-medium"
                  >
                    <option value="personal">شخصی</option>
                    <option value="taxi">تاکسی</option>
                    <option value="public">عمومی</option>
                    <option value="cargo">باری</option>
                    <option value="agricultural">کشاورزی</option>
                    <option value="government">دولتی</option>
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-3 gap-3">
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>سال ساخت</span>
                  <input
                    type="number"
                    min={1350}
                    max={1430}
                    value={dYear}
                    onChange={(e) => setDYear(Number(e.target.value))}
                    className="input-dark w-full px-3 py-2.5 text-xs font-medium"
                  />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>سال تخفیف</span>
                  <input
                    type="number"
                    min={0}
                    max={30}
                    value={dDiscYears}
                    onChange={(e) => {
                      const yrs = Math.max(0, Number(e.target.value) || 0);
                      setDDiscYears(yrs);
                      setDDiscPct(Math.min(70, yrs * 5));
                    }}
                    className="input-dark w-full px-3 py-2.5 text-xs font-medium"
                  />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>درصد تخفیف</span>
                  <input
                    type="number"
                    min={0}
                    max={100}
                    value={dDiscPct}
                    onChange={(e) => setDDiscPct(Number(e.target.value))}
                    className="input-dark w-full px-3 py-2.5 text-xs font-medium"
                  />
                </label>
              </div>

              <label className="flex cursor-pointer items-center gap-2.5 text-xs text-[#F4F4F5]">
                <input
                  type="checkbox"
                  checked={dTransfer}
                  onChange={(e) => setDTransfer(e.target.checked)}
                  className="h-4 w-4 rounded"
                />
                تخفیف از بیمه‌نامه قبلی منتقل شده است
              </label>

              <button
                type="submit"
                disabled={auditLoading || !auditFrontFile || !auditBackFile}
                className="btn-primary w-full py-3"
              >
                {auditLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldCheck className="h-4 w-4" />}
                {auditLoading ? "در حال بررسی کارت..." : "بررسی و اعلام نتیجه"}
              </button>

              {auditError && (
                <div className="status-error rounded-xl p-3.5 text-xs leading-6">{auditError}</div>
              )}
            </form>

            {/* Verdict panel */}
            <div className="card-surface space-y-5 p-6 lg:col-span-6">
              <h3 className="text-sm font-extrabold text-[#FFFFFF]">حکم نهایی</h3>

              {auditLoading ? (
                <div className="card-muted flex items-center gap-3 p-6 text-sm text-[#F4F4F5]">
                  <Loader2 className="h-5 w-5 shrink-0 animate-spin text-[#FACC15]" />
                  در حال خواندن تصاویر و تطبیق اطلاعات...
                </div>
              ) : auditResult ? (
                (() => {
                  const info = verdictInfo(auditResult.verdict);
                  const VIcon = info.Icon;
                  return (
                    <div className="space-y-5">
                      <div className={`rounded-xl p-4 ${info.cls}`}>
                        <div className="flex items-center gap-2 text-base font-extrabold">
                          <VIcon className="h-5 w-5 shrink-0" />
                          <span>{info.title}</span>
                        </div>
                        <p className="mt-1.5 text-xs leading-6 opacity-90">{info.desc}</p>
                      </div>

                      {auditResult.discrepancies.length > 0 ? (
                        <div className="space-y-2.5">
                          <div className="text-xs font-bold text-[#A1A1AA]">موارد نیازمند توجه</div>
                          {auditResult.discrepancies.map((d, idx) => {
                            const sev = SEVERITY_LABEL_FA[d.severity] ?? SEVERITY_LABEL_FA.LOW;
                            return (
                              <div key={`${d.code}-${idx}`} className="card-muted space-y-2 p-3.5 text-xs">
                                <div className="flex items-start justify-between gap-2">
                                  <p className="leading-6 text-[#F4F4F5]">
                                    {(d.message_fa || d.message).replace(/\s*\(HITL\)/gi, "")}
                                  </p>
                                  <span className={`shrink-0 rounded-full px-2.5 py-0.5 text-[10px] font-bold ${sev.cls}`}>
                                    {sev.label}
                                  </span>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <div className="status-pass rounded-xl p-3.5 text-xs font-medium">
                          هیچ مغایرتی در مشخصات خودرو و فرم بیمه‌نامه یافت نشد.
                        </div>
                      )}

                      <div className="border-t border-[#2A2A32] pt-4">
                        <h4 className="mb-3 text-xs font-bold text-[#A1A1AA]">مشخصات خوانده‌شده از کارت خودرو</h4>
                        <CardSpecsGrid card={auditResult.extracted_card} />
                      </div>
                    </div>
                  );
                })()
              ) : (
                <div className="flex min-h-[280px] flex-col items-center justify-center rounded-xl border border-dashed border-[#2A2A32] bg-[#1D1D22] px-6 py-12 text-center text-xs leading-7 text-[#A1A1AA]">
                  پس از انتخاب تصاویر روی کارت و پشت کارت و زدن دکمه بررسی، حکم نهایی و مشخصات خودرو اینجا نمایش داده می‌شود.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 2: EXTRACT */}
      {subTab === "extract" && (
        <div className="space-y-5">
          {sampleCases.length > 0 && (
            <section className="card-surface p-4">
              <div className="mb-2.5 text-xs font-bold text-[#A1A1AA]">نمونه‌های آماده</div>
              <div className="flex flex-wrap gap-2">
                {sampleCases.map((sample) => {
                  const selected = extractSampleMeta?.case_id === sample.case_id;
                  return (
                    <button
                      key={sample.case_id}
                      type="button"
                      onClick={() => void loadSampleCase(sample, "extract")}
                      className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                        selected
                          ? "border-[#FACC15] bg-[#FACC15]/15 text-[#FACC15]"
                          : "border-[#2A2A32] bg-[#1D1D22] text-[#F4F4F5] hover:border-[#FACC15]/45 hover:text-[#FACC15]"
                      }`}
                    >
                      {sample.title_fa}
                    </button>
                  );
                })}
              </div>
            </section>
          )}

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="card-surface space-y-5 p-6">
              <h3 className="text-sm font-extrabold text-[#FFFFFF]">بارگذاری دو طرف کارت خودرو</h3>
              <div className="grid gap-3 sm:grid-cols-2">
                <ImageDropzone
                  label="روی کارت (پلاک و شناسه خودرو)"
                  previewUrl={extractFrontPreview}
                  filename={extractFrontFile?.name ?? ""}
                  fileSizeKb={(extractFrontFile?.size ?? 0) / 1024}
                  onFile={(f) => {
                    if (!validateUploadFile(f)) return;
                    setExtractFrontFile(f);
                    setExtractSampleMeta(null);
                    setExtractResult(null);
                    setExtractError("");
                  }}
                  onClear={() => {
                    setExtractFrontFile(null);
                    setExtractSampleMeta(null);
                    setExtractResult(null);
                  }}
                />
                <ImageDropzone
                  label="پشت کارت (مشخصات فنی)"
                  previewUrl={extractBackPreview}
                  filename={extractBackFile?.name ?? ""}
                  fileSizeKb={(extractBackFile?.size ?? 0) / 1024}
                  onFile={(f) => {
                    if (!validateUploadFile(f)) return;
                    setExtractBackFile(f);
                    setExtractSampleMeta(null);
                    setExtractResult(null);
                    setExtractError("");
                  }}
                  onClear={() => {
                    setExtractBackFile(null);
                    setExtractSampleMeta(null);
                    setExtractResult(null);
                  }}
                />
              </div>

              <button
                type="button"
                disabled={!extractFrontFile && !extractBackFile}
                onClick={() => {
                  const prev = extractFrontFile;
                  setExtractFrontFile(extractBackFile);
                  setExtractBackFile(prev);
                  setExtractResult(null);
                }}
                className="btn-secondary w-full"
              >
                <ArrowLeftRight className="h-4 w-4" />
                جابه‌جایی روی کارت و پشت کارت
              </button>

              <button
                type="button"
                disabled={extractLoading || !extractFrontFile || !extractBackFile}
                onClick={() => void handleExtract()}
                className="btn-primary w-full py-3"
              >
                {extractLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                {extractLoading ? "در حال استخراج مشخصات..." : "استخراج مشخصات کارت"}
              </button>

              {extractError && (
                <div className="status-error rounded-xl p-3.5 text-xs leading-6">{extractError}</div>
              )}
            </div>

            <div className="card-surface space-y-5 p-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-extrabold text-[#FFFFFF]">مشخصات استخراج‌شده</h3>
                {extractResult && (
                  <button type="button" onClick={sendExtractedToAudit} className="btn-secondary py-1.5 text-xs">
                    ارسال به بررسی و تطبیق
                  </button>
                )}
              </div>

              {extractLoading ? (
                <div className="card-muted flex items-center gap-3 p-6 text-sm text-[#F4F4F5]">
                  <Loader2 className="h-5 w-5 shrink-0 animate-spin text-[#FACC15]" />
                  در حال خواندن اطلاعات از دو طرف کارت...
                </div>
              ) : extractResult ? (
                <CardSpecsGrid card={extractResult.extracted_card} />
              ) : (
                <div className="flex min-h-[260px] flex-col items-center justify-center rounded-xl border border-dashed border-[#2A2A32] bg-[#1D1D22] px-6 py-12 text-center text-xs leading-7 text-[#A1A1AA]">
                  تصاویر روی کارت و پشت کارت را بارگذاری کرده و استخراج را بزنید تا پلاک و مشخصات فنی نمایش داده شود.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 3: SAMPLE CARD GENERATOR */}
      {subTab === "generator" && (
        <div className="space-y-5">
          <section className="card-surface p-4">
            <div className="mb-2.5 text-xs font-bold text-[#A1A1AA]">نمونه‌های آماده</div>
            <div className="flex flex-wrap gap-2">
              {Object.entries(SAMPLE_PRESETS).map(([k, p]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => applyPreset(k)}
                  className="rounded-xl border border-[#2A2A32] bg-[#1D1D22] px-3 py-1.5 text-xs font-semibold text-[#F4F4F5] transition hover:border-[#FACC15]/45 hover:text-[#FACC15]"
                >
                  {p.label}
                </button>
              ))}
            </div>
          </section>

          <div className="grid gap-6 lg:grid-cols-2">
            <form onSubmit={handleGenerate} className="card-surface space-y-4 p-6">
              <div className="space-y-1.5">
                <span className="text-xs font-semibold text-[#A1A1AA]">پلاک خودرو</span>
                <PlateInput value={gPlate} onChange={setGPlate} />
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>نوع خودرو</span>
                  <select
                    value={gType}
                    onChange={(e) => setGType(e.target.value)}
                    className="input-dark w-full px-3 py-2.5 text-xs font-medium"
                  >
                    <option value="سواری-هاچ بک">سواری-هاچ بک</option>
                    <option value="سواری">سواری</option>
                    <option value="وانت">وانت</option>
                    <option value="کامیون">کامیون</option>
                    <option value="اتوبوس">اتوبوس</option>
                    <option value="موتورسیکلت">موتورسیکلت</option>
                  </select>
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>سیستم</span>
                  <input value={gSystem} onChange={(e) => setGSystem(e.target.value)} className="input-dark w-full px-3 py-2.5 text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>تیپ</span>
                  <input value={gTip} onChange={(e) => setGTip(e.target.value)} className="input-dark ltr-box w-full px-3 py-2.5 font-mono text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>رنگ</span>
                  <input value={gColor} onChange={(e) => setGColor(e.target.value)} className="input-dark w-full px-3 py-2.5 text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>سال ساخت</span>
                  <input
                    type="number"
                    min={1350}
                    max={1420}
                    value={gYear}
                    onChange={(e) => setGYear(Number(e.target.value))}
                    className="input-dark w-full px-3 py-2.5 text-xs"
                  />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>ظرفیت</span>
                  <input value={gCapacity} onChange={(e) => setGCapacity(e.target.value)} className="input-dark w-full px-3 py-2.5 text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>سوخت</span>
                  <input value={gFuel} onChange={(e) => setGFuel(e.target.value)} className="input-dark w-full px-3 py-2.5 text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>شماره اتاق</span>
                  <input value={gCabin} onChange={(e) => setGCabin(e.target.value)} className="input-dark ltr-box w-full px-3 py-2.5 font-mono text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>شناسه خودرو (روی کارت)</span>
                  <input value={gVin} onChange={(e) => setGVin(e.target.value)} className="input-dark ltr-box w-full px-3 py-2.5 font-mono text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>شماره شاسی (پشت کارت)</span>
                  <input value={gChassis} onChange={(e) => setGChassis(e.target.value)} className="input-dark ltr-box w-full px-3 py-2.5 font-mono text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>شماره موتور</span>
                  <input value={gEngine} onChange={(e) => setGEngine(e.target.value)} className="input-dark ltr-box w-full px-3 py-2.5 font-mono text-xs" />
                </label>
                <label className="space-y-1.5 text-xs font-semibold text-[#A1A1AA]">
                  <span>شماره مسلسل</span>
                  <input value={gSerial} onChange={(e) => setGSerial(e.target.value)} className="input-dark ltr-box w-full px-3 py-2.5 font-mono text-xs" />
                </label>
              </div>

              <div className="space-y-2 pt-1 text-xs text-[#F4F4F5]">
                <label className="flex cursor-pointer items-center gap-2.5">
                  <input type="checkbox" checked={gBlurFront} onChange={(e) => setGBlurFront(e.target.checked)} className="h-4 w-4 rounded" />
                  تار کردن روی کارت
                </label>
                <label className="flex cursor-pointer items-center gap-2.5">
                  <input type="checkbox" checked={gBlurBack} onChange={(e) => setGBlurBack(e.target.checked)} className="h-4 w-4 rounded" />
                  تار کردن پشت کارت
                </label>
              </div>

              <button type="submit" disabled={genLoading} className="btn-primary w-full py-3">
                {genLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Wand2 className="h-4 w-4" />}
                {genLoading ? "در حال ساخت..." : "ساخت تصاویر کارت نمونه"}
              </button>

              {genError && <div className="status-error rounded-xl p-3 text-xs">{genError}</div>}
            </form>

            <div className="card-surface space-y-5 p-6">
              <h3 className="text-sm font-extrabold text-[#FFFFFF]">پیش‌نمایش کارت نمونه</h3>
              {genFrontPreview && genBackPreview ? (
                <div className="space-y-4">
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className="space-y-1.5">
                      <div className="text-xs font-bold text-[#A1A1AA]">روی کارت</div>
                      <img src={genFrontPreview} alt="روی کارت نمونه" className="w-full rounded-xl border border-[#2A2A32]" />
                    </div>
                    <div className="space-y-1.5">
                      <div className="text-xs font-bold text-[#A1A1AA]">پشت کارت</div>
                      <img src={genBackPreview} alt="پشت کارت نمونه" className="w-full rounded-xl border border-[#2A2A32]" />
                    </div>
                  </div>
                  <div className="grid gap-2.5 sm:grid-cols-2">
                    <a
                      href={genFrontPreview}
                      download={`card_${toEnDigits(gPlate.two_digits || "00")}_${toEnDigits(gPlate.three_digits || "000")}_front.jpg`}
                      className="btn-secondary"
                    >
                      <Download className="h-4 w-4" />
                      دانلود روی کارت
                    </a>
                    <a
                      href={genBackPreview}
                      download={`card_${toEnDigits(gPlate.two_digits || "00")}_${toEnDigits(gPlate.three_digits || "000")}_back.jpg`}
                      className="btn-secondary"
                    >
                      <Download className="h-4 w-4" />
                      دانلود پشت کارت
                    </a>
                    <button type="button" onClick={() => sendGeneratedTo("extract")} className="btn-secondary">
                      ارسال به استخراج مشخصات
                    </button>
                    <button type="button" onClick={() => sendGeneratedTo("audit")} className="btn-primary">
                      ارسال به بررسی و تطبیق
                    </button>
                  </div>
                </div>
              ) : (
                <div className="flex min-h-[280px] flex-col items-center justify-center rounded-xl border border-dashed border-[#2A2A32] bg-[#1D1D22] px-6 py-12 text-center text-xs leading-7 text-[#A1A1AA]">
                  مشخصات را وارد کرده و دکمه ساخت را بزنید تا هر دو طرف کارت آماده شود.
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
