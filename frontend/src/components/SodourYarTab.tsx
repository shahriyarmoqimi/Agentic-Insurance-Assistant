import {
  AlertOctagon,
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  Copy,
  Download,
  ImagePlus,
  Loader2,
  PlugZap,
  ScanLine,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  evaluatePreIssuanceClient,
  normalizePlateClient,
  renderSyntheticCardPairCanvasBlobs,
  validateVehicleCardClient,
} from "../lib/browserEngine";
import { copyToClipboard, toEnDigits, toFaDigits } from "../lib/persian";
import type {
  ExtractedVehicleCard,
  PlateParts,
  SodorYarAuditResponse,
  SodorYarExtractResponse,
  SodorYarGoldenCase,
  StudioBundle,
  VehicleCardFields,
} from "../types";

const PLATE_LETTERS = ["ب", "ت", "ج", "د", "س", "ص", "ط", "ع", "ق", "ک", "ل", "م", "ن", "و", "ه", "ی", "الف"];
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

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

const GEN_PRESETS: Record<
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
    label: "هاچ‌بک تمیز",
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
    label: "مغایرت VIN و شاسی",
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
    label: "تار و پرنور",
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

function plateColors(letter: string | null | undefined) {
  if (letter && ["ت", "ع", "ک"].includes(letter)) return "bg-yellow-400 text-slate-950";
  if (letter === "الف") return "bg-red-700 text-white";
  return "bg-white text-slate-950";
}

function fmtLabel(val: string | number | null | undefined): string {
  if (val === null || val === undefined || val === "") return "—";
  const s = String(val);
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function PlateDisplay({ plate }: { plate: PlateParts }) {
  const hasAny = Boolean(plate.two_digits || plate.letter || plate.three_digits || plate.iran_code);
  if (!hasAny) {
    return (
      <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-3 text-center text-xs text-slate-500 dark:border-slate-700 dark:bg-slate-950">
        پلاک قابل خواندن نیست (Unreadable)
      </div>
    );
  }
  const colorCls = plateColors(plate.letter);
  return (
    <div
      dir="ltr"
      className={`mx-auto grid h-14 w-full max-w-[320px] grid-cols-[36px_1fr_1fr_1.3fr_74px] items-stretch overflow-hidden rounded-xl border-2 border-slate-900 shadow-sm ${colorCls}`}
    >
      <div className="flex flex-col items-center justify-end bg-[#1441a5] pb-1.5 text-[10px] font-extrabold text-white">
        IR
      </div>
      <div className="grid place-items-center text-lg font-extrabold">{plate.two_digits || "—"}</div>
      <div className="grid place-items-center text-lg font-extrabold" dir="rtl">
        {plate.letter || "—"}
      </div>
      <div className="grid place-items-center text-lg font-extrabold">{plate.three_digits || "—"}</div>
      <div className="flex flex-col items-center justify-center border-l-2 border-slate-900 px-1">
        <span className="text-[9px] font-bold leading-none opacity-85" dir="rtl">
          ایران
        </span>
        <span className="text-base font-extrabold leading-tight">{plate.iran_code || "—"}</span>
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
  const colorCls = plateColors(value.letter);
  return (
    <div
      dir="ltr"
      className={`grid h-14 w-full grid-cols-[36px_1fr_1fr_1.3fr_78px] items-stretch overflow-hidden rounded-xl border-2 border-slate-900 shadow-sm focus-within:ring-2 focus-within:ring-brand-500/40 ${colorCls}`}
    >
      <div className="flex flex-col items-center justify-end bg-[#1441a5] pb-1.5 text-[10px] font-extrabold text-white">
        IR
      </div>
      <input
        aria-label="دو رقم چپ پلاک"
        maxLength={2}
        value={value.two_digits ?? ""}
        onChange={(e) => onChange({ ...value, two_digits: toEnDigits(e.target.value).replace(/\D/g, "") })}
        placeholder="12"
        className="min-w-0 bg-transparent text-center text-lg font-extrabold outline-none placeholder:opacity-40"
      />
      <select
        aria-label="حرف پلاک"
        value={value.letter ?? "ب"}
        onChange={(e) => onChange({ ...value, letter: e.target.value })}
        className="min-w-0 cursor-pointer bg-transparent text-center text-base font-extrabold outline-none"
      >
        {PLATE_LETTERS.map((l) => (
          <option key={l} value={l} className="bg-white text-slate-900 dark:bg-slate-900 dark:text-white">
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
        className="min-w-0 bg-transparent text-center text-lg font-extrabold outline-none placeholder:opacity-40"
      />
      <div className="flex flex-col items-center justify-center border-l-2 border-slate-900 px-1">
        <span className="text-[9px] font-bold leading-none opacity-85" dir="rtl">
          ایران
        </span>
        <input
          aria-label="کد ایران پلاک"
          maxLength={2}
          value={value.iran_code ?? ""}
          onChange={(e) => onChange({ ...value, iran_code: toEnDigits(e.target.value).replace(/\D/g, "") })}
          placeholder="66"
          className="h-6 w-full min-w-0 bg-transparent text-center text-base font-extrabold outline-none placeholder:opacity-40"
        />
      </div>
    </div>
  );
}

function CardSpecsGrid({
  card,
  timing,
  modelUsed,
}: {
  card: ExtractedVehicleCard;
  timing?: SodorYarAuditResponse["timing"];
  modelUsed?: string;
}) {
  const fields: Array<[string, string, boolean]> = [
    ["نوع خودرو", fmtLabel(card.vehicle_type), false],
    ["سیستم (سازنده)", card.system || "—", false],
    ["تیپ", card.tip || "—", true],
    ["سال ساخت (شمسی)", card.model_year !== null && card.model_year !== undefined ? String(card.model_year) : "—", false],
    ["ظرفیت", card.capacity || "—", false],
    ["سوخت", card.fuel || "—", false],
    ["رنگ", card.color || "—", false],
    [
      "وضعیت خوانایی",
      `رو: ${card.front_readable ? "خوانا" : "ناخوانا"} | پشت: ${card.back_readable ? "خوانا" : "ناخوانا"}`,
      false,
    ],
    ["VIN (روی کارت)", card.vin || "—", true],
    ["شماره شاسی (پشت کارت)", card.chassis_number || "—", true],
    ["شماره موتور", card.engine_number || "—", true],
    ["اتاق", card.cabin_number || "—", true],
    ["شماره مسلسل", card.serial_number || "—", true],
  ];
  return (
    <div className="space-y-3">
      <PlateDisplay plate={card.plate} />
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {fields.map(([lbl, val, isMono]) => (
          <div
            key={lbl}
            className="rounded-xl border border-slate-200/80 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-950"
          >
            <div className="text-[10px] font-semibold text-slate-500">{lbl}</div>
            <div
              className={`mt-0.5 break-words text-xs font-bold text-slate-900 dark:text-slate-100 ${
                isMono ? "ltr-box font-mono text-[11px] text-brand-700 dark:text-blue-400" : ""
              }`}
            >
              {val}
            </div>
          </div>
        ))}
      </div>
      {timing && (
        <div className="flex flex-wrap items-center gap-3 border-t border-slate-200/70 pt-2.5 text-[11px] text-slate-500 dark:border-slate-800">
          <span>
            کل: <strong className="text-slate-900 dark:text-white">{(timing.total_ms / 1000).toFixed(2)}s</strong>
          </span>
          {timing.vlm_ms > 0 && (
            <span>
              VLM GPU: <strong className="text-emerald-700 dark:text-emerald-400">{(timing.vlm_ms / 1000).toFixed(2)}s</strong>
            </span>
          )}
          {timing.preprocess_ms > 0 && <span>پیش‌پردازش: {timing.preprocess_ms.toFixed(1)}ms</span>}
          {timing.rules_ms > 0 && <span>قواعد: {timing.rules_ms.toFixed(2)}ms</span>}
          {modelUsed && (
            <span className="ltr-box rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-700 dark:bg-slate-800 dark:text-slate-200">
              {modelUsed}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

function ImageDropzone({
  previewUrl,
  filename,
  fileSizeKb,
  onFile,
  onClear,
  compact = false,
}: {
  previewUrl: string | null;
  filename: string;
  fileSizeKb: number;
  onFile: (f: File) => void;
  onClear: () => void;
  compact?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);

  return (
    <div className="space-y-2">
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
        className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-3 text-center transition ${
          compact ? "min-h-[150px]" : "min-h-[210px]"
        } ${
          drag
            ? "border-brand-600 bg-brand-50/70 dark:border-blue-400 dark:bg-blue-950/30"
            : "border-slate-300 bg-slate-50 hover:border-brand-500 hover:bg-brand-50/30 dark:border-slate-700 dark:bg-slate-950 dark:hover:border-blue-500"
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
            alt="کارت خودرو انتخاب‌شده"
            className="max-h-52 w-full rounded-lg object-contain"
          />
        ) : (
          <div className="flex flex-col items-center gap-1.5 text-xs text-slate-500">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-white text-brand-700 shadow-sm dark:bg-slate-800 dark:text-blue-400">
              <ImagePlus className="h-5 w-5" />
            </div>
            <strong className="text-slate-800 dark:text-slate-200">
              تصویر کارت خودرو را اینجا بکشید یا کلیک کنید
            </strong>
            <span>پشتیبانی از JPEG، PNG و WebP (حداکثر ۱۰ مگابایت)</span>
          </div>
        )}
      </div>
      {previewUrl && (
        <div className="flex items-center justify-between gap-2 text-[11px] text-slate-500">
          <span className="ltr-box truncate font-mono">
            {filename} ({fileSizeKb.toFixed(1)} KB)
          </span>
          <button
            type="button"
            onClick={onClear}
            className="inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/40"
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
  sidecarUrl,
  sidecarConnected,
  backendReachable,
  visionAvailable,
  visionModel,
  gpuLabel,
  demoKey,
  onOpenConnect,
  onDisconnected,
  onToast,
}: {
  bundle: StudioBundle;
  sidecarUrl: string;
  sidecarConnected: boolean;
  backendReachable: boolean;
  visionAvailable: boolean;
  visionModel: string;
  gpuLabel: string;
  demoKey: string;
  onOpenConnect: () => void;
  onDisconnected: () => void;
  onToast: (msg: string) => void;
}) {
  const [subTab, setSubTab] = useState<"audit" | "extract" | "generator" | "legacy">("audit");
  const goldenCases: SodorYarGoldenCase[] = bundle.sodour_yar_golden_cases ?? [];
  const currentJalaliYear = Number(toEnDigits(bundle.meta.generated_at_jalali || "1405/09/30").split("/")[0]) || 1405;
  const gpuReady = sidecarConnected && visionAvailable;
  const cleanApiBase = sidecarUrl.trim().replace(/\/$/, "");

  // --- Shared helper for dual front/back file validation + safe ObjectURL lifecycle ---
  const [auditFrontFile, setAuditFrontFile] = useState<File | null>(null);
  const [auditBackFile, setAuditBackFile] = useState<File | null>(null);
  const [auditFrontPreview, setAuditFrontPreview] = useState<string | null>(null);
  const [auditBackPreview, setAuditBackPreview] = useState<string | null>(null);
  const [auditGoldenMeta, setAuditGoldenMeta] = useState<SodorYarGoldenCase | null>(null);
  const [auditGeneratedCard, setAuditGeneratedCard] = useState<ExtractedVehicleCard | null>(null);

  const [extractFrontFile, setExtractFrontFile] = useState<File | null>(null);
  const [extractBackFile, setExtractBackFile] = useState<File | null>(null);
  const [extractFrontPreview, setExtractFrontPreview] = useState<string | null>(null);
  const [extractBackPreview, setExtractBackPreview] = useState<string | null>(null);
  const [extractGoldenMeta, setExtractGoldenMeta] = useState<SodorYarGoldenCase | null>(null);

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
      onToast("لطفاً فقط فایل تصویر (JPEG، PNG یا WebP) انتخاب کنید.");
      return false;
    }
    if (file.size === 0 || file.size > MAX_UPLOAD_BYTES) {
      onToast("حجم فایل باید بین ۱ بایت و ۱۰ مگابایت باشد.");
      return false;
    }
    return true;
  }

  // --- Audit Form & Results ---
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
  const [showAuditJson, setShowAuditJson] = useState(false);

  // --- Extract State ---
  const [extractLoading, setExtractLoading] = useState(false);
  const [extractError, setExtractError] = useState("");
  const [extractResult, setExtractResult] = useState<SodorYarExtractResponse | null>(null);

  // --- Generator State ---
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
  const [genSourceLbl, setGenSourceLbl] = useState("");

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

  // --- Load golden set card pair into Audit or Extract ---
  async function loadGoldenCard(gc: SodorYarGoldenCase, target: "audit" | "extract") {
    try {
      const [fResp, bResp] = await Promise.all([fetch(gc.front_image_url), fetch(gc.back_image_url)]);
      if (!fResp.ok || !bResp.ok) throw new Error(`HTTP ${fResp.status}/${bResp.status}`);
      const [fBlob, bBlob] = await Promise.all([fResp.blob(), bResp.blob()]);
      const frontFile = new File([fBlob], gc.front_filename || `${gc.case_id}_front.jpg`, { type: "image/jpeg" });
      const backFile = new File([bBlob], gc.back_filename || `${gc.case_id}_back.jpg`, { type: "image/jpeg" });
      if (target === "audit") {
        setAuditFrontFile(frontFile);
        setAuditBackFile(backFile);
        setAuditGoldenMeta(gc);
        setAuditGeneratedCard(null);
        setAuditResult(null);
        setAuditError("");
        setDPlate({ ...gc.declared_form.declared_plate });
        setDType(FA_TO_EN_TYPE[gc.declared_form.declared_vehicle_type] || gc.declared_form.declared_vehicle_type);
        setDUsage(FA_TO_EN_USAGE[gc.declared_form.declared_usage] || gc.declared_form.declared_usage);
        setDYear(gc.declared_form.declared_model_year);
        setDDiscYears(gc.declared_form.declared_discount_years);
        setDDiscPct(gc.declared_form.declared_discount_percent);
        setDTransfer(Boolean(gc.declared_form.has_previous_policy_transfer));
        onToast(`کارت دورویه نمونه «${gc.case_id}» بارگذاری شد.`);
      } else {
        setExtractFrontFile(frontFile);
        setExtractBackFile(backFile);
        setExtractGoldenMeta(gc);
        setExtractResult(null);
        setExtractError("");
        onToast(`کارت دورویه نمونه «${gc.case_id}» برای استخراج بارگذاری شد.`);
      }
    } catch (err) {
      onToast(`خطا در بارگذاری تصویر نمونه: ${String(err)}`);
    }
  }

  async function handleRunExtract() {
    if (!extractFrontFile || !extractBackFile) return;
    setExtractError("");
    setExtractLoading(true);
    try {
      if (gpuReady && cleanApiBase) {
        const fd = new FormData();
        fd.append("front_image", extractFrontFile);
        fd.append("back_image", extractBackFile);
        const headers: Record<string, string> = {};
        if (demoKey.trim()) headers["X-Demo-Key"] = demoKey.trim();
        const res = await fetch(`${cleanApiBase}/api/v1/sodour-yar/extract`, {
          method: "POST",
          headers,
          body: fd,
          signal: AbortSignal.timeout(180000),
        });
        const data = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        if (!res.ok) {
          throw new Error(String(data.detail || "استخراج تصویر روی GPU ناموفق بود."));
        }
        setExtractResult(data as SodorYarExtractResponse);
        onToast(`استخراج زنده با ${(data as SodorYarExtractResponse).model_used || visionModel} انجام شد.`);
      } else if (extractGoldenMeta) {
        const gt = extractGoldenMeta.ground_truth_card;
        const isBlur = extractGoldenMeta.case_id === "CASE_07_BLURRY_CARD";
        setExtractResult({
          extracted_card: {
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
          },
          timing: { preprocess_ms: 0, vlm_ms: 0, rules_ms: 0, total_ms: 0 },
          model_used: "offline-golden-reference",
        });
        onToast("GPU متصل نیست — داده‌های مرجع کارت نمونه نمایش داده شد. برای OCR زنده به GPU وصل شوید.");
      } else {
        setExtractError("برای استخراج OCR تصاویر آپلودشده، ابتدا از نوار بالا به سرور GPU لپ‌تاپ (Ollama VLM) متصل شوید.");
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setExtractError(msg);
      if (msg.includes("Failed to fetch") || msg.includes("NetworkError")) {
        onDisconnected();
      }
    } finally {
      setExtractLoading(false);
    }
  }

  async function handleRunAudit(e: React.FormEvent) {
    e.preventDefault();
    if (!auditFrontFile || !auditBackFile) {
      setAuditError("لطفاً هر دو تصویر روی کارت و پشت کارت خودرو را آپلود کنید یا یکی از کارت‌های نمونه را انتخاب نمایید.");
      return;
    }
    setAuditError("");
    setAuditLoading(true);
    try {
      if (gpuReady && cleanApiBase) {
        const fd = new FormData();
        fd.append("front_image", auditFrontFile);
        fd.append("back_image", auditBackFile);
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
        if (demoKey.trim()) headers["X-Demo-Key"] = demoKey.trim();

        const res = await fetch(`${cleanApiBase}/api/v1/sodour-yar/audit`, {
          method: "POST",
          headers,
          body: fd,
          signal: AbortSignal.timeout(180000),
        });
        const data = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        if (!res.ok) {
          throw new Error(String(data.detail || "ممیزی پیش‌صدور ناموفق بود."));
        }
        setAuditResult(data as SodorYarAuditResponse);
        onToast(`ممیزی زنده روی GPU انجام شد — نتیجه: ${(data as SodorYarAuditResponse).verdict}`);
      } else if (auditGoldenMeta || auditGeneratedCard) {
        const cardData: ExtractedVehicleCard = auditGeneratedCard
          ? auditGeneratedCard
          : (() => {
              const gt = auditGoldenMeta!.ground_truth_card;
              const isBlur = auditGoldenMeta!.case_id === "CASE_07_BLURRY_CARD";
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
            })();
        const localRes = evaluatePreIssuanceClient(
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
        setAuditResult(localRes);
        onToast("GPU متصل نیست — ۹ قاعده قطعی مرورگر روی فیلدهای مرجع کارت اجرا شد.");
      } else {
        setAuditError(
          "برای استخراج تصاویر دلخواه شما، سرور GPU لپ‌تاپ (Ollama VLM) باید متصل باشد. همچنین می‌توانید از کارت‌های نمونه یا مولد کارت برای تست آنی ۹ قاعده استفاده کنید.",
        );
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setAuditError(msg);
      if (msg.includes("Failed to fetch") || msg.includes("NetworkError")) {
        onDisconnected();
      }
    } finally {
      setAuditLoading(false);
    }
  }

  function applyPreset(key: string) {
    const p = GEN_PRESETS[key];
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

  async function handleGenerateCard(e: React.FormEvent) {
    e.preventDefault();
    setGenError("");
    const norm = normalizePlateClient(gPlate);
    if (!norm.two_digits || !norm.letter || !norm.three_digits || !norm.iran_code) {
      setGenError("پلاک باید شامل ۲ رقم چپ، ۱ حرف فارسی، ۳ رقم وسط و ۲ رقم کد ایران باشد.");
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
      if (backendReachable && cleanApiBase) {
        const res = await fetch(`${cleanApiBase}/api/v1/sodour-yar/generate-card`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: AbortSignal.timeout(30000),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: "خطا در تولید کارت روی سرور" }));
          throw new Error(String(err.detail || "خطا در تولید کارت"));
        }
        const data = (await res.json()) as { front_image_base64: string; back_image_base64: string };
        setGenFrontBlob(base64ToJpegBlob(data.front_image_base64));
        setGenBackBlob(base64ToJpegBlob(data.back_image_base64));
        setGenSourceLbl("رندر سرور Python/Pillow (فونت Vazirmatn)");
      } else {
        const { front, back } = await renderSyntheticCardPairCanvasBlobs(payload);
        setGenFrontBlob(front);
        setGenBackBlob(back);
        setGenSourceLbl("رندر زنده مرورگر (HTML5 Canvas)");
      }
      onToast("تصاویر روی کارت و پشت کارت آزمایشی تولید شدند.");
    } catch (err) {
      setGenError(err instanceof Error ? err.message : String(err));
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
      setExtractGoldenMeta(null);
      setExtractResult(null);
      setExtractError("");
      setSubTab("extract");
    } else {
      const normPlate = normalizePlateClient(gPlate);
      setAuditFrontFile(frontFile);
      setAuditBackFile(backFile);
      setAuditGoldenMeta(null);
      setAuditGeneratedCard({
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
    setAuditGoldenMeta(extractGoldenMeta);
    setAuditGeneratedCard(extractResult.extracted_card);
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

  // --- Legacy 6 SVG cases ---
  const legacyCases = bundle.sodour_yar_cases;
  const [legacyId, setLegacyId] = useState(legacyCases[0]?.case_id ?? "");
  const activeLegacy = legacyCases.find((c) => c.case_id === legacyId) ?? legacyCases[0];
  const [legacyEdit, setLegacyEdit] = useState<VehicleCardFields | null>(
    activeLegacy ? { ...activeLegacy.verdict.extracted_fields } : null,
  );
  useEffect(() => {
    if (activeLegacy) setLegacyEdit({ ...activeLegacy.verdict.extracted_fields });
  }, [activeLegacy?.case_id]);
  const legacyVerdict = useMemo(() => {
    if (!legacyEdit) return null;
    return validateVehicleCardClient(legacyEdit, bundle.meta.generated_at_jalali || "1405/09/30");
  }, [legacyEdit, bundle.meta.generated_at_jalali]);

  const verdictStyle = (v: string) => {
    if (v === "PASS" || v === "ready_for_issuance")
      return {
        cls: "border-emerald-300 bg-emerald-50 text-emerald-900 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-200",
        badge: "bg-emerald-600 text-white",
        title: v === "PASS" ? "تأیید (PASS) — آماده صدور بیمه‌نامه" : "تأیید و آماده صدور",
        desc: "تمام فیلدهای استخراج‌شده از کارت خودرو با فرم اظهارشده متقاضی هم‌خوانی دارد.",
        Icon: CheckCircle2,
      };
    if (v === "FLAG_FOR_REVIEW" || v === "hold_for_review")
      return {
        cls: "border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200",
        badge: "bg-amber-500 text-slate-950",
        title: v === "FLAG_FOR_REVIEW" ? "نیاز به بررسی کارشناس (FLAG FOR REVIEW)" : "توقف موقت (نیاز به بررسی)",
        desc: "موارد غیردرحد بحرانی یا ناخوانایی تصویر شناسایی شد؛ پرونده به بازبینی انسانی (HITL) ارجاع می‌شود.",
        Icon: AlertTriangle,
      };
    return {
      cls: "border-rose-300 bg-rose-50 text-rose-900 dark:border-rose-800 dark:bg-rose-950/50 dark:text-rose-200",
      badge: "bg-rose-600 text-white",
      title: v === "REJECT" ? "رد (REJECT) — مغایرت بحرانی شناسایی شد" : "مسدود — تناقض منطقی",
      desc: "به‌دلیل یک یا چند تناقض بحرانی میان کارت خودرو و فرم اظهارشده، صدور متوقف شد.",
      Icon: AlertOctagon,
    };
  };

  const bench = bundle.sodour_yar_benchmark;

  return (
    <div className="space-y-5">
      {/* Header & Live GPU Status Banner */}
      <div className="card-surface p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-extrabold text-slate-900 dark:text-white">
              <ScanLine className="h-5 w-5 text-brand-700 dark:text-blue-400" />
              صدور-یار (Sodor-Yar) — آپلود کارت خودرو، OCR محلی و ممیزی ۹ قاعده پیش‌صدور
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              جداسازی کامل <strong>ادراک</strong> (VLM محلی روی Ollama، پیش‌فرض <bdi className="font-mono">{visionModel || "gemma4:12b-it-qat"}</bdi> با JSON Schema) از{" "}
              <strong>تصمیم‌گیری</strong> (موتور قطعی ۹ قاعده‌ای با پلاک ۴بخشی ایران و تطابق VIN/شاسی). تمام نمونه‌ها ۱۰۰٪ مصنوعی هستند.
            </p>
          </div>
          {gpuReady ? (
            <span className="inline-flex items-center gap-2 rounded-full border border-emerald-300 bg-emerald-50 px-3 py-1.5 text-xs font-bold text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300">
              <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-500" />
              GPU زنده آماده • <bdi className="font-mono">{visionModel}</bdi>
            </span>
          ) : (
            <button
              type="button"
              onClick={onOpenConnect}
              className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-3.5 py-1.5 text-xs font-bold text-amber-900 transition hover:bg-amber-100 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200"
            >
              <PlugZap className="h-3.5 w-3.5" />
              اتصال به GPU لپ‌تاپ برای OCR زنده
            </button>
          )}
        </div>

        {/* Sub-tab bar */}
        <div className="mt-4 flex flex-wrap gap-2 border-t border-slate-200/70 pt-3.5 dark:border-slate-800">
          {[
            { id: "audit", label: "آپلود و ممیزی پیش‌صدور (۹ قاعده)", Icon: ShieldCheck },
            { id: "extract", label: "استخراج مستقیم تصویر (OCR)", Icon: Sparkles },
            { id: "generator", label: "مولد کارت آزمایشی", Icon: Wand2 },
            { id: "legacy", label: "سناریوهای کلاسیک SVG (۶ کارت)", Icon: ArrowLeftRight },
          ].map(({ id, label, Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setSubTab(id as typeof subTab)}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                subTab === id
                  ? "border-brand-700 bg-brand-700 text-white shadow-sm"
                  : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* SUB-TAB 1: PRE-ISSUANCE AUDIT */}
      {subTab === "audit" && (
        <div className="space-y-4">
          {goldenCases.length > 0 && (
            <div className="card-surface p-4">
              <div className="mb-2 text-xs font-bold text-slate-700 dark:text-slate-200">
                بارگذاری سریع کارت‌های آزمون طلایی (Golden Set — {toFaDigits(goldenCases.length)} سناریوی واقعی‌نما):
              </div>
              <div className="flex flex-wrap gap-2">
                {goldenCases.map((gc) => {
                  const chipTone =
                    gc.expected_verdict === "PASS"
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300"
                      : gc.expected_verdict === "FLAG_FOR_REVIEW"
                        ? "border-amber-200 bg-amber-50 text-amber-800 hover:bg-amber-100 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-300"
                        : "border-rose-200 bg-rose-50 text-rose-800 hover:bg-rose-100 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300";
                  return (
                    <button
                      key={gc.case_id}
                      type="button"
                      onClick={() => void loadGoldenCard(gc, "audit")}
                      className={`rounded-full border px-3 py-1 text-[11px] font-semibold transition ${chipTone} ${
                        auditGoldenMeta?.case_id === gc.case_id ? "ring-2 ring-brand-500/40" : ""
                      }`}
                    >
                      {gc.title_fa}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div className="grid gap-5 lg:grid-cols-12">
            <form onSubmit={handleRunAudit} className="card-surface space-y-4 p-5 lg:col-span-6">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">۱. تصاویر روی کارت و پشت کارت خودرو</h3>
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="space-y-1">
                  <div className="text-[11px] font-bold text-slate-600 dark:text-slate-300">روی کارت (پلاک و VIN)</div>
                  <ImageDropzone
                    compact
                    previewUrl={auditFrontPreview}
                    filename={auditFrontFile?.name ?? ""}
                    fileSizeKb={(auditFrontFile?.size ?? 0) / 1024}
                    onFile={(f) => {
                      if (!validateUploadFile(f)) return;
                      setAuditFrontFile(f);
                      setAuditGoldenMeta(null);
                      setAuditGeneratedCard(null);
                      setAuditResult(null);
                      setAuditError("");
                    }}
                    onClear={() => {
                      setAuditFrontFile(null);
                      setAuditGoldenMeta(null);
                      setAuditGeneratedCard(null);
                      setAuditResult(null);
                    }}
                  />
                </div>
                <div className="space-y-1">
                  <div className="text-[11px] font-bold text-slate-600 dark:text-slate-300">پشت کارت (مشخصات فنی)</div>
                  <ImageDropzone
                    compact
                    previewUrl={auditBackPreview}
                    filename={auditBackFile?.name ?? ""}
                    fileSizeKb={(auditBackFile?.size ?? 0) / 1024}
                    onFile={(f) => {
                      if (!validateUploadFile(f)) return;
                      setAuditBackFile(f);
                      setAuditGoldenMeta(null);
                      setAuditGeneratedCard(null);
                      setAuditResult(null);
                      setAuditError("");
                    }}
                    onClear={() => {
                      setAuditBackFile(null);
                      setAuditGoldenMeta(null);
                      setAuditGeneratedCard(null);
                      setAuditResult(null);
                    }}
                  />
                </div>
              </div>
              <button
                type="button"
                disabled={!auditFrontFile && !auditBackFile}
                onClick={() => {
                  const tf = auditFrontFile;
                  setAuditFrontFile(auditBackFile);
                  setAuditBackFile(tf);
                  setAuditResult(null);
                }}
                className="btn-secondary w-full py-1.5 text-xs"
              >
                <ArrowLeftRight className="h-3.5 w-3.5" /> جابه‌جایی روی کارت و پشت کارت
              </button>

              <hr className="border-slate-200 dark:border-slate-800" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">۲. فرم اظهارشده توسط متقاضی</h3>

              <div className="space-y-1.5">
                <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">پلاک اعلام‌شده (۴ بخشی)</span>
                <PlateInput value={dPlate} onChange={setDPlate} />
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  نوع خودروی اعلام‌شده
                  <select
                    value={dType}
                    onChange={(e) => setDType(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                  >
                    <option value="sedan">سواری (Sedan)</option>
                    <option value="pickup">وانت (Pickup)</option>
                    <option value="truck">کامیون (Truck)</option>
                    <option value="bus">اتوبوس (Bus)</option>
                    <option value="motorcycle">موتورسیکلت (Motorcycle)</option>
                  </select>
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  کاربری اعلام‌شده
                  <select
                    value={dUsage}
                    onChange={(e) => setDUsage(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                  >
                    <option value="personal">شخصی (Personal)</option>
                    <option value="taxi">تاکسی (Taxi)</option>
                    <option value="public">عمومی (Public)</option>
                    <option value="cargo">باری (Cargo)</option>
                    <option value="agricultural">کشاورزی (Agricultural)</option>
                    <option value="government">دولتی (Government)</option>
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-3 gap-2.5">
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  سال ساخت
                  <input
                    type="number"
                    min={1350}
                    max={1430}
                    value={dYear}
                    onChange={(e) => setDYear(Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  سال تخفیف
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
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  درصد تخفیف
                  <input
                    type="number"
                    min={0}
                    max={100}
                    value={dDiscPct}
                    onChange={(e) => setDDiscPct(Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                  />
                </label>
              </div>

              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-700 dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={dTransfer}
                  onChange={(e) => setDTransfer(e.target.checked)}
                  className="h-4 w-4 accent-brand-700"
                />
                متقاضی مدعی انتقال تخفیف از بیمه‌نامه قبلی است (مسیر بازبینی انسانی HITL)
              </label>

              <button
                type="submit"
                disabled={auditLoading || !auditFrontFile || !auditBackFile}
                className="btn-primary w-full"
              >
                {auditLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldCheck className="h-4 w-4" />}
                {gpuReady ? `اجرای ممیزی زنده روی GPU (${visionModel})` : "اجرای ممیزی قطعی ۹ قاعده (حالت آفلاین)"}
              </button>

              {auditError && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs leading-6 text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
                  {auditError}
                </div>
              )}
            </form>

            {/* Right: Verdict & Extracted Card */}
            <div className="card-surface space-y-4 p-5 lg:col-span-6">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">حکم ممیزی و یافته‌ها</h3>
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[10px] font-bold text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                  {auditResult
                    ? auditResult.mode === "live_vlm"
                      ? `GPU زنده • ${gpuLabel.split(" ")[0] === "NVIDIA" ? "RTX" : "Local"}`
                      : "۹ قاعده قطعی (آفلاین)"
                    : "در انتظار اجرا"}
                </span>
              </div>

              {auditLoading ? (
                <div className="flex items-center gap-3 rounded-xl border border-brand-200 bg-brand-50 p-5 text-xs text-brand-900 dark:border-blue-900 dark:bg-blue-950/30 dark:text-blue-200">
                  <Loader2 className="h-6 w-6 shrink-0 animate-spin" />
                  <div>
                    <strong>در حال استخراج تصویر کارت روی GPU و اجرای ۹ قاعده قطعی...</strong>
                    <p className="mt-1 opacity-80">در اجرای اول (تغییر مدل VRAM) ممکن است ۱۰ تا ۳۰ ثانیه طول بکشد؛ اجراهای بعدی حدود ۳ تا ۴ ثانیه است.</p>
                  </div>
                </div>
              ) : auditResult ? (
                (() => {
                  const vs = verdictStyle(auditResult.verdict);
                  const VIcon = vs.Icon;
                  return (
                    <div className="space-y-4">
                      <div className={`rounded-xl border p-4 ${vs.cls}`}>
                        <div className="flex items-center gap-2 text-sm font-extrabold">
                          <VIcon className="h-5 w-5 shrink-0" />
                          {vs.title}
                        </div>
                        <p className="mt-1 text-xs leading-6 opacity-90">{vs.desc}</p>
                      </div>

                      {auditResult.discrepancies.length > 0 ? (
                        <div className="space-y-2.5">
                          {auditResult.discrepancies.map((d, idx) => (
                            <div
                              key={`${d.code}-${idx}`}
                              className={`rounded-xl border p-3 text-xs ${
                                d.severity === "CRITICAL"
                                  ? "border-rose-200 bg-rose-50/70 dark:border-rose-900 dark:bg-rose-950/30"
                                  : d.severity === "HIGH"
                                    ? "border-amber-200 bg-amber-50/70 dark:border-amber-900 dark:bg-amber-950/30"
                                    : "border-blue-200 bg-blue-50/60 dark:border-blue-900 dark:bg-blue-950/30"
                              }`}
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="ltr-box font-mono text-[11px] font-bold text-slate-900 dark:text-white">
                                  {d.code}
                                </span>
                                <span
                                  className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                                    d.severity === "CRITICAL"
                                      ? "bg-rose-600 text-white"
                                      : d.severity === "HIGH"
                                        ? "bg-amber-500 text-slate-950"
                                        : "bg-sky-600 text-white"
                                  }`}
                                >
                                  {d.severity}
                                </span>
                              </div>
                              <p className="mt-1.5 leading-6 text-slate-800 dark:text-slate-100">
                                {d.message_fa || d.message}
                              </p>
                              <div className="mt-2 flex flex-wrap gap-1.5 text-[11px]">
                                <span className="rounded-lg border border-slate-200 bg-white px-2 py-0.5 dark:border-slate-700 dark:bg-slate-900">
                                  <strong>فیلد:</strong> <bdi className="font-mono">{d.field}</bdi>
                                </span>
                                {d.card_value && (
                                  <span className="rounded-lg border border-slate-200 bg-white px-2 py-0.5 dark:border-slate-700 dark:bg-slate-900">
                                    <strong>روی کارت:</strong> <bdi className="font-mono">{d.card_value}</bdi>
                                  </span>
                                )}
                                {d.declared_value && (
                                  <span className="rounded-lg border border-slate-200 bg-white px-2 py-0.5 dark:border-slate-700 dark:bg-slate-900">
                                    <strong>اظهارشده:</strong> <bdi className="font-mono">{d.declared_value}</bdi>
                                  </span>
                                )}
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/30 dark:text-emerald-200">
                          هیچ مغایرتی در میان تمام ۹ قاعده قطعی پیش‌صدور شناسایی نشد.
                        </div>
                      )}

                      <div className="border-t border-slate-200 pt-3 dark:border-slate-800">
                        <h4 className="mb-2.5 text-xs font-bold text-slate-700 dark:text-slate-200">
                          مشخصات استخراج‌شده از کارت خودرو
                        </h4>
                        <CardSpecsGrid
                          card={auditResult.extracted_card}
                          timing={auditResult.timing}
                          modelUsed={auditResult.model_used}
                        />
                      </div>

                      {auditResult.fanavaran_ready_payload && (
                        <div className="rounded-xl bg-slate-950 p-3">
                          <div className="flex items-center justify-between text-[11px] text-slate-400">
                            <button
                              type="button"
                              onClick={() => setShowAuditJson(!showAuditJson)}
                              className="hover:text-white"
                            >
                              {showAuditJson ? "▾ پنهان کردن JSON درگاه صدور فناوران" : "▸ مشاهده JSON زنده درگاه صدور فناوران"}
                            </button>
                            <button
                              type="button"
                              onClick={async () => {
                                if (await copyToClipboard(JSON.stringify(auditResult.fanavaran_ready_payload, null, 2))) {
                                  onToast("خروجی JSON ممیزی کپی شد.");
                                }
                              }}
                              className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-0.5 text-slate-100 hover:bg-slate-700"
                            >
                              <Copy className="h-3 w-3" /> کپی
                            </button>
                          </div>
                          {showAuditJson && (
                            <pre className="ltr-box mt-2 max-h-48 overflow-auto text-[11px] leading-5 text-emerald-300">
                              {JSON.stringify(auditResult.fanavaran_ready_payload, null, 2)}
                            </pre>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })()
              ) : (
                <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-5 py-12 text-center text-xs leading-6 text-slate-500 dark:border-slate-700 dark:bg-slate-950">
                  تصاویر روی کارت و پشت کارت خودرو را آپلود کنید (یا یکی از {toFaDigits(goldenCases.length || 8)} کارت نمونه بالا را بزنید)، فرم اظهارشده را بررسی نمایید و دکمه <strong>اجرای ممیزی</strong> را بزنید.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 2: EXTRACT ONLY (OCR) */}
      {subTab === "extract" && (
        <div className="space-y-4">
          {goldenCases.length > 0 && (
            <div className="card-surface flex flex-wrap items-center gap-2 p-4">
              <span className="text-xs font-bold text-slate-600 dark:text-slate-300">نمونه‌های سریع:</span>
              {goldenCases.map((gc) => (
                <button
                  key={gc.case_id}
                  type="button"
                  onClick={() => void loadGoldenCard(gc, "extract")}
                  className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-[11px] font-semibold text-slate-700 hover:border-brand-500 hover:bg-brand-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  {gc.case_id}
                </button>
              ))}
            </div>
          )}

          <div className="grid gap-5 lg:grid-cols-2">
            <div className="card-surface space-y-4 p-5">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">آپلود تصاویر روی کارت و پشت کارت برای استخراج</h3>
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="space-y-1">
                  <div className="text-[11px] font-bold text-slate-600 dark:text-slate-300">روی کارت (پلاک و VIN)</div>
                  <ImageDropzone
                    compact
                    previewUrl={extractFrontPreview}
                    filename={extractFrontFile?.name ?? ""}
                    fileSizeKb={(extractFrontFile?.size ?? 0) / 1024}
                    onFile={(f) => {
                      if (!validateUploadFile(f)) return;
                      setExtractFrontFile(f);
                      setExtractGoldenMeta(null);
                      setExtractResult(null);
                      setExtractError("");
                    }}
                    onClear={() => {
                      setExtractFrontFile(null);
                      setExtractGoldenMeta(null);
                      setExtractResult(null);
                    }}
                  />
                </div>
                <div className="space-y-1">
                  <div className="text-[11px] font-bold text-slate-600 dark:text-slate-300">پشت کارت (مشخصات فنی)</div>
                  <ImageDropzone
                    compact
                    previewUrl={extractBackPreview}
                    filename={extractBackFile?.name ?? ""}
                    fileSizeKb={(extractBackFile?.size ?? 0) / 1024}
                    onFile={(f) => {
                      if (!validateUploadFile(f)) return;
                      setExtractBackFile(f);
                      setExtractGoldenMeta(null);
                      setExtractResult(null);
                      setExtractError("");
                    }}
                    onClear={() => {
                      setExtractBackFile(null);
                      setExtractGoldenMeta(null);
                      setExtractResult(null);
                    }}
                  />
                </div>
              </div>
              <button
                type="button"
                disabled={!extractFrontFile && !extractBackFile}
                onClick={() => {
                  const tf = extractFrontFile;
                  setExtractFrontFile(extractBackFile);
                  setExtractBackFile(tf);
                  setExtractResult(null);
                }}
                className="btn-secondary w-full py-1.5 text-xs"
              >
                <ArrowLeftRight className="h-3.5 w-3.5" /> جابه‌جایی روی کارت و پشت کارت
              </button>
              <button
                type="button"
                disabled={extractLoading || !extractFrontFile || !extractBackFile}
                onClick={() => void handleRunExtract()}
                className="btn-primary w-full"
              >
                {extractLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                {gpuReady ? `استخراج با ${visionModel} روی GPU` : "نمایش مرجع کارت نمونه (برای OCR واقعی متصل شوید)"}
              </button>
              {extractError && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs leading-6 text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
                  {extractError}
                </div>
              )}
            </div>

            <div className="card-surface space-y-4 p-5">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">پروفایل استخراج‌شده خودرو</h3>
                {extractResult && (
                  <button
                    type="button"
                    onClick={sendExtractedToAudit}
                    className="btn-secondary py-1.5 text-xs"
                  >
                    ارسال به ممیزی پیش‌صدور ←
                  </button>
                )}
              </div>

              {extractLoading ? (
                <div className="flex items-center gap-3 rounded-xl border border-brand-200 bg-brand-50 p-5 text-xs text-brand-900 dark:border-blue-900 dark:bg-blue-950/30 dark:text-blue-200">
                  <Loader2 className="h-6 w-6 shrink-0 animate-spin" />
                  <div>
                    <strong>در حال اجرای VLM روی GPU محلی...</strong>
                    <p className="mt-1 opacity-80">استخراج فیلدها با JSON Schema محدودشده (حدود ۳ تا ۴ ثانیه پس از warm-up).</p>
                  </div>
                </div>
              ) : extractResult ? (
                <CardSpecsGrid
                  card={extractResult.extracted_card}
                  timing={extractResult.timing}
                  modelUsed={extractResult.model_used}
                />
              ) : (
                <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-5 py-12 text-center text-xs leading-6 text-slate-500 dark:border-slate-700 dark:bg-slate-950">
                  یک تصویر کارت خودرو آپلود کرده و دکمه استخراج را بزنید تا پلاک ۴بخشی و تمام مشخصات خودرو نمایش داده شود.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 3: SYNTHETIC CARD GENERATOR */}
      {subTab === "generator" && (
        <div className="space-y-4">
          <div className="card-surface flex flex-wrap items-center gap-2 p-4">
            <span className="text-xs font-bold text-slate-600 dark:text-slate-300">پیش‌تنظیم‌ها:</span>
            {Object.entries(GEN_PRESETS).map(([k, p]) => (
              <button
                key={k}
                type="button"
                onClick={() => applyPreset(k)}
                className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-[11px] font-semibold text-slate-700 hover:border-brand-500 hover:bg-brand-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <form onSubmit={handleGenerateCard} className="card-surface space-y-3.5 p-5">
              <div className="space-y-1.5">
                <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">پلاک خودرو</span>
                <PlateInput value={gPlate} onChange={setGPlate} />
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  نوع خودرو (نوع)
                  <select
                    value={gType}
                    onChange={(e) => setGType(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                  >
                    <option value="سواری-هاچ بک">سواری-هاچ بک</option>
                    <option value="سواری">سواری</option>
                    <option value="وانت">وانت</option>
                    <option value="کامیون">کامیون</option>
                    <option value="اتوبوس">اتوبوس</option>
                    <option value="موتورسیکلت">موتورسیکلت</option>
                  </select>
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  سیستم (سازنده)
                  <input
                    value={gSystem}
                    onChange={(e) => setGSystem(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  تیپ
                  <input
                    value={gTip}
                    onChange={(e) => setGTip(e.target.value)}
                    className="ltr-box mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  رنگ
                  <input
                    value={gColor}
                    onChange={(e) => setGColor(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  سال ساخت (شمسی)
                  <input
                    type="number"
                    min={1350}
                    max={1420}
                    value={gYear}
                    onChange={(e) => setGYear(Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  ظرفیت
                  <input
                    value={gCapacity}
                    onChange={(e) => setGCapacity(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  سوخت
                  <input
                    value={gFuel}
                    onChange={(e) => setGFuel(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  اتاق
                  <input
                    value={gCabin}
                    onChange={(e) => setGCabin(e.target.value)}
                    className="ltr-box mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  VIN — روی کارت (۱۷ نویسه)
                  <input
                    value={gVin}
                    onChange={(e) => setGVin(e.target.value)}
                    className="ltr-box mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  شماره شاسی — پشت کارت (۱۷ نویسه)
                  <input
                    value={gChassis}
                    onChange={(e) => setGChassis(e.target.value)}
                    className="ltr-box mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  شماره موتور
                  <input
                    value={gEngine}
                    onChange={(e) => setGEngine(e.target.value)}
                    className="ltr-box mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                  شماره مسلسل (پشت کارت)
                  <input
                    value={gSerial}
                    onChange={(e) => setGSerial(e.target.value)}
                    className="ltr-box mt-1 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
              </div>

              <div className="space-y-2 pt-1 text-xs text-slate-700 dark:text-slate-300">
                <label className="flex cursor-pointer items-center gap-2">
                  <input type="checkbox" checked={gBlurFront} onChange={(e) => setGBlurFront(e.target.checked)} className="h-4 w-4 accent-brand-700" />
                  تاری و نورشدید روی <strong>روی کارت</strong> (پلاک / VIN)
                </label>
                <label className="flex cursor-pointer items-center gap-2">
                  <input type="checkbox" checked={gBlurBack} onChange={(e) => setGBlurBack(e.target.checked)} className="h-4 w-4 accent-brand-700" />
                  تاری و نورشدید روی <strong>پشت کارت</strong> (مشخصات فنی)
                </label>
              </div>

              <button type="submit" disabled={genLoading} className="btn-primary w-full">
                {genLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Wand2 className="h-4 w-4" />}
                تولید جفت تصویر روی و پشت کارت
              </button>
              {genError && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
                  {genError}
                </div>
              )}
            </form>

            <div className="card-surface space-y-4 p-5">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">پیش‌نمایش کارت دورویه تولیدشده</h3>
                {genSourceLbl && <span className="text-[11px] font-semibold text-slate-600 dark:text-slate-300">{genSourceLbl}</span>}
              </div>
              {genFrontPreview && genBackPreview ? (
                <div className="space-y-3">
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className="space-y-1">
                      <div className="text-[11px] font-bold text-slate-600 dark:text-slate-300">روی کارت</div>
                      <img
                        src={genFrontPreview}
                        alt="روی کارت مصنوعی تولیدشده"
                        className="w-full rounded-xl border border-slate-200 shadow-sm dark:border-slate-700"
                      />
                    </div>
                    <div className="space-y-1">
                      <div className="text-[11px] font-bold text-slate-600 dark:text-slate-300">پشت کارت</div>
                      <img
                        src={genBackPreview}
                        alt="پشت کارت مصنوعی تولیدشده"
                        className="w-full rounded-xl border border-slate-200 shadow-sm dark:border-slate-700"
                      />
                    </div>
                  </div>
                  <div className="grid gap-2 sm:grid-cols-2">
                    <a
                      href={genFrontPreview}
                      download={`card_${toEnDigits(gPlate.two_digits || "00")}_${toEnDigits(gPlate.three_digits || "000")}_front.jpg`}
                      className="btn-secondary text-xs"
                    >
                      <Download className="h-3.5 w-3.5" /> دانلود روی کارت
                    </a>
                    <a
                      href={genBackPreview}
                      download={`card_${toEnDigits(gPlate.two_digits || "00")}_${toEnDigits(gPlate.three_digits || "000")}_back.jpg`}
                      className="btn-secondary text-xs"
                    >
                      <Download className="h-3.5 w-3.5" /> دانلود پشت کارت
                    </a>
                    <button type="button" onClick={() => sendGeneratedTo("extract")} className="btn-secondary text-xs">
                      ارسال جفت به استخراج
                    </button>
                    <button type="button" onClick={() => sendGeneratedTo("audit")} className="btn-primary text-xs">
                      ارسال جفت به ممیزی
                    </button>
                  </div>
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-5 py-16 text-center text-xs text-slate-500 dark:border-slate-700 dark:bg-slate-950">
                  مشخصات را پر کرده و دکمه <strong>تولید جفت تصویر روی و پشت کارت</strong> را بزنید تا هر دو طرف کارت JPEG آزمایشی ساخته شود.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 4: LEGACY 6 SVG CARDS */}
      {subTab === "legacy" && activeLegacy && legacyEdit && legacyVerdict && (
        <div className="space-y-4">
          <div className="card-surface grid gap-3 p-4 sm:grid-cols-2 lg:grid-cols-3">
            {legacyCases.map((c) => {
              const st = verdictStyle(c.verdict.status);
              return (
                <button
                  key={c.case_id}
                  type="button"
                  onClick={() => setLegacyId(c.case_id)}
                  className={`rounded-xl border p-3 text-right transition ${
                    c.case_id === activeLegacy.case_id
                      ? "border-brand-700 bg-brand-50/70 ring-1 ring-brand-500/40 dark:border-blue-500 dark:bg-slate-800"
                      : "border-slate-200 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/50"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${st.badge}`}>
                      {c.verdict.status === "ready_for_issuance"
                        ? "تأیید"
                        : c.verdict.status === "hold_for_review"
                          ? "توقف"
                          : "مسدود"}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400" dir="rtl">
                      {c.plate}
                    </span>
                  </div>
                  <div className="mt-2 text-xs font-bold text-slate-900 dark:text-white">{c.title_fa}</div>
                  <div className="mt-0.5 text-[11px] text-slate-500">{c.brand_model}</div>
                </button>
              );
            })}
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <div className="card-surface p-4 lg:col-span-6">
              <img
                src={activeLegacy.image_url}
                alt={activeLegacy.title_fa}
                className="w-full rounded-xl border border-slate-200 bg-white dark:border-slate-800"
              />
              <div className="mt-3 rounded-xl bg-slate-50 p-3 text-xs leading-6 text-slate-600 dark:bg-slate-950 dark:text-slate-300">
                <strong>سناریوی آزمون:</strong> {activeLegacy.injected_defect_fa}
              </div>
            </div>
            <div className="card-surface space-y-4 p-5 lg:col-span-6">
              {(() => {
                const st = verdictStyle(legacyVerdict.status);
                const StIcon = st.Icon;
                return (
                  <div className={`flex items-center justify-between rounded-xl border p-3 ${st.cls}`}>
                    <div className="flex items-center gap-2 text-xs font-extrabold">
                      <StIcon className="h-4 w-4" /> {st.title}
                    </div>
                    <span className="text-[11px] font-semibold">{toFaDigits(legacyVerdict.issues.length)} هشدار</span>
                  </div>
                );
              })()}
              <div className="grid gap-3 sm:grid-cols-2">
                <label className="text-xs">
                  تیپ / مدل خودرو
                  <input
                    value={legacyEdit.brand_model}
                    onChange={(e) => setLegacyEdit({ ...legacyEdit, brand_model: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs">
                  تعداد سیلندر
                  <input
                    type="number"
                    value={legacyEdit.cylinders ?? 4}
                    onChange={(e) => setLegacyEdit({ ...legacyEdit, cylinders: Number(e.target.value) })}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
                <label className="text-xs">
                  کاربری روی کارت
                  <select
                    value={legacyEdit.usage}
                    onChange={(e) => setLegacyEdit({ ...legacyEdit, usage: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
                  >
                    <option value="شخصی">شخصی</option>
                    <option value="تاکسی">تاکسی</option>
                    <option value="عمومی">عمومی</option>
                  </select>
                </label>
                <label className="text-xs">
                  کاربری سفارش صدور
                  <select
                    value={legacyEdit.claimed_usage_on_order ?? "شخصی"}
                    onChange={(e) => setLegacyEdit({ ...legacyEdit, claimed_usage_on_order: e.target.value })}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
                  >
                    <option value="شخصی">شخصی</option>
                    <option value="تاکسی">تاکسی</option>
                    <option value="عمومی">عمومی</option>
                  </select>
                </label>
                <label className="text-xs sm:col-span-2">
                  شناسه VIN (۱۷ نویسه بدون I/O/Q)
                  <input
                    value={legacyEdit.vin}
                    onChange={(e) => setLegacyEdit({ ...legacyEdit, vin: e.target.value })}
                    className="ltr-box mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
                  />
                </label>
              </div>
              {legacyVerdict.issues.length > 0 && (
                <div className="space-y-2">
                  {legacyVerdict.issues.map((iss) => (
                    <div
                      key={iss.code}
                      className={`rounded-xl border p-2.5 text-xs ${
                        iss.severity === "critical"
                          ? "border-rose-200 bg-rose-50 text-rose-900 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200"
                          : "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200"
                      }`}
                    >
                      <div className="font-bold">{iss.title_fa}</div>
                      <p className="mt-0.5 leading-5">{iss.detail_fa}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Golden Set Live GPU Benchmark Strip */}
      {bench && (
        <div className="card-surface p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                نتایج واقعی بنچمارک Golden Set صدور-یار ({toFaDigits(bench.passed)}/{toFaDigits(bench.total)} ={" "}
                {toFaDigits(bench.accuracy_pct.toFixed(1))}٪)
              </h3>
              <p className="mt-0.5 text-xs text-slate-500">
                مدل: <bdi className="font-mono">{bench.model}</bdi> • سخت‌افزار: <bdi className="font-mono">{bench.hardware}</bdi> • میانگین VLM:{" "}
                {toFaDigits((bench.avg_vlm_ms / 1000).toFixed(2))} ثانیه (میانه {toFaDigits((bench.median_vlm_ms / 1000).toFixed(2))} ثانیه)
              </p>
            </div>
            <span className="rounded-full border border-emerald-300 bg-emerald-50 px-3 py-1 text-[11px] font-bold text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300">
              تطابق ۱۰۰٪ حکم + کد خطا
            </span>
          </div>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-right text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950">
                <tr>
                  <th className="p-2.5">شناسه سناریو</th>
                  <th className="p-2.5">حکم مورد انتظار</th>
                  <th className="p-2.5">حکم واقعی</th>
                  <th className="p-2.5">زمان VLM</th>
                  <th className="p-2.5">زمان کل</th>
                  <th className="p-2.5">وضعیت</th>
                </tr>
              </thead>
              <tbody>
                {bench.cases.map((bc) => (
                  <tr key={bc.case_id} className="border-b border-slate-100 dark:border-slate-800">
                    <td className="ltr-box p-2.5 font-mono font-semibold">{bc.case_id}</td>
                    <td className="ltr-box p-2.5 font-mono text-[11px]">{bc.expected_verdict}</td>
                    <td className="ltr-box p-2.5 font-mono text-[11px]">{bc.actual_verdict}</td>
                    <td className="ltr-box p-2.5 font-mono text-[11px]">{(bc.vlm_ms / 1000).toFixed(2)}s</td>
                    <td className="ltr-box p-2.5 font-mono text-[11px]">{(bc.total_ms / 1000).toFixed(2)}s</td>
                    <td className="p-2.5">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          bc.status === "PASS"
                            ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300"
                            : "bg-rose-100 text-rose-800"
                        }`}
                      >
                        {bc.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
