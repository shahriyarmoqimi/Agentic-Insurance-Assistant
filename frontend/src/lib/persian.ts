const FA_DIGITS = "۰۱۲۳۴۵۶۷۸۹";
const EN_DIGITS_MAP: Record<string, string> = {
  "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
  "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
  "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
  "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
};

export function toFaDigits(input: string | number | null | undefined): string {
  if (input === null || input === undefined) return "";
  return String(input).replace(/\d/g, (d) => FA_DIGITS[Number(d)]);
}

export function toEnDigits(input: string): string {
  return (input || "").replace(/[۰-۹٠-٩]/g, (ch) => EN_DIGITS_MAP[ch] ?? ch);
}

export function formatTomanFa(amount: number): string {
  const rounded = Math.round(amount || 0);
  const grouped = rounded.toLocaleString("en-US").replace(/,/g, "٬");
  return `${toFaDigits(grouped)} تومان`;
}

export function normalizeFa(text: string): string {
  return toEnDigits(text || "")
    .replace(/ي/g, "ی")
    .replace(/ك/g, "ک")
    .replace(/\u200c/g, " ")
    .replace(/٬/g, ",")
    .replace(/\s+/g, " ")
    .trim();
}

export function safeHttpsUrl(url: string | undefined | null): string {
  if (!url) return "#";
  try {
    const u = new URL(url);
    return u.protocol === "https:" ? u.toString() : "#";
  } catch {
    return "#";
  }
}

export function copyToClipboard(text: string): Promise<boolean> {
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text).then(() => true).catch(() => false);
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  const ok = document.execCommand("copy");
  document.body.removeChild(ta);
  return Promise.resolve(ok);
}

export const DOMAIN_LABELS_FA: Record<string, string> = {
  motorcycle: "موتورسیکلت",
  car_thirdparty: "شخص ثالث خودرو",
  car_body: "بیمه بدنه",
  health: "درمان تکمیلی",
  social_security: "تامین اجتماعی",
  fire: "آتش‌سوزی",
  travel: "مسافرتی",
  general: "عمومی بیمه",
};

export const ACTION_LABELS_FA: Record<string, { label: string; color: string }> = {
  answer: { label: "پاسخ خودکار", color: "status-pass" },
  escalate_sensitive: { label: "نیاز به بررسی کارشناس", color: "status-error" },
  escalate_no_evidence: { label: "نیاز به راهنمایی پشتیبانی", color: "status-warn" },
  clarify_typo: { label: "نیاز به اصلاح پرسش", color: "status-warn" },
};
