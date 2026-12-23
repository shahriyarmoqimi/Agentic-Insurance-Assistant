"""YAML-driven dynamic domain taxonomy, branch-directory filter, and CTA resolver (zero hardcoded post IDs)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from bimeh_ai.config import settings
from bimeh_ai.core.persian import normalize_persian


@dataclass(frozen=True)
class TaxonomyConfig:
    raw: dict[str, Any]
    allowed_ctas: dict[str, dict[str, str]]
    domains: dict[str, dict[str, Any]]
    intent_keywords: dict[str, list[str]]
    branch_patterns: dict[str, list[str]]

    @property
    def allowed_urls(self) -> dict[str, str]:
        return {cfg["url"]: cfg["label_fa"] for cfg in self.allowed_ctas.values()}

    def domain_label_fa(self, domain: str) -> str:
        return str(self.domains.get(domain, {}).get("label_fa", domain))

    def excluded_domains(self, domain: str) -> list[str]:
        return list(self.domains.get(domain, {}).get("excludes", []))

    def is_branch_directory(self, title: str, url: str) -> bool:
        u = (url or "").lower()
        t = normalize_persian(title or "")
        excl = self.branch_patterns.get("url_exclude_substrings", [])
        if not any(ex in u for ex in excl):
            if any(pat in u for pat in self.branch_patterns.get("url_substrings", [])):
                return True
        return any(normalize_persian(pat) in t for pat in self.branch_patterns.get("title_substrings", []))

    def classify_domain(self, text: str, *, fallback_title: str = "") -> tuple[str, float]:
        """Weighted keyword scoring returning (domain_scope, confidence 0..1) with compound-noun masking."""
        import re

        text_n = normalize_persian(text, expand_colloquial=True).lower()
        title_n = normalize_persian(fallback_title, expand_colloquial=True).lower()

        _non_vehicle_compounds = (
            r"ماشین\s*(?:لباسشویی|لباس\s*شویی|ظرفشویی|ظرف\s*شویی|حساب|اصلاح|خیاطی|چمن\s*زنی|نان\s*وایی|تحریر)",
            r"موتور\s*(?:آسانسور|اسانسور|یخچال|برق|آب|اب|کولر|پمپ|لباسشویی|ظرفشویی|جستجو|خانه|ژنراتور)",
        )
        text_masked = text_n
        for pat in _non_vehicle_compounds:
            text_masked = re.sub(pat, " [وسیله_برقی] ", text_masked)

        text_no_simile = re.sub(
            r"(?:مثل|مانند|شبیه)\s+(?:یک\s+)?(?:ماشین|خودرو|سواری|موتور(?:سیکلت|\s+سیکلت)?)",
            " ",
            text_masked,
        )

        car_is_subject = bool(
            re.search(r"(?:من\s+با\s+(?:ماشین|خودرو)|با\s+(?:ماشین|خودرو)(?:م|ام)?\s+[^.؟]{0,45}\s+با\s+موتور|ماشین(?:م|ام)?\s+[^.؟]{0,35}موتورسوار)", text_no_simile)
        )

        car_markers = ("پراید", "پژو", "سمند", "تیبا", "دنا", "ماشین", "خودرو", "سواری", "کامیون", "وانت", "بارکش", "پیکان", "سپند", "تاکسی")
        moto_count = sum(len(re.findall(m, text_no_simile)) for m in ("موتورسیکلت", "موتور", "متور", "هوندا"))
        car_count = sum(len(re.findall(re.escape(cm), text_no_simile)) for cm in car_markers)

        priority = ("fire", "motorcycle", "health", "social_security", "travel", "car_body", "car_thirdparty")
        scores: dict[str, float] = {}
        explicit_product_bonus: dict[str, tuple[str, ...]] = {
            "motorcycle": ("موتور", "متور", "موتورسیکلت", "موتور سیکلت", "موتور برقی", "هوندا کلیک", "هوندا", "گواهینامه موتور"),
            "car_body": ("بیمه بدنه", "بازدید بدنه", "بازدید آنلاین"),
            "health": ("بیمه تکمیلی", "درمان تکمیلی"),
            "travel": ("بیمه مسافرتی",),
            "fire": ("بیمه آتش سوزی", "آتش سوزی", "توانیر", "اداره برق", "قبض برق", "نوسان برق", "قطعی برق", "لوازم خانگی", "حوادث طبیعی ساختمان"),
            "social_security": ("تامین اجتماعی", "خویش فرما", "مشاغل آزاد", "سخت و زیان"),
            "car_thirdparty": ("بیمه شخص ثالث", "شخص ثالث", "بیمه ثالث"),
        }
        for dom in priority:
            kws = sorted(
                (normalize_persian(k, expand_colloquial=True).lower() for k in self.domains.get(dom, {}).get("keywords", [])),
                key=len,
                reverse=True,
            )
            matched_q: list[str] = []
            q_hits = 0.0
            for k in kws:
                if not k:
                    continue
                hay = text_n if dom == "fire" else text_masked
                if k not in hay:
                    continue
                if any(k in prev for prev in matched_q):
                    continue
                if dom == "car_thirdparty" and k in ("ماشین", "خودرو", "سواری") and k not in text_no_simile:
                    continue
                if dom == "motorcycle" and k in ("موتور", "متور", "موتورسیکلت") and k not in text_no_simile:
                    continue
                # Avoid 'کروکی' inside 'فوت' or similar short substrings
                if len(k) <= 4 and not re.search(rf"(?<![\u0600-\u06FF\u200c\w]){re.escape(k)}(?![\u0600-\u06FF\u200c\w])", hay):
                    continue
                matched_q.append(k)
                q_hits += 1.5 if len(k.split()) >= 2 else 1.0
            matched_t: list[str] = []
            t_hits = 0.0
            for k in kws:
                if not k or k not in title_n:
                    continue
                if any(k in prev for prev in matched_t):
                    continue
                matched_t.append(k)
                t_hits += 0.8 if len(k.split()) >= 2 else 0.5

            bonus_val = 9.0 if dom in ("motorcycle", "fire") else (8.5 if dom == "car_body" else 6.0)
            bonus_hay = text_n if dom == "fire" else text_masked
            has_bonus_kw = any(
                normalize_persian(p, expand_colloquial=True).lower() in bonus_hay
                for p in explicit_product_bonus.get(dom, ())
            )
            if dom == "car_body" and "بیمه بدنه" not in text_masked and "بازدید" not in text_masked:
                q_hits *= 0.25
            if dom == "motorcycle" and car_is_subject:
                has_bonus_kw = False
                q_hits *= 0.25
            if dom == "car_thirdparty" and has_bonus_kw and moto_count > 0 and car_count <= moto_count and not car_is_subject:
                has_bonus_kw = False
            # Auto-collision fire ("موقع رانندگی ... ماشین آتش گرفت ... بیمه شخص ثالث") MUST stay car_thirdparty, NOT fire (fixes Q09!)
            has_auto_collision_ctx = any(
                w in text_masked
                for w in ("تصادف", "تصادم", "رانندگی", "برخورد", "شخص ثالث", "بیمه ثالث", "مقصر", "دیه")
            ) and car_count > 0
            has_home_elec_ctx = any(
                w in text_n
                for w in ("توانیر", "اداره برق", "قبض برق", "نوسان برق", "قطعی برق", "لوازم خانگی", "آپارتمان", "واحد مسکونی", "آسانسور", "ساختمان", "منزل")
            )
            if dom == "fire" and has_auto_collision_ctx and not has_home_elec_ctx:
                has_bonus_kw = False
                q_hits *= 0.15
            if dom == "car_thirdparty" and "بیمه بدنه" in text_masked and "شخص ثالث" not in text_masked and not any(w in text_masked for w in ("کروکی", "تصادف")):
                bonus_val = 2.0
            bonus = bonus_val if has_bonus_kw else 0.0
            if q_hits > 0 or bonus > 0:
                scores[dom] = q_hits * 2.0 + t_hits + bonus
            elif t_hits > 0:
                scores[dom] = t_hits

        if not scores:
            return "general", 0.0
        best_dom = max(priority, key=lambda d: (scores.get(d, 0.0), 1 if d in ("fire", "motorcycle") else 0))
        top_score = scores[best_dom]
        total = sum(scores.values())
        return best_dom, round(min(1.0, top_score / max(total, 1e-6)), 3)

    def classify_content_type(self, title: str, url: str) -> str:
        if self.is_branch_directory(title, url):
            return "branch_directory"
        t = normalize_persian(title)
        regulatory_kw = (
            "قانون",
            "بخشنامه",
            "دستور جدید",
            "دیه",
            "کروکی",
            "بخشودگی",
            "دیرکرد",
            "راننده‌محور",
            "گواهینامه",
            "تعهدات",
            "تکمیلی",
            "مشاغل آزاد",
            "بازدید",
            "انتقال",
            "عواقب",
            "الکترونیکی",
            "کاغذزدایی",
        )
        if any(normalize_persian(k) in t for k in regulatory_kw):
            return "regulatory_guide"
        return "service_guide"

    def resolve_cta(
        self,
        domain: str,
        *,
        is_installment: bool = False,
        force_escalate: bool = False,
        is_pricing_query: bool = False,
    ) -> tuple[str, str]:
        if force_escalate and not (is_pricing_query and domain == "car_body" and "body_price" in self.allowed_ctas):
            c = self.allowed_ctas["contact"]
            return c["url"], c["label_fa"]
        if is_pricing_query and domain == "car_body" and "body_price" in self.allowed_ctas:
            c = self.allowed_ctas["body_price"]
            return c["url"], c["label_fa"]
        if is_installment and domain == "car_body" and "installment_body" in self.allowed_ctas:
            c = self.allowed_ctas["installment_body"]
            return c["url"], c["label_fa"]
        if is_installment and domain in ("car_thirdparty", "general"):
            c = self.allowed_ctas["installment_thirdparty"]
            return c["url"], c["label_fa"]
        cta_key = self.domains.get(domain, {}).get("default_cta_key", "contact")
        c = self.allowed_ctas.get(cta_key, self.allowed_ctas["contact"])
        return c["url"], c["label_fa"]


@lru_cache(maxsize=4)
def load_taxonomy(path: str | None = None) -> TaxonomyConfig:
    p = Path(path) if path else settings.taxonomy_path
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return TaxonomyConfig(
        raw=data,
        allowed_ctas=data.get("allowed_ctas", {}),
        domains=data.get("domains", {}),
        intent_keywords=data.get("intent_keywords", {}),
        branch_patterns=data.get("branch_directory_patterns", {}),
    )
