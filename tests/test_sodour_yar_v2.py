"""Comprehensive tests for integrated Sodor-Yar two-sided smart card engine (API, MCP, rules & VLM)."""

from __future__ import annotations

import asyncio
import base64
import io
import json

import httpx
from fastapi.testclient import TestClient
from PIL import Image

import bimeh_ai.api.main as api_main
import bimeh_ai.mcp_server.server as mcp_server
import bimeh_ai.sodour_yar.pipeline as sy_pipeline
from bimeh_ai.config import settings
from bimeh_ai.core.ollama_utils import is_vision_model_name, pick_best_chat_model, pick_best_vision_model
from bimeh_ai.sodour_yar.card_renderer import render_vehicle_card_pair_bytes
from bimeh_ai.sodour_yar.golden_set import load_golden_cases
from bimeh_ai.sodour_yar.normalizer import (
    classify_plate_letter,
    normalize_extracted_card,
    normalize_vehicle_type,
    normalize_year,
    parse_plate_string,
)
from bimeh_ai.sodour_yar.preprocessor import preprocess_card_pair, preprocess_image
from bimeh_ai.sodour_yar.rule_engine import evaluate_pre_issuance
from bimeh_ai.sodour_yar.schemas import DeclaredPolicyForm, ExtractedVehicleCard, PlateParts
from bimeh_ai.sodour_yar.vlm_extractor import _call_vlm, _resolve_front_plate


def _codes(discrepancies) -> set[str]:
    return {d.code for d in discrepancies}


def _plate(two: str, letter: str, three: str, iran: str) -> PlateParts:
    return PlateParts(two_digits=two, letter=letter, three_digits=three, iran_code=iran)


def _dummy_jpeg_bytes(size: tuple[int, int] = (320, 200), color=(255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


def test_model_picker_prefers_installed_laptop_models():
    installed = ["qwen3.5-9b:latest", "gemma4:12b-it-qat", "qwen2.5vl:7b"]
    assert is_vision_model_name("gemma4:12b-it-qat") is True
    assert pick_best_chat_model(installed, ["qwen3.5-9b", "qwen3.5:4b"]) == "qwen3.5-9b"
    assert pick_best_chat_model(["gemma4:12b-it-qat", "llama3:8b"], ["qwen3.5-9b"]) == "llama3:8b"
    assert pick_best_vision_model(installed, ["gemma4:12b-it-qat", "qwen2.5vl:7b"]) == "gemma4:12b-it-qat"

    available = api_main._build_available_models(installed, {})
    by_id = {m["id"]: m for m in available}
    assert by_id["gemma4:12b-it-qat"]["label_fa"] == "Gemma 4 (12B QAT)"
    assert by_id["qwen2.5vl:7b"]["label_fa"] == "Qwen 2.5-VL (7B)"


def test_legacy_inspect_vlm_sends_think_false_and_retries(monkeypatch, tmp_path):
    from bimeh_ai.tools import sodour_yar as legacy_sy

    img = tmp_path / "card.png"
    img.write_bytes(_dummy_jpeg_bytes())

    seen: list[dict] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict, text: str = ""):
            self.status_code = status_code
            self._payload = payload
            self.text = text

        def json(self):
            return self._payload

    def _fake_post(_url: str, json: dict, timeout: int):  # noqa: A002
        seen.append(dict(json))
        if "think" in json:
            return _FakeResp(400, {"error": "does not support thinking"}, "does not support thinking")
        return _FakeResp(200, {"message": {"content": '{"plate":"12ب345-66","production_year_jalali":"1401"}'}})

    monkeypatch.setattr(settings, "ollama_vlm_think", False)
    monkeypatch.setattr(legacy_sy, "fetch_ollama_tags_sync", lambda *_a, **_k: (True, ["gemma4:12b-it-qat"], {}))
    monkeypatch.setattr(legacy_sy, "ensure_model_ready", lambda *_a, **_k: None)
    monkeypatch.setattr(legacy_sy.requests, "post", _fake_post)

    verdict = legacy_sy.extract_card_with_ollama_vlm(img, case_id="t1")
    assert verdict.model_used == "gemma4:12b-it-qat"
    assert len(seen) == 2
    assert seen[0]["think"] is False
    assert seen[0]["options"]["num_ctx"] == 2048
    assert "think" not in seen[1]


def test_preprocessor_downscales_rgba_and_pair():
    buf = io.BytesIO()
    Image.new("RGBA", (1680, 1000), color=(120, 180, 220, 255)).save(buf, format="PNG")
    b64, ms = preprocess_image(buf.getvalue())
    assert ms >= 0
    decoded = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert decoded.format == "JPEG"
    assert decoded.mode == "RGB"
    assert decoded.width == settings.sodour_yar_max_image_width
    assert decoded.height == 500

    fb64, bb64, pair_ms = preprocess_card_pair(_dummy_jpeg_bytes((400, 300)), _dummy_jpeg_bytes((500, 315)))
    assert pair_ms >= 0
    assert Image.open(io.BytesIO(base64.b64decode(fb64))).size == (400, 300)
    assert Image.open(io.BytesIO(base64.b64decode(bb64))).size == (500, 315)


def test_normalizer_and_all_8_golden_rules_offline():
    assert normalize_year("مدل1401") == 1401
    assert parse_plate_string("۱۲-ت-۳۴۵-ایران-۲۲") == _plate("12", "ت", "345", "22")
    assert classify_plate_letter("ت") == "taxi"
    assert classify_plate_letter("ع") == "public"
    assert classify_plate_letter("ک") == "agricultural"
    assert classify_plate_letter("ا") == "government"
    assert classify_plate_letter("ب") is None
    for label in ("سواری-هاچ بک", "هاچ بک", "هاچبک", "سدان", "تاکسی", "سواری تاکسی", "taxi"):
        assert normalize_vehicle_type(label) == "sedan"

    golden = load_golden_cases()
    assert len(golden) == 8
    for case in golden:
        gt = dict(case["ground_truth_card"])
        if case["case_id"] == "CASE_07_BLURRY_CARD":
            card = ExtractedVehicleCard(is_readable=False, front_readable=False, back_readable=False)
        else:
            card = normalize_extracted_card({"is_readable": True, "front_readable": True, "back_readable": True, **gt})
        form = DeclaredPolicyForm(**case["declared_form"])
        verdict, issues = evaluate_pre_issuance(card, form, current_jalali_year=1405)
        assert verdict == case["expected_verdict"], f"{case['case_id']} verdict mismatch"
        assert _codes(issues) == set(case["expected_error_codes"]), f"{case['case_id']} codes mismatch"
        assert all(i.message.isascii() and i.message_fa for i in issues)

    # Single-side unreadable checks
    base_form = DeclaredPolicyForm(
        declared_plate=_plate("12", "ب", "345", "66"),
        declared_usage="personal",
        declared_model_year=1401,
        declared_vehicle_type="sedan",
        declared_discount_years=3,
        declared_discount_percent=15,
    )
    vf, if_ = evaluate_pre_issuance(
        ExtractedVehicleCard(is_readable=False, front_readable=False, back_readable=True),
        base_form,
        current_jalali_year=1405,
    )
    assert vf == "FLAG_FOR_REVIEW" and if_[0].card_value == "front_unreadable"

    vb, ib = evaluate_pre_issuance(
        ExtractedVehicleCard(is_readable=False, front_readable=True, back_readable=False),
        base_form,
        current_jalali_year=1405,
    )
    assert vb == "FLAG_FOR_REVIEW" and ib[0].card_value == "back_unreadable"


def test_resolve_front_plate_and_vlm_think_fallback(monkeypatch):
    expected = {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"}
    for sample in ("۱۲ ب ۳۴۵ ۶۶", "۱۲ ب ۳۴۵ ایران ۶۶", "۳۴۵ ب ۱۲ ۶۶", "۶۶ ۳۴۵ ب ۱۲", "۶۶ ۱۲ ب ۳۴۵"):
        assert _resolve_front_plate({"plate_raw_ltr": sample, "plate": {}}) == expected

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "does not support thinking"})
        return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _call_vlm(client, "http://localhost:11434/api/chat", "qwen2.5vl:7b", "dGVzdA==", "p", {"type": "object"}, num_predict=16)

    monkeypatch.setattr(settings, "ollama_vlm_think", False)
    assert asyncio.run(_run()) == {"ok": True}
    assert len(seen) == 2 and seen[0]["think"] is False and "think" not in seen[1]

    seen.clear()
    monkeypatch.setattr(settings, "ollama_vlm_think", None)
    assert asyncio.run(_run()) == {"ok": True}
    assert len(seen) == 1 and "think" not in seen[0]


def test_card_renderer_pair_generates_front_and_back():
    front, back = render_vehicle_card_pair_bytes(
        {
            "plate": {"two_digits": "44", "letter": "ت", "three_digits": "210", "iran_code": "11"},
            "vehicle_type": "سواری",
            "system": "ایران خودرو",
            "tip": "SAMAND SOREN",
            "model_year": 1400,
            "capacity": "جمعا ۵ نفر",
            "fuel": "دوگانه سوز",
            "color": "زرد",
            "vin": "NAZ91123456789034",
            "engine_number": "14800112233",
            "chassis_number": "NAZ91123456789034",
            "cabin_number": "-",
            "serial_number": "61069180247",
        },
        effects={"heavy_blur_front": True, "heavy_blur_back": False},
    )
    for raw in (front, back):
        img = Image.open(io.BytesIO(raw))
        assert img.size == (1000, 630)
        assert img.format == "JPEG"


def test_sodour_yar_v2_api_endpoints_and_aliases(monkeypatch):
    async def _fake_extract_pair(_front_b64: str, _back_b64: str, model: str | None = None):
        return (
            {
                "front_readable": True,
                "back_readable": True,
                "is_readable": True,
                "plate": {"two_digits": "۴۴", "letter": "ت", "three_digits": "۲۱۰", "iran_code": "۱۱"},
                "vin": "NAZ91123456789034",
                "vehicle_type": "سواری-هاچ بک",
                "system": "ایران خودرو",
                "tip": "SAMAND SOREN",
                "model_year": 1400,
                "capacity": "جمعا ۵ نفر",
                "fuel": "دوگانه سوز",
                "color": "زرد",
                "engine_number": "14800112233",
                "chassis_number": "NAS99999999999999",
                "cabin_number": "-",
                "serial_number": "61069180247",
            },
            18.5,
            "gemma4:12b-it-qat",
        )

    monkeypatch.setattr(sy_pipeline, "extract_card_pair_raw", _fake_extract_pair)
    monkeypatch.setattr(settings, "demo_access_key", "")
    api_main._build_guards()

    with TestClient(api_main.app) as client:
        gc = client.get("/api/v1/sodour-yar/golden-cases")
        assert gc.status_code == 200
        assert len(gc.json()) == 8

        # Generate card pair (primary + alias)
        for path in ("/api/v1/sodour-yar/generate-card", "/v1/generate-card"):
            r = client.post(
                path,
                json={"plate": {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"}},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["mime_type"] == "image/jpeg"
            assert body["front_image_base64"] and body["back_image_base64"]

        bad_gen = client.post(
            "/api/v1/sodour-yar/generate-card",
            json={"plate": {"two_digits": "1", "letter": "ب", "three_digits": "345", "iran_code": "66"}},
        )
        assert bad_gen.status_code == 400

        pair_files = {
            "front_image": ("front.jpg", _dummy_jpeg_bytes(), "image/jpeg"),
            "back_image": ("back.jpg", _dummy_jpeg_bytes(), "image/jpeg"),
        }
        for path in ("/api/v1/sodour-yar/extract", "/v1/extract"):
            r = client.post(path, files=pair_files)
            assert r.status_code == 200
            body = r.json()
            assert body["extracted_card"]["vehicle_type"] == "sedan"
            assert body["extracted_card"]["plate"]["letter"] == "ت"
            assert body["model_used"] == "gemma4:12b-it-qat"

        audit_form = {
            "declared_plate_two_digits": "44",
            "declared_plate_letter": "ت",
            "declared_plate_three_digits": "210",
            "declared_plate_iran_code": "11",
            "declared_usage": "شخصی",
            "declared_model_year": "1400",
            "declared_vehicle_type": "سواری",
            "declared_discount_years": "2",
            "declared_discount_percent": "10",
            "has_previous_policy_transfer": "false",
        }
        for path in ("/api/v1/sodour-yar/audit", "/v1/audit"):
            r = client.post(path, files=pair_files, data=audit_form)
            assert r.status_code == 200
            body = r.json()
            assert body["verdict"] == "REJECT"
            assert {"ERR_VIN_CHASSIS_MISMATCH", "ERR_PLATE_USAGE_CONFLICT"} <= _codes(
                [type("D", (), d) for d in body["discrepancies"]]
            )
            assert all(d["message_fa"] for d in body["discrepancies"])

        bad_img = client.post(
            "/api/v1/sodour-yar/audit",
            files={
                "front_image": ("bad.txt", b"not-an-image", "text/plain"),
                "back_image": ("back.jpg", _dummy_jpeg_bytes(), "image/jpeg"),
            },
            data=audit_form,
        )
        assert bad_img.status_code == 400

        eval_resp = client.post(
            "/api/v1/sodour-yar/evaluate-fields",
            json={
                "extracted_card": {
                    "is_readable": True,
                    "front_readable": True,
                    "back_readable": True,
                    "plate": {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"},
                    "vin": "NAAP03EE4HJ505980",
                    "vehicle_type": "sedan",
                    "system": "پژو",
                    "tip": "206TU3",
                    "model_year": 1401,
                    "chassis_number": "NAAP03EE4HJ505980",
                },
                "declared_form": {
                    "declared_plate": {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"},
                    "declared_usage": "personal",
                    "declared_model_year": 1401,
                    "declared_vehicle_type": "sedan",
                    "declared_discount_years": 3,
                    "declared_discount_percent": 15,
                    "has_previous_policy_transfer": False,
                },
                "current_jalali_year": 1405,
            },
        )
        assert eval_resp.status_code == 200
        assert eval_resp.json()["verdict"] == "PASS"

        pre = client.options(
            "/api/v1/sodour-yar/audit",
            headers={
                "Origin": "https://shahriyarmoqimi.github.io",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert pre.status_code == 204
        assert pre.headers.get("access-control-allow-origin") == "https://shahriyarmoqimi.github.io"
        assert pre.headers.get("access-control-allow-private-network") == "true"


def test_mcp_registers_all_11_tools_and_sodour_yar_v2(monkeypatch, tmp_path):
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in tools}
    assert {
        "bimeh.sodour_yar_health",
        "bimeh.sodour_yar_extract_card",
        "bimeh.sodour_yar_audit_pre_issuance",
    }.issubset(names)
    assert len(names) >= 11

    async def _fake_extract_pair(_front_b64: str, _back_b64: str, model: str | None = None):
        return (
            {
                "front_readable": True,
                "back_readable": True,
                "is_readable": True,
                "plate": {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"},
                "vin": "NAAP03EE4HJ505980",
                "vehicle_type": "سواری-هاچ بک",
                "system": "پژو",
                "tip": "206TU3",
                "model_year": 1401,
                "chassis_number": "NAAP03EE4HJ505980",
            },
            11.0,
            "gemma4:12b-it-qat",
        )

    monkeypatch.setattr(sy_pipeline, "extract_card_pair_raw", _fake_extract_pair)
    front_path = tmp_path / "front.jpg"
    back_path = tmp_path / "back.jpg"
    front_path.write_bytes(_dummy_jpeg_bytes())
    back_path.write_bytes(_dummy_jpeg_bytes())

    ext = asyncio.run(mcp_server.tool_sodour_yar_extract(str(front_path), str(back_path)))
    assert ext["extracted_card"]["vehicle_type"] == "sedan"
    assert ext["model_used"] == "gemma4:12b-it-qat"

    aud = asyncio.run(
        mcp_server.tool_sodour_yar_audit(
            front_image_path=str(front_path),
            back_image_path=str(back_path),
            declared_plate_two_digits="12",
            declared_plate_letter="ب",
            declared_plate_three_digits="345",
            declared_plate_iran_code="66",
            declared_usage="personal",
            declared_model_year=1401,
            declared_vehicle_type="sedan",
            declared_discount_years=3,
            declared_discount_percent=15,
        )
    )
    assert aud["verdict"] == "PASS"
