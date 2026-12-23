"""Contract tests for FastAPI sidecar endpoints and FastMCP/MCPServer tool registration."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from bimeh_ai.api.main import app
from bimeh_ai.mcp_server.server import mcp


def test_mcp_server_registers_all_8_tools():
    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    expected = {
        "bimeh.calc_delay_penalty",
        "bimeh.verify_amnesty_window",
        "bimeh.calc_installment_plan",
        "bimeh.search_mag_hybrid",
        "bimeh.audit_article_draft",
        "bimeh.redact_iranian_pii",
        "bimeh.validate_jsonld",
        "bimeh.sodour_yar_validate_card",
    }
    assert expected.issubset(names)


def test_fastapi_sidecar_contracts():
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        a = client.post(
            "/api/v1/ask",
            json={
                "query": "موتورم از سال 98 بیمه نشده چقدر جریمه میشه؟",
                "reference_jalali": "1405/09/29",
                "use_llm": False,
            },
        )
        assert a.status_code == 200
        aj = a.json()
        assert aj["json_ld_valid"] is True
        assert aj["tool_outputs"]["calc_delay_penalty"]["payable_penalty_toman"] == 0

        d = client.post(
            "/api/v1/audit/draft",
            json={"title": "بیمه 1405", "content": "نرخ پراید 18,355 تومان است."},
        )
        assert d.status_code == 200
        assert len(d.json()["findings"]) >= 1

        llms = client.get("/api/v1/geo/llms.txt")
        assert llms.status_code == 200
        assert "bimeh.com" in llms.text

        paths = set(client.get("/openapi.json").json()["paths"].keys())
        assert {"/api/v1/health", "/api/v1/ask", "/api/v1/audit/draft", "/api/v1/sodour-yar/inspect"}.issubset(paths)


def test_public_tunnel_cors_auth_ratelimit_and_guards(monkeypatch):
    from bimeh_ai.api import main as api_main
    from bimeh_ai.config import settings

    with TestClient(app) as client:
        # Strict CORS: allowed origin reflected; untrusted origin NOT reflected
        ok_pre = client.options(
            "/api/v1/ask",
            headers={
                "Origin": "https://kia8506.github.io",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert ok_pre.status_code == 204
        assert ok_pre.headers.get("access-control-allow-origin") == "https://kia8506.github.io"
        assert ok_pre.headers.get("access-control-allow-private-network") == "true"

        bad_pre = client.options(
            "/api/v1/ask",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert bad_pre.headers.get("access-control-allow-origin") is None

        # Enable passcode + tight rate limit
        monkeypatch.setattr(settings, "demo_access_key", "secret-pass")
        monkeypatch.setattr(settings, "llm_rate_limit_per_min", 1)
        api_main._build_guards()

        # Health reports auth_required and validates X-Demo-Key
        assert client.get("/api/v1/health").json()["auth_required"] is True
        assert client.get("/api/v1/health").json()["key_valid"] is False
        h_ok = client.get("/api/v1/health", headers={"X-Demo-Key": "secret-pass"}).json()
        assert h_ok["key_valid"] is True
        assert "available_models" in h_ok
        assert "qwen3.5-9b-q4_k_m" in api_main._allowed_models()
        assert api_main._normalize_model_tag("qwen3.5-9b-q4_k_m:latest") == "qwen3.5-9b-q4_k_m"

        # Missing or wrong passcode blocks GPU call
        r_401 = client.post("/api/v1/ask", json={"query": "تست", "use_llm": True})
        assert r_401.status_code == 401

        # Unknown model blocked even with valid key
        r_400 = client.post(
            "/api/v1/ask",
            headers={"X-Demo-Key": "secret-pass"},
            json={"query": "تست بیمه", "use_llm": True, "model": "evil:latest"},
        )
        assert r_400.status_code == 400

        # Tunneled memory review blocked with 403 (both Cloudflare and generic reverse-proxy headers)
        r_403 = client.post(
            "/api/v1/memory/fakeid/review",
            headers={"X-Demo-Key": "secret-pass", "CF-Connecting-IP": "198.51.100.5"},
            json={"action": "approve"},
        )
        assert r_403.status_code == 403
        r_403_xff = client.post(
            "/api/v1/memory/fakeid/review",
            headers={"X-Demo-Key": "secret-pass", "X-Forwarded-For": "198.51.100.6, 127.0.0.1"},
            json={"action": "approve"},
        )
        assert r_403_xff.status_code == 403
        h_xff = client.get("/api/v1/health", headers={"X-Forwarded-For": "198.51.100.6"}).json()
        assert h_xff["public_tunnel"] is True

        # Rate limiter enforces per-IP limit across tunneled requests
        lim = api_main.SlidingWindowRateLimiter(1)
        assert lim.check("203.0.113.1")[0] is True
        assert lim.check("203.0.113.1")[0] is False
        assert lim.check("203.0.113.2")[0] is True


def test_render_origin_cors_and_trailing_slash_normalization():
    from bimeh_ai.config import Settings

    render_origin = "https://agentic-insurance-assistant.onrender.com"
    normalized = Settings(allowed_origins=f" {render_origin}/ , https://kia8506.github.io/ ").cors_origin_list()
    assert normalized == [render_origin, "https://kia8506.github.io"]

    with TestClient(app) as client:
        pre = client.options(
            "/api/v1/health",
            headers={
                "Origin": render_origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "X-Demo-Key, skip_zrok_interstitial",
            },
        )
        assert pre.status_code == 200
        assert pre.headers.get("access-control-allow-origin") == render_origin
        assert "skip_zrok_interstitial" in (pre.headers.get("access-control-allow-headers") or "").lower()

        pna = client.options(
            "/api/v1/sodour-yar/audit",
            headers={
                "Origin": render_origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-Demo-Key, skip_zrok_interstitial",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert pna.status_code == 204
        assert "skip_zrok_interstitial" in (pna.headers.get("access-control-allow-headers") or "").lower()

        resp = client.get("/api/v1/health", headers={"Origin": render_origin})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == render_origin
