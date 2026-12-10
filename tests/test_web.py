from app import create_app


def test_remote_frontend_requires_access_token(monkeypatch):
    origin = "https://owner.github.io"
    monkeypatch.setenv("OPTIMIZER_FRONTEND_ORIGIN", origin)
    monkeypatch.setenv("OPTIMIZER_ACCESS_TOKEN", "fixture-access-token")
    client = create_app().test_client()

    preflight = client.options("/api/workspace", headers={"Origin": origin})
    assert preflight.status_code == 204
    assert preflight.headers["Access-Control-Allow-Origin"] == origin
    assert "Authorization" in preflight.headers["Access-Control-Allow-Headers"]

    headers = {"X-Optimizer-Client": "1", "Origin": origin}
    assert client.get("/api/workspace", headers=headers).status_code == 401
    headers["Authorization"] = "Bearer fixture-access-token"
    allowed = client.get("/api/workspace", headers=headers)
    assert allowed.status_code == 200
    assert allowed.headers["Cache-Control"] == "no-store"
    assert allowed.json["tables"] == {}

    headers["Origin"] = "https://elsewhere.example"
    rejected = client.get("/api/workspace", headers=headers)
    assert rejected.status_code == 403
    assert "Access-Control-Allow-Origin" not in rejected.headers


def test_hosted_ai_routes_require_access_token(monkeypatch):
    monkeypatch.setenv("OPTIMIZER_ACCESS_TOKEN", "private-token")
    client = create_app().test_client()
    headers = {"X-Optimizer-Client": "1"}
    for action in ("generate", "advise"):
        assert client.post(f"/api/{action}", headers=headers, json={}).status_code == 401
