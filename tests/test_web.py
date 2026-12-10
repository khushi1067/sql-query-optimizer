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


def test_public_sample_claude_is_origin_scoped_and_rate_limited(monkeypatch):
    from unittest.mock import Mock

    from optimizer import ai

    origin = "https://owner.github.io"
    monkeypatch.setenv("OPTIMIZER_FRONTEND_ORIGIN", origin)
    monkeypatch.setenv("OPTIMIZER_ACCESS_TOKEN", "private-token")
    model = Mock(return_value=ai.GeneratedQuery(
        generated_sql="SELECT region FROM sample_sales", explanation="List regions",
        tables_used=["sample_sales"], assumptions=[], warnings=[],
    ))
    monkeypatch.setattr(ai, "public_sample_ai", model)
    client = create_app().test_client()
    headers = {"Origin": origin, "X-Optimizer-Client": "1"}
    route = "/api/public-ai/generate"
    body = {"question": "Show regions", "schema": "ignored"}
    assert client.post(route, headers={"X-Optimizer-Client": "1"}, json=body).status_code == 403
    assert client.post("/api/generate", headers=headers, json=body).status_code == 401
    assert client.post("/api/public-ai/advise", headers=headers, json={}).status_code == 400
    for _ in range(4):
        response = client.post(route, headers=headers, json=body)
        assert response.status_code == 200
        assert response.headers["Access-Control-Allow-Origin"] == origin
        assert response.json["generated_sql"] == "SELECT region FROM sample_sales"
    model.assert_called_with("generate", {"question": "Show regions"})
    assert client.post(route, headers=headers, json=body).status_code == 429
    assert model.call_count == 4
