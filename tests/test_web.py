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


def test_public_gemini_is_sample_only_and_rate_limited(monkeypatch):
    from unittest.mock import Mock

    from optimizer import ai

    origin = "https://owner.github.io"
    monkeypatch.setenv("OPTIMIZER_FRONTEND_ORIGIN", origin)
    monkeypatch.setenv("OPTIMIZER_ACCESS_TOKEN", "private-token")
    monkeypatch.setenv("OPTIMIZER_PUBLIC_AI", "true")
    model = Mock(return_value=ai.GeneratedQuery(
        generated_sql="SELECT * FROM sample_sales", explanation="Read the sample",
        tables_used=["sample_sales"], assumptions=[], warnings=[],
    ))
    monkeypatch.setattr(ai, "public_sample_ai", model)
    client = create_app().test_client()
    headers = {"Origin": origin, "X-Optimizer-Client": "1"}
    route = "/api/public-ai/generate"
    body = {"question": "Show sample sales", "schema": "should be ignored"}
    assert client.post(route, json=body).status_code == 403
    assert client.get("/api/workspace", headers=headers).status_code == 401
    preflight = client.options(route, headers={"Origin": origin})
    assert preflight.headers["Access-Control-Allow-Origin"] == origin

    assert client.post("/api/public-ai/advise", headers=headers, json={}).status_code == 400
    for _ in range(4):
        response = client.post(route, headers=headers, json=body)
        assert response.status_code == 200
        assert response.json["generated_sql"] == "SELECT * FROM sample_sales"
    model.assert_called_with("generate", {"question": "Show sample sales"})
    assert client.post(route, headers=headers, json=body).status_code == 429
    assert model.call_count == 4
