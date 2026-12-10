import json
from unittest.mock import Mock, call

import pytest
from google.genai import errors, types

from optimizer import ai
from optimizer.report import render_report


TABLE = "ds_" + "a" * 32
QUALIFIED = f"optimizer_data.{TABLE}"
FRIENDLY = "customers"
DATASET = {
    "table": TABLE, "qualified": QUALIFIED, "display_name": "fixture.csv",
    "rows": 2, "friendly_name": FRIENDLY, "columns": [("id", "BIGINT")],
}
RESULTS = [
    {
        "name": f"Query {name}", "sql": f"SELECT * FROM {FRIENDLY} LIMIT 1",
        "median_ms": ms, "min_ms": ms, "max_ms": ms,
        "metrics": {"planning_ms": 0.1, "buffer_hits": 0, "buffer_reads": 0, "nodes": []},
    }
    for name, ms in (("A", 2), ("B", 3))
]
SUGGESTION = {
    "optimized_sql": f"SELECT id FROM {FRIENDLY} LIMIT 1;",
    "explanation": "Select the only column explicitly.",
    "expected_mechanism": "The execution plan may remain the same.",
    "cautions": "Verify output before use.",
    "no_safe_optimization": False,
}


def response(text):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))]
    )


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-fixture")
    monkeypatch.delenv("GEMINI_FALLBACK_MODELS", raising=False)
    client = Mock()
    client.__enter__ = Mock(return_value=client)
    client.__exit__ = Mock(return_value=False)
    factory = Mock(return_value=client)
    monkeypatch.setattr(ai.genai, "Client", factory)
    delay = Mock()
    monkeypatch.setattr(ai, "sleep", delay)
    return factory, client.models.generate_content, delay


def suggest():
    return ai.get_suggestion(TABLE, DATASET["columns"], RESULTS[0], RESULTS, friendly_name=FRIENDLY)


@pytest.mark.parametrize("fenced", [False, True])
def test_suggestion_and_schema(gemini, fenced):
    factory, generate, delay = gemini
    body = json.dumps(SUGGESTION)
    generate.return_value = response(f"```json\n{body}\n```" if fenced else body)
    assert suggest().optimized_sql == SUGGESTION["optimized_sql"].rstrip(";")
    request = generate.call_args.kwargs
    assert request["model"] == "gemini-fixture"
    assert "config" not in request
    assert all(f'"{field}"' in request["contents"] for field in SUGGESTION)
    http_options = factory.call_args.kwargs["http_options"]
    assert http_options.timeout >= 10_000
    assert http_options.retry_options.attempts == 1
    assert "test-key" not in request["contents"]
    assert TABLE not in request["contents"]
    assert '"authorized_table": "customers"' in request["contents"]
    assert '"optional_sample_rows": "not supplied"' in request["contents"]
    delay.assert_not_called()


@pytest.mark.parametrize(("body", "category"), [
    ("{invalid fixture-secret", "malformed_json"),
    (json.dumps({"optimized_sql": "fixture-secret"}), "invalid_fields"),
    (json.dumps({**SUGGESTION, "no_safe_optimization": "true"}), "invalid_fields"),
    (json.dumps({**SUGGESTION, "explanation": " "}), "invalid_fields"),
    (None, "empty_response"),
])
def test_response_failures(gemini, caplog, body, category):
    _, generate, delay = gemini
    generate.return_value = response(body)
    with pytest.raises(ai.AdvisorError):
        suggest()
    assert f"stage=response_parsing category={category}" in caplog.text
    assert "fixture-secret" not in caplog.text
    generate.assert_called_once()
    delay.assert_not_called()


@pytest.mark.parametrize("sql", ["DELETE FROM " + FRIENDLY, "SELECT * FROM another_table", "SELECT * FROM " + QUALIFIED])
def test_unsafe_sql(gemini, caplog, sql):
    _, generate, delay = gemini
    generate.return_value = response(json.dumps({**SUGGESTION, "optimized_sql": sql}))
    with pytest.raises(ai.AdvisorError, match="allowed SELECT"):
        suggest()
    assert "stage=validation category=invalid_sql" in caplog.text
    generate.assert_called_once()
    delay.assert_not_called()


def test_no_improvement(gemini):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps({
        **SUGGESTION, "optimized_sql": "", "no_safe_optimization": True,
    }))
    proposal = suggest()
    assert proposal.no_safe_optimization and not proposal.optimized_sql
    assert "No safe optimization recommended" in render_report(DATASET, RESULTS, proposal)


@pytest.mark.parametrize(("code", "category"), [(429, "rate_limit"), (503, "unavailable")])
def test_transient_retries(gemini, caplog, code, category):
    _, generate, delay = gemini
    generate.side_effect = errors.APIError(code, {"error": {"message": "fixture-secret"}})
    with pytest.raises(ai.AdvisorError):
        suggest()
    assert generate.call_count == 3
    assert delay.call_args_list == [call(0.5), call(1.0)]
    assert f"category={category}" in caplog.text and f"error_code={code}" in caplog.text
    assert "fixture-secret" not in caplog.text


def test_transient_recovers(gemini):
    _, generate, delay = gemini
    generate.side_effect = [errors.APIError(503, {}), response(json.dumps(SUGGESTION))]
    assert suggest().optimized_sql
    delay.assert_called_once_with(0.5)


@pytest.mark.parametrize(("code", "category"), [(400, "invalid_request"), (401, "authentication"), (404, "model_unavailable")])
def test_permanent_api_error(gemini, caplog, code, category):
    _, generate, delay = gemini
    generate.side_effect = errors.APIError(code, {"error": {"message": "fixture-secret"}})
    with pytest.raises(ai.AdvisorError):
        suggest()
    assert f"category={category}" in caplog.text and f"error_code={code}" in caplog.text
    assert "fixture-secret" not in caplog.text
    generate.assert_called_once()
    delay.assert_not_called()


@pytest.mark.parametrize("setting", ["GEMINI_API_KEY", "GEMINI_MODEL"])
def test_missing_configuration(gemini, monkeypatch, setting):
    factory, _, _ = gemini
    monkeypatch.delenv(setting)
    with pytest.raises(ai.AdvisorError, match=setting):
        suggest()
    factory.assert_not_called()


def advisor_dashboard(monkeypatch, compare=None):
    from io import BytesIO

    from app import create_app
    from optimizer import config, data, db, query

    monkeypatch.delenv("OPTIMIZER_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("OPTIMIZER_FRONTEND_ORIGIN", raising=False)
    monkeypatch.setattr(config, "uploader_url", lambda: "postgresql://fixture")
    monkeypatch.setattr(data, "create_dataset", lambda *_: DATASET)
    monkeypatch.setattr(db, "workspace_indexes", lambda tables: {name: [] for name in tables})
    monkeypatch.setattr(query, "compare", lambda *_args, **_kwargs: RESULTS)
    client = create_app().test_client()
    client.environ_base["HTTP_X_OPTIMIZER_CLIENT"] = "1"
    assert client.post("/api/import", data={
        "file": (BytesIO(b"id\n1\n"), "customers.csv"), "name": FRIENDLY,
    }).status_code == 200
    assert client.post("/api/compare", json={
        "queries": [result["sql"] for result in RESULTS], "runs": 1,
    }).status_code == 200
    if compare is not None:
        monkeypatch.setattr(query, "compare", compare)
    return client


def test_dashboard_suggestion_benchmark_and_failure_preserve_state(gemini, monkeypatch):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps(SUGGESTION))
    benchmark = Mock(return_value=RESULTS)
    client = advisor_dashboard(monkeypatch, benchmark)

    before = client.get("/api/workspace").json["results"]
    assert client.post("/api/advise", json={}).status_code == 400
    generate.assert_not_called()
    proposal = client.post("/api/advise", json={"consent": True}).json["suggestion"]
    assert proposal["optimized_sql"] == SUGGESTION["optimized_sql"].rstrip(";")
    assert proposal["generated_by"] == "gemini-fixture"
    benchmark.assert_not_called()

    trial = client.post("/api/trial", json={}).json["trial"]
    benchmark.assert_called_once_with([RESULTS[0]["sql"], proposal["optimized_sql"]], {FRIENDLY: TABLE}, runs=5)

    generate.return_value = response("broken response")
    failed = client.post("/api/advise", json={"consent": True})
    assert failed.status_code == 502 and "invalid or incomplete" in failed.json["error"]
    state = client.get("/api/workspace").json
    assert state["results"] == before
    assert state["suggestion"] == proposal
    assert state["trial"] == trial
    report = client.get("/api/report").get_data(as_text=True)
    assert "<code>customers</code>" in report and TABLE not in report
    assert "AI optimization proposal" in report and "Measured AI candidate median" in report


def test_dashboard_no_improvement(gemini, monkeypatch):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps({
        **SUGGESTION, "optimized_sql": "", "no_safe_optimization": True,
    }))
    client = advisor_dashboard(monkeypatch)
    suggestion = client.post("/api/advise", json={"consent": True}).json["suggestion"]
    assert suggestion["no_safe_optimization"]
    assert not suggestion["optimized_sql"]
    assert client.post("/api/trial", json={}).status_code == 400


def test_sdk_sends_plain_text_over_http(monkeypatch):
    import httpx2

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-fixture")
    client = ai.genai.Client
    seen = []

    def reply(request):
        seen.append(request)
        assert int(request.headers["X-Server-Timeout"]) >= 10
        body = json.loads(request.content)
        assert "generationConfig" not in body
        prompt = body["contents"][0]["parts"][0]["text"]
        assert "Return only a JSON object as text" in prompt
        return httpx2.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": json.dumps(SUGGESTION)}]}}],
        })

    def mock_transport(**kwargs):
        kwargs["http_options"].client_args = {"transport": httpx2.MockTransport(reply)}
        return client(**kwargs)

    monkeypatch.setattr(ai.genai, "Client", mock_transport)
    assert suggest().optimized_sql == SUGGESTION["optimized_sql"].rstrip(";")
    assert len(seen) == 1
    assert seen[0].url.path.endswith("/models/gemini-fixture:generateContent")


def test_key_error_with_http_400(gemini, caplog):
    _, generate, delay = gemini
    generate.side_effect = errors.APIError(400, {
        "error": {"details": [{"reason": "API_KEY_INVALID", "metadata": {"key": "fixture-secret"}}]},
    })
    with pytest.raises(ai.AdvisorError, match="rejected the configured key"):
        suggest()
    assert "category=authentication" in caplog.text
    assert "fixture-secret" not in caplog.text
    generate.assert_called_once()
    delay.assert_not_called()


@pytest.mark.parametrize(("status", "details", "message", "category"), [
    ("INVALID_ARGUMENT", [], "fixture-secret", "invalid_argument"),
    ("INVALID_ARGUMENT", [], "Manually set deadline 8s is too short. Minimum allowed deadline is 10s. fixture-secret", "deadline_too_short"),
    ("INVALID_ARGUMENT", [{"fieldViolations": [{"description": "fixture-secret"}]}], "", "request_fields"),
    ("INVALID_ARGUMENT", [], "Input token count exceeds limit. fixture-secret", "input_size"),
    ("FAILED_PRECONDITION", [], "User location is not supported. fixture-secret", "region"),
    ("FAILED_PRECONDITION", [{"reason": "BILLING_DISABLED"}], "fixture-secret", "billing"),
])
def test_provider_diagnostics_are_sanitized(gemini, caplog, status, details, message, category):
    _, generate, delay = gemini
    generate.side_effect = errors.APIError(400, {
        "error": {"status": status, "message": message, "details": details},
    })
    with pytest.raises(ai.AdvisorError) as failure:
        suggest()
    assert f"category={category}" in caplog.text
    assert "fixture-secret" not in caplog.text
    assert "fixture-secret" not in str(failure.value)
    generate.assert_called_once()
    delay.assert_not_called()


def test_gemini_workspace_join_uses_referenced_schemas_and_validates_query(gemini):
    _, generate, _ = gemini
    sales = "ds_" + "b" * 32
    workspace = {
        FRIENDLY: {**DATASET, "columns": [("customer_id", "BIGINT")]},
        "sales": {"table": sales, "columns": [("customer_id", "BIGINT"), ("amount", "BIGINT")], "rows": 42},
        "unrelated": {**DATASET, "table": "ds_" + "c" * 32},
    }
    query = "SELECT sum(s.amount) FROM sales s JOIN customers c USING (customer_id)"
    measured = [{**r, "sql": query} for r in RESULTS]
    generate.return_value = response(json.dumps({**SUGGESTION, "optimized_sql": query}))
    indexes = {"sales": [{"method": "btree", "key_columns": ["customer_id"]}], FRIENDLY: []}
    assert ai.get_suggestion(workspace, None, measured[0], measured, indexes=indexes).optimized_sql == query
    prompt = generate.call_args.kwargs["contents"]
    assert all(value in prompt for value in ("authorized_tables", "suggested_join_keys", "customer_id", "btree", '"rows": 42'))
    assert '"optional_sample_rows": "not supplied"' in prompt
    assert TABLE not in prompt and sales not in prompt and "unrelated" not in prompt
    generate.return_value = response(json.dumps({
        **SUGGESTION, "optimized_sql": f"SELECT * FROM sales JOIN optimizer_data.{TABLE} ON true",
    }))
    with pytest.raises(ai.AdvisorError, match="allowed SELECT"):
        ai.get_suggestion(workspace, None, measured[0], measured)


GENERATED = {
    "generated_sql": "SELECT c.id FROM customers AS c",
    "explanation": "Lists customer IDs.",
    "tables_used": ["customers"],
    "assumptions": [],
    "warnings": [],
}


@pytest.fixture
def parse_only(monkeypatch):
    from contextlib import contextmanager
    from psycopg import pq
    from optimizer import query

    conn = Mock()
    conn.info.encoding = "utf-8"
    conn.pgconn.prepare.return_value.status = pq.ExecStatus.COMMAND_OK

    @contextmanager
    def read_connection():
        yield conn

    monkeypatch.setattr(query, "read_connection", read_connection)
    return conn


def test_natural_language_single_table(gemini, parse_only):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps(GENERATED))
    generated = ai.generate_sql("List customer IDs", {FRIENDLY: DATASET})
    assert generated.generated_sql == GENERATED["generated_sql"]
    args = generate.call_args.kwargs
    assert args["config"].response_mime_type == "application/json"
    assert args["config"].response_schema is None
    assert args["config"].response_json_schema is None
    assert "List customer IDs" in args["contents"] and TABLE not in args["contents"]
    parse_only.pgconn.prepare.assert_called_once_with(
        b"", f"SELECT c.id FROM optimizer_data.{TABLE} AS c".encode(),
    )
    parse_only.execute.assert_not_called()


def test_natural_language_join(gemini, parse_only):
    _, generate, _ = gemini
    orders = "ds_" + "b" * 32
    sql = "WITH o AS (SELECT id FROM orders) SELECT c.id FROM customers c LEFT JOIN o USING (id)"
    generate.return_value = response(json.dumps({**GENERATED, "generated_sql": sql, "tables_used": ["orders", "customers"]}))
    workspace = {FRIENDLY: DATASET, "orders": {**DATASET, "table": orders}}
    generated = ai.generate_sql("Find buyers and their orders", workspace)
    assert generated.tables_used == ["customers", "orders"]
    assert b"optimizer_data." + orders.encode() in parse_only.pgconn.prepare.call_args.args[1]
    assert '"suggested_join_keys"' in generate.call_args.kwargs["contents"]


@pytest.mark.parametrize("statement", [
    "SELECT * FROM invented",
    "DELETE FROM customers",
    "SELECT pg_sleep(1) FROM customers",
    "SELECT * FROM customers; COPY customers TO STDOUT",
])
def test_natural_language_rejects_unsafe_sql_and_invented_tables(gemini, parse_only, statement):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps({**GENERATED, "generated_sql": statement}))
    with pytest.raises(ai.AdvisorError, match="allowed SELECT"):
        ai.generate_sql("List customers", {FRIENDLY: DATASET})
    parse_only.pgconn.prepare.assert_not_called()


def test_natural_language_rejects_invented_column(gemini, parse_only, monkeypatch):
    from psycopg import errors, pq
    from optimizer import query

    _, generate, _ = gemini
    generate.return_value = response(json.dumps({**GENERATED, "generated_sql": "SELECT invented FROM customers"}))
    parse_only.pgconn.prepare.return_value.status = pq.ExecStatus.FATAL_ERROR
    monkeypatch.setattr(query.errors, "error_from_result", lambda *_args, **_kwargs: errors.UndefinedColumn("private"))
    with pytest.raises(ai.AdvisorError, match="column that does not exist"):
        ai.generate_sql("List customers", {FRIENDLY: DATASET})
    parse_only.execute.assert_not_called()


@pytest.mark.parametrize("body", ["", "{broken", '{"generated_sql":"SELECT 1"}'])
def test_natural_language_invalid_response(gemini, parse_only, body):
    _, generate, _ = gemini
    generate.return_value = response(body)
    with pytest.raises(ai.AdvisorError):
        ai.generate_sql("List customers", {FRIENDLY: DATASET})
    parse_only.pgconn.prepare.assert_not_called()


def test_natural_language_clarification_and_missing_key(gemini, parse_only, monkeypatch):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps(
        {**GENERATED, "generated_sql": "", "tables_used": [], "warnings": ["Which region?"]},
    ))
    assert ai.generate_sql("Show results there", {FRIENDLY: DATASET}).warnings == ["Which region?"]
    parse_only.pgconn.prepare.assert_not_called()
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(ai.AdvisorError, match="GEMINI_API_KEY"):
        ai.generate_sql("List customers", {FRIENDLY: DATASET})
    generate.assert_called_once()


def test_generator_and_runner_keep_benchmark_state(gemini, parse_only, monkeypatch):
    from optimizer import query

    _, generate, _ = gemini
    generate.return_value = response(json.dumps(GENERATED))
    run = Mock(return_value=query.QueryPreview(["id"], [(1,)], False))
    monkeypatch.setattr(query, "run_query_preview", run)
    client = advisor_dashboard(monkeypatch)
    before = client.get("/api/workspace").json

    draft = client.post("/api/generate", json={"question": "List customers"}).json
    assert draft["generated_sql"] == GENERATED["generated_sql"]
    assert draft["explanation"] == GENERATED["explanation"]
    run.assert_not_called()

    edited = "SELECT '</script><script>bad()</script>' FROM customers"
    preview = client.post("/api/run", json={"sql": edited}).json
    run.assert_called_once_with(edited, {FRIENDLY: TABLE})
    assert preview["rows"] == [[1]]
    assert client.get("/api/workspace").json == before
    generate.assert_called_once()


def test_generator_error_stays_separate(gemini, parse_only, monkeypatch):
    _, generate, _ = gemini
    generate.return_value = response("malformed")
    client = advisor_dashboard(monkeypatch)
    before = client.get("/api/workspace").json
    failure = client.post("/api/generate", json={"question": "List customers"})
    assert failure.status_code == 502 and "invalid or incomplete" in failure.json["error"]
    assert client.get("/api/workspace").json == before


def test_generator_retries_transient_failure(gemini, parse_only):
    _, generate, delay = gemini
    generate.side_effect = [
        errors.APIError(429, {}), errors.APIError(503, {}), response(json.dumps(GENERATED)),
    ]
    assert ai.generate_sql("List customer IDs", {FRIENDLY: DATASET}).tables_used == [FRIENDLY]
    assert delay.call_args_list == [call(0.5), call(1.0)]
    parse_only.pgconn.prepare.assert_called_once()


def test_generator_handles_timeout_without_sql_validation(gemini, parse_only):
    import httpx2

    _, generate, delay = gemini
    generate.side_effect = httpx2.ReadTimeout("private response")
    with pytest.raises(ai.AdvisorError, match="Gemini timed out"):
        ai.generate_sql("List customer IDs", {FRIENDLY: DATASET})
    delay.assert_not_called()
    parse_only.pgconn.prepare.assert_not_called()


def test_advisor_returns_fresh_trial_results(gemini, monkeypatch):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps(SUGGESTION))
    slower = [{**RESULTS[0], "median_ms": 2}, {**RESULTS[1], "median_ms": 3}]
    faster = [{**RESULTS[0], "median_ms": 2}, {**RESULTS[1], "median_ms": 1}]
    client = advisor_dashboard(monkeypatch, Mock(side_effect=[slower, faster]))

    client.post("/api/advise", json={"consent": True})
    for expected in [3, 1]:
        baseline, candidate = client.post("/api/trial", json={}).json["trial"]
        assert baseline["median_ms"] == 2
        assert candidate["median_ms"] == expected


@pytest.mark.parametrize("code", [500, 503])
def test_advisor_uses_ordered_fallback_after_retries(gemini, monkeypatch, code):
    _, generate, delay = gemini
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", " gemini-fixture, backup-one, , backup-one, backup-two ")
    generate.side_effect = [errors.APIError(code, {})] * 3 + [response(json.dumps(SUGGESTION))]
    result = suggest()
    assert result.generated_by == "backup-one"
    assert "generated_by" not in result.model_dump()
    assert [entry.kwargs["model"] for entry in generate.call_args_list] == ["gemini-fixture"] * 3 + ["backup-one"]
    assert delay.call_args_list == [call(0.5), call(1.0)]


def test_generator_returns_fallback_model(gemini, parse_only, monkeypatch):
    _, generate, _ = gemini
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup")
    generate.side_effect = [errors.APIError(503, {})] * 3 + [response(json.dumps(GENERATED))]
    client = advisor_dashboard(monkeypatch)
    before = client.get("/api/workspace").json
    draft = client.post("/api/generate", json={"question": "List customers"}).json
    assert draft["generated_by"] == "backup"
    assert generate.call_args.kwargs["config"].response_mime_type == "application/json"
    parse_only.pgconn.prepare.assert_called_once()
    assert client.get("/api/workspace").json == before


def test_every_configured_model_fails(gemini, caplog, monkeypatch):
    _, generate, delay = gemini
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup-one,backup-two")
    generate.side_effect = errors.APIError(503, {"error": {"message": "private fixture"}})
    with pytest.raises(ai.AdvisorError, match="All configured Gemini models"):
        suggest()
    assert [entry.kwargs["model"] for entry in generate.call_args_list] == [
        model for model in ("gemini-fixture", "backup-one", "backup-two") for _ in range(3)
    ]
    assert delay.call_args_list == [call(0.5), call(1.0)] * 3
    assert "category=models_exhausted" in caplog.text and "private fixture" not in caplog.text


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_failure_does_not_retry_or_fall_back(gemini, monkeypatch, code):
    _, generate, delay = gemini
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup")
    generate.side_effect = errors.APIError(code, {})
    with pytest.raises(ai.AdvisorError):
        suggest()
    generate.assert_called_once()
    delay.assert_not_called()


@pytest.mark.parametrize(("retry_after", "expected_delays"), [("2", [call(2), call(2)]), ("60", [])])
def test_rate_limited_request_honors_header_and_never_switches(gemini, monkeypatch, retry_after, expected_delays):
    import httpx2

    _, generate, delay = gemini
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup")
    generate.side_effect = errors.APIError(429, {}, httpx2.Response(429, headers={"Retry-After": retry_after}))
    with pytest.raises(ai.AdvisorError, match="rate limiting"):
        suggest()
    assert [entry.kwargs["model"] for entry in generate.call_args_list] == ["gemini-fixture"] * (1 + len(expected_delays))
    assert delay.call_args_list == expected_delays


def test_quota_failure_without_retry_hint_stops(gemini, monkeypatch):
    _, generate, delay = gemini
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup")
    generate.side_effect = errors.APIError(429, {
        "error": {"details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure"}]},
    })
    with pytest.raises(ai.AdvisorError, match="rate limiting"):
        suggest()
    generate.assert_called_once()
    delay.assert_not_called()


def test_rate_limit_honors_provider_retry_info(gemini, monkeypatch):
    _, generate, delay = gemini
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup")
    generate.side_effect = [
        errors.APIError(429, {"error": {"details": [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "2.5s"},
        ]}}),
        response(json.dumps(SUGGESTION)),
    ]
    assert suggest().generated_by == "gemini-fixture"
    assert [entry.kwargs["model"] for entry in generate.call_args_list] == ["gemini-fixture"] * 2
    delay.assert_called_once_with(2.5)


def test_project_environment_is_anchored_and_keeps_exported_values(tmp_path, monkeypatch):
    from optimizer import config

    project = tmp_path / "workspace"
    project.mkdir()
    (project / ".env").write_text(
        "GEMINI_API_KEY=fixture-file-key\nGEMINI_MODEL=fixture-file-model\n"
        "GEMINI_FALLBACK_MODELS=backup-one,backup-two\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "__file__", str(project / "optimizer" / "config.py"))
    monkeypatch.setenv("GEMINI_MODEL", "fixture-exported-model")
    monkeypatch.setenv("GEMINI_API_KEY", "reset-marker")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "reset-marker")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODELS", raising=False)
    config.load_project_environment()
    models, key = ai._gemini_settings()
    assert models == ("fixture-exported-model", "backup-one", "backup-two")
    assert key == "fixture-file-key"


def test_advisor_sends_bounded_plan_summary(gemini):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps(SUGGESTION))
    nodes = [{"node": "Seq Scan", "rows": 2, "filter": "private-literal"}] * 80
    nodes.append({"node": "Hash Join", "join_type": "Left"})
    benchmark = {**RESULTS[0], "metrics": {**RESULTS[0]["metrics"], "nodes": nodes, "plan": "raw-plan-secret"}}
    ai.get_suggestion(TABLE, DATASET["columns"], benchmark, [benchmark], friendly_name=FRIENDLY)
    prompt = generate.call_args.kwargs["contents"]
    summary = json.loads(prompt.split("\nInput data:\n", 1)[1])["measurements"][0]
    assert len(summary["plan_nodes"]) == ai.MAX_PLAN_NODES
    assert summary["omitted_plan_nodes"] == len(nodes) - ai.MAX_PLAN_NODES
    assert {"node": "Hash Join", "join_type": "Left"} in summary["plan_nodes"]
    assert "private-literal" not in prompt and "raw-plan-secret" not in prompt


def test_generator_returns_sanitized_provider_diagnostic(gemini, monkeypatch):
    _, generate, _ = gemini
    generate.side_effect = errors.ServerError(503, {"error": {"message": "high demand private-fixture"}})
    client = advisor_dashboard(monkeypatch)
    before = client.get("/api/workspace").json
    failure = client.post("/api/generate", json={"question": "List customers"})
    assert failure.status_code == 502
    assert "Gemini is busy" in failure.json["error"]
    assert failure.json["diagnostic"] == "Stage: request · ServerError · HTTP 503"
    assert "private-fixture" not in failure.get_data(as_text=True)
    assert client.get("/api/workspace").json == before


@pytest.mark.parametrize("no_safe_optimization", [True, False])
def test_public_advisor_accepts_blank_details(gemini, no_safe_optimization):
    _, generate, _ = gemini
    generate.return_value = response(json.dumps({
        "optimized_sql": "" if no_safe_optimization else "SELECT order_id FROM sample_sales;",
        "explanation": " ",
        "expected_mechanism": "",
        "cautions": "",
        "no_safe_optimization": no_safe_optimization,
    }))

    result = ai.public_sample_ai("advise", {})
    assert result.no_safe_optimization == no_safe_optimization
    assert result.optimized_sql == ("" if no_safe_optimization else "SELECT order_id FROM sample_sales")
    assert result.explanation and result.expected_mechanism and result.cautions


def test_public_advisor_still_rejects_unsafe_sql_with_blank_details(gemini):
    from optimizer.query import QueryError

    _, generate, _ = gemini
    generate.return_value = response(json.dumps({
        "optimized_sql": "DELETE FROM sample_sales",
        "explanation": "",
        "expected_mechanism": "",
        "cautions": "",
        "no_safe_optimization": False,
    }))

    with pytest.raises(QueryError):
        ai.public_sample_ai("advise", {})


def test_claude_workspace_ai(monkeypatch, gemini):
    factory, _, _ = gemini
    monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-test-model")
    draft = {
        "generated_sql": "SELECT id FROM customers",
        "explanation": "Select customer IDs.",
        "tables_used": [FRIENDLY],
        "assumptions": [],
        "warnings": [],
    }

    def response_for(model_data):
        request = ai.httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        return ai.httpx2.Response(200, request=request, json={
            "model": "claude-responding-model",
            "content": [{"type": "text", "text": json.dumps(model_data)}],
        })

    post = Mock(side_effect=[response_for(SUGGESTION), response_for(draft)])
    monkeypatch.setattr(ai.httpx2, "post", post)
    monkeypatch.setattr(ai, "validate_generated_sql", lambda sql, tables: (sql, set(tables)))
    suggestion = suggest()
    generated = ai.generate_sql("List customer IDs", {FRIENDLY: DATASET})

    assert suggestion.optimized_sql == SUGGESTION["optimized_sql"].rstrip(";")
    assert generated.generated_sql == draft["generated_sql"]
    assert suggestion.generated_by == generated.generated_by == "claude-responding-model"
    assert post.call_count == 2
    for request, prompt in zip(post.call_args_list, [ai.SYSTEM_PROMPT, ai.GENERATOR_PROMPT]):
        assert request.args == ("https://api.anthropic.com/v1/messages",)
        assert request.kwargs["headers"]["x-api-key"] == "claude-test-key"
        assert request.kwargs["json"]["model"] == "claude-test-model"
        assert request.kwargs["json"]["system"] == prompt
        assert "claude-test-key" not in json.dumps(request.kwargs["json"])
    factory.assert_not_called()
