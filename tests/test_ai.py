import json
import os
from unittest.mock import Mock

import pytest
import httpx2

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


def response(text, status=200):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    content = [{"type": "text", "text": text}] if text is not None else []
    return httpx2.Response(status, request=request, json={
        "model": "claude-fixture", "content": content,
    })


@pytest.fixture
def claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-fixture")
    post = Mock()
    monkeypatch.setattr(ai.httpx2, "post", post)
    return post


def suggest():
    return ai.get_suggestion(TABLE, DATASET["columns"], RESULTS[0], RESULTS, friendly_name=FRIENDLY)


@pytest.mark.parametrize("fenced", [False, True])
def test_suggestion_and_schema(claude, fenced):
    body = json.dumps(SUGGESTION)
    claude.return_value = response(f"```json\n{body}\n```" if fenced else body)
    assert suggest().optimized_sql == SUGGESTION["optimized_sql"].rstrip(";")
    request = claude.call_args.kwargs
    body = request["json"]
    assert body["model"] == "claude-fixture"
    assert body["system"] == ai.SYSTEM_PROMPT
    contents = body["messages"][0]["content"]
    assert all(f'"{field}"' in contents for field in SUGGESTION)
    assert request["timeout"] == 30.0
    assert "test-key" not in contents
    assert TABLE not in contents
    assert '"authorized_table": "customers"' in contents
    assert '"optional_sample_rows": "not supplied"' in contents


@pytest.mark.parametrize(("body", "category"), [
    ("{invalid fixture-secret", "malformed_json"),
    (json.dumps({"optimized_sql": "fixture-secret"}), "invalid_fields"),
    (json.dumps({**SUGGESTION, "no_safe_optimization": "true"}), "invalid_fields"),
    (json.dumps({**SUGGESTION, "explanation": " "}), "invalid_fields"),
    (None, "empty_response"),
])
def test_response_failures(claude, caplog, body, category):
    claude.return_value = response(body)
    with pytest.raises(ai.AdvisorError):
        suggest()
    assert f"stage=response_parsing category={category}" in caplog.text
    assert "fixture-secret" not in caplog.text
    claude.assert_called_once()


@pytest.mark.parametrize("sql", ["DELETE FROM " + FRIENDLY, "SELECT * FROM another_table", "SELECT * FROM " + QUALIFIED])
def test_unsafe_sql(claude, caplog, sql):
    claude.return_value = response(json.dumps({**SUGGESTION, "optimized_sql": sql}))
    with pytest.raises(ai.AdvisorError, match="allowed SELECT"):
        suggest()
    assert "stage=validation category=invalid_sql" in caplog.text
    claude.assert_called_once()


def test_no_improvement(claude):
    claude.return_value = response(json.dumps({
        **SUGGESTION, "optimized_sql": "", "no_safe_optimization": True,
    }))
    proposal = suggest()
    assert proposal.no_safe_optimization and not proposal.optimized_sql
    assert "No safe optimization recommended" in render_report(DATASET, RESULTS, proposal)


@pytest.mark.parametrize(("code", "category"), [(400, "invalid_request"), (401, "authentication"), (404, "model_unavailable")])
def test_permanent_api_error(claude, caplog, code, category):
    claude.return_value = response("fixture-secret", status=code)
    with pytest.raises(ai.AdvisorError):
        suggest()
    assert f"category={category}" in caplog.text and f"error_code={code}" in caplog.text
    assert "fixture-secret" not in caplog.text
    claude.assert_called_once()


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


def test_dashboard_suggestion_benchmark_and_failure_preserve_state(claude, monkeypatch):
    claude.return_value = response(json.dumps(SUGGESTION))
    benchmark = Mock(return_value=RESULTS)
    client = advisor_dashboard(monkeypatch, benchmark)

    before = client.get("/api/workspace").json["results"]
    assert client.post("/api/advise", json={}).status_code == 400
    claude.assert_not_called()
    proposal = client.post("/api/advise", json={"consent": True}).json["suggestion"]
    assert proposal["optimized_sql"] == SUGGESTION["optimized_sql"].rstrip(";")
    assert proposal["generated_by"] == "claude-fixture"
    benchmark.assert_not_called()

    trial = client.post("/api/trial", json={}).json["trial"]
    benchmark.assert_called_once_with([RESULTS[0]["sql"], proposal["optimized_sql"]], {FRIENDLY: TABLE}, runs=5)

    claude.return_value = response("broken response")
    failed = client.post("/api/advise", json={"consent": True})
    assert failed.status_code == 502 and "invalid or incomplete" in failed.json["error"]
    state = client.get("/api/workspace").json
    assert state["results"] == before
    assert state["suggestion"] == proposal
    assert state["trial"] == trial
    report = client.get("/api/report").get_data(as_text=True)
    assert "<code>customers</code>" in report and TABLE not in report
    assert "AI optimization proposal" in report and "Measured AI candidate median" in report


def test_dashboard_no_improvement(claude, monkeypatch):
    claude.return_value = response(json.dumps({
        **SUGGESTION, "optimized_sql": "", "no_safe_optimization": True,
    }))
    client = advisor_dashboard(monkeypatch)
    suggestion = client.post("/api/advise", json={"consent": True}).json["suggestion"]
    assert suggestion["no_safe_optimization"]
    assert not suggestion["optimized_sql"]
    assert client.post("/api/trial", json={}).status_code == 400


def test_claude_workspace_join_uses_referenced_schemas_and_validates_query(claude):
    sales = "ds_" + "b" * 32
    workspace = {
        FRIENDLY: {**DATASET, "columns": [("customer_id", "BIGINT")]},
        "sales": {"table": sales, "columns": [("customer_id", "BIGINT"), ("amount", "BIGINT")], "rows": 42},
        "unrelated": {**DATASET, "table": "ds_" + "c" * 32},
    }
    query = "SELECT sum(s.amount) FROM sales s JOIN customers c USING (customer_id)"
    measured = [{**r, "sql": query} for r in RESULTS]
    claude.return_value = response(json.dumps({**SUGGESTION, "optimized_sql": query}))
    indexes = {"sales": [{"method": "btree", "key_columns": ["customer_id"]}], FRIENDLY: []}
    assert ai.get_suggestion(workspace, None, measured[0], measured, indexes=indexes).optimized_sql == query
    prompt = claude.call_args.kwargs["json"]["messages"][0]["content"]
    assert all(value in prompt for value in ("authorized_tables", "suggested_join_keys", "customer_id", "btree", '"rows": 42'))
    assert '"optional_sample_rows": "not supplied"' in prompt
    assert TABLE not in prompt and sales not in prompt and "unrelated" not in prompt
    claude.return_value = response(json.dumps({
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


def test_natural_language_single_table(claude, parse_only):
    claude.return_value = response(json.dumps(GENERATED))
    generated = ai.generate_sql("List customer IDs", {FRIENDLY: DATASET})
    assert generated.generated_sql == GENERATED["generated_sql"]
    body = claude.call_args.kwargs["json"]
    assert body["system"] == ai.GENERATOR_PROMPT
    contents = body["messages"][0]["content"]
    assert "List customer IDs" in contents and TABLE not in contents
    parse_only.pgconn.prepare.assert_called_once_with(
        b"", f"SELECT c.id FROM optimizer_data.{TABLE} AS c".encode(),
    )
    parse_only.execute.assert_not_called()


def test_natural_language_join(claude, parse_only):
    orders = "ds_" + "b" * 32
    sql = "WITH o AS (SELECT id FROM orders) SELECT c.id FROM customers c LEFT JOIN o USING (id)"
    claude.return_value = response(json.dumps({**GENERATED, "generated_sql": sql, "tables_used": ["orders", "customers"]}))
    workspace = {FRIENDLY: DATASET, "orders": {**DATASET, "table": orders}}
    generated = ai.generate_sql("Find buyers and their orders", workspace)
    assert generated.tables_used == ["customers", "orders"]
    assert b"optimizer_data." + orders.encode() in parse_only.pgconn.prepare.call_args.args[1]
    assert '"suggested_join_keys"' in claude.call_args.kwargs["json"]["messages"][0]["content"]


@pytest.mark.parametrize("statement", [
    "SELECT * FROM invented",
    "DELETE FROM customers",
    "SELECT pg_sleep(1) FROM customers",
    "SELECT * FROM customers; COPY customers TO STDOUT",
])
def test_natural_language_rejects_unsafe_sql_and_invented_tables(claude, parse_only, statement):
    claude.return_value = response(json.dumps({**GENERATED, "generated_sql": statement}))
    with pytest.raises(ai.AdvisorError, match="allowed SELECT"):
        ai.generate_sql("List customers", {FRIENDLY: DATASET})
    parse_only.pgconn.prepare.assert_not_called()


def test_natural_language_rejects_invented_column(claude, parse_only, monkeypatch):
    from psycopg import errors, pq
    from optimizer import query

    claude.return_value = response(json.dumps({**GENERATED, "generated_sql": "SELECT invented FROM customers"}))
    parse_only.pgconn.prepare.return_value.status = pq.ExecStatus.FATAL_ERROR
    monkeypatch.setattr(query.errors, "error_from_result", lambda *_args, **_kwargs: errors.UndefinedColumn("private"))
    with pytest.raises(ai.AdvisorError, match="column that does not exist"):
        ai.generate_sql("List customers", {FRIENDLY: DATASET})
    parse_only.execute.assert_not_called()


@pytest.mark.parametrize("body", ["", "{broken", '{"generated_sql":"SELECT 1"}'])
def test_natural_language_invalid_response(claude, parse_only, body):
    claude.return_value = response(body)
    with pytest.raises(ai.AdvisorError):
        ai.generate_sql("List customers", {FRIENDLY: DATASET})
    parse_only.pgconn.prepare.assert_not_called()


def test_natural_language_clarification_and_missing_key(claude, parse_only, monkeypatch):
    claude.return_value = response(json.dumps(
        {**GENERATED, "generated_sql": "", "tables_used": [], "warnings": ["Which region?"]},
    ))
    assert ai.generate_sql("Show results there", {FRIENDLY: DATASET}).warnings == ["Which region?"]
    parse_only.pgconn.prepare.assert_not_called()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ai.AdvisorError, match="ANTHROPIC_API_KEY"):
        ai.generate_sql("List customers", {FRIENDLY: DATASET})
    claude.assert_called_once()


def test_generator_and_runner_keep_benchmark_state(claude, parse_only, monkeypatch):
    from optimizer import query

    claude.return_value = response(json.dumps(GENERATED))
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
    claude.assert_called_once()


def test_generator_error_stays_separate(claude, parse_only, monkeypatch):
    claude.return_value = response("malformed")
    client = advisor_dashboard(monkeypatch)
    before = client.get("/api/workspace").json
    failure = client.post("/api/generate", json={"question": "List customers"})
    assert failure.status_code == 502 and "invalid or incomplete" in failure.json["error"]
    assert client.get("/api/workspace").json == before


def test_generator_handles_timeout_without_sql_validation(claude, parse_only):
    claude.side_effect = httpx2.ReadTimeout("private response")
    with pytest.raises(ai.AdvisorError, match="Claude timed out"):
        ai.generate_sql("List customer IDs", {FRIENDLY: DATASET})
    parse_only.pgconn.prepare.assert_not_called()


def test_advisor_returns_fresh_trial_results(claude, monkeypatch):
    claude.return_value = response(json.dumps(SUGGESTION))
    slower = [{**RESULTS[0], "median_ms": 2}, {**RESULTS[1], "median_ms": 3}]
    faster = [{**RESULTS[0], "median_ms": 2}, {**RESULTS[1], "median_ms": 1}]
    client = advisor_dashboard(monkeypatch, Mock(side_effect=[slower, faster]))

    client.post("/api/advise", json={"consent": True})
    for expected in [3, 1]:
        baseline, candidate = client.post("/api/trial", json={}).json["trial"]
        assert baseline["median_ms"] == 2
        assert candidate["median_ms"] == expected


def test_project_environment_is_anchored_and_keeps_exported_values(tmp_path, monkeypatch):
    from optimizer import config

    project = tmp_path / "workspace"
    project.mkdir()
    (project / ".env").write_text(
        "ANTHROPIC_API_KEY=fixture-file-key\nANTHROPIC_MODEL=fixture-file-model\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "__file__", str(project / "optimizer" / "config.py"))
    monkeypatch.setenv("ANTHROPIC_MODEL", "fixture-exported-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "reset-marker")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config.load_project_environment()
    assert os.environ["ANTHROPIC_MODEL"] == "fixture-exported-model"
    assert os.environ["ANTHROPIC_API_KEY"] == "fixture-file-key"


def test_advisor_sends_bounded_plan_summary(claude):
    claude.return_value = response(json.dumps(SUGGESTION))
    nodes = [{"node": "Seq Scan", "rows": 2, "filter": "private-literal"}] * 80
    nodes.append({"node": "Hash Join", "join_type": "Left"})
    benchmark = {**RESULTS[0], "metrics": {**RESULTS[0]["metrics"], "nodes": nodes, "plan": "raw-plan-secret"}}
    ai.get_suggestion(TABLE, DATASET["columns"], benchmark, [benchmark], friendly_name=FRIENDLY)
    prompt = claude.call_args.kwargs["json"]["messages"][0]["content"]
    summary = json.loads(prompt.split("\nInput data:\n", 1)[1])["measurements"][0]
    assert len(summary["plan_nodes"]) == ai.MAX_PLAN_NODES
    assert summary["omitted_plan_nodes"] == len(nodes) - ai.MAX_PLAN_NODES
    assert {"node": "Hash Join", "join_type": "Left"} in summary["plan_nodes"]
    assert "private-literal" not in prompt and "raw-plan-secret" not in prompt


def test_generator_returns_sanitized_provider_diagnostic(claude, monkeypatch):
    claude.return_value = response("private-fixture", status=503)
    client = advisor_dashboard(monkeypatch)
    before = client.get("/api/workspace").json
    failure = client.post("/api/generate", json={"question": "List customers"})
    assert failure.status_code == 502
    assert "Claude could not complete" in failure.json["error"]
    assert failure.json["diagnostic"] == "Stage: request · HTTPStatusError · HTTP 503"
    assert "private-fixture" not in failure.get_data(as_text=True)
    assert client.get("/api/workspace").json == before


def test_claude_workspace_ai(monkeypatch):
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


def test_public_sample_claude_validates_sql_without_a_database(claude, monkeypatch):
    from optimizer import query

    read_connection = Mock(side_effect=AssertionError("Public sample should not connect to PostgreSQL"))
    monkeypatch.setattr(query, "read_connection", read_connection)
    sql = "SELECT region FROM sample_sales"
    claude.side_effect = [
        response(json.dumps({**GENERATED, "generated_sql": sql, "tables_used": ["sample_sales"]})),
        response(json.dumps({**SUGGESTION, "optimized_sql": sql})),
        response(json.dumps({**SUGGESTION, "optimized_sql": "SELECT id FROM customers"})),
    ]
    assert ai.public_sample_ai("generate", {"question": "List regions"}).generated_sql == sql
    assert ai.public_sample_ai("advise", {"best_sql": sql}).optimized_sql == sql
    with pytest.raises(query.QueryError):
        ai.public_sample_ai("advise", {"best_sql": sql})
    assert claude.call_args.kwargs["json"]["max_tokens"] == 2048
    read_connection.assert_not_called()
