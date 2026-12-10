"""HTTP interface for the single-user SQL optimizer."""
from __future__ import annotations

import hmac
import json
import os
from collections import deque
from math import isfinite
from pathlib import Path
from threading import Lock
from time import monotonic

from flask import Flask, Response, jsonify, request, send_from_directory
from psycopg import Error as DatabaseError, errors, sql
from psycopg.rows import dict_row

from optimizer import ai, config, data, db, query
from optimizer.report import render_report


def create_app():
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False
    frontend = Path(__file__).resolve().parent / "docs"
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_FILE_BYTES + 128 * 1024
    origin = os.getenv("OPTIMIZER_FRONTEND_ORIGIN", "").rstrip("/")
    token = os.getenv("OPTIMIZER_ACCESS_TOKEN", "")
    public_ai = os.getenv("OPTIMIZER_PUBLIC_AI", "").lower() == "true"
    public_calls = deque()
    public_lock = Lock()
    if origin and not token:
        raise RuntimeError("Set OPTIMIZER_ACCESS_TOKEN before enabling a remote frontend.")

    if not token:
        app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost", "[::1]"]

    workspace = {}
    state = {}
    lock = Lock()

    @app.before_request
    def authorize():
        if not request.path.startswith("/api/"):
            return None
        incoming = request.headers.get("Origin")
        if incoming and incoming not in (origin, request.host_url.rstrip("/")):
            return {"error": "Origin is not allowed."}, 403
        if request.method == "OPTIONS":
            return "", 204
        if request.headers.get("X-Optimizer-Client") != "1":
            return {"error": "Missing application request header."}, 403
        if request.endpoint == "public_sample_ai":
            if not public_ai or not origin or incoming != origin:
                return {"error": "Public Gemini is unavailable."}, 403
            return None
        authorization = request.headers.get("Authorization", "").encode()
        if token and not hmac.compare_digest(authorization, f"Bearer {token}".encode()):
            return {"error": "Enter the backend access token."}, 401

    @app.after_request
    def response_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.vary.add("Origin")
            if origin and request.headers.get("Origin") == origin:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, X-Optimizer-Client"
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return response

    @app.get("/healthz")
    def health():
        response = {"status": "ok"}
        if revision := os.getenv("RENDER_GIT_COMMIT"):
            response["revision"] = revision
        return response

    @app.get("/")
    @app.get("/<any(styles.css, app.js):asset>")
    def index(asset="index.html"):
        return send_from_directory(frontend, asset)

    def frame_preview(frame):
        if frame is None:
            return None
        rows = json.loads(frame.head(10).to_json(orient="values", date_format="iso"))
        return {"columns": list(frame.columns), "rows": rows}

    def snapshot():
        return {
            "ai_provider": ai.workspace_provider(),
            "upload_configured": bool(config.uploader_url()),
            "tables": {
                name: {"columns": dataset["columns"], "rows": dataset["rows"], "preview": frame_preview(dataset.get("preview")),
                       "label": dataset["display_name"]}
                for name, dataset in workspace.items()
            },
            "relationships": data.suggested_relationships(workspace),
            "results": [
                {**result, "insights": query.insights(result["metrics"])}
                for result in state.get("results", [])
            ],
            "suggestion": model_data(state["suggestion"]) if "suggestion" in state else None,
            "trial": state.get("trial"),
        }

    def model_data(model):
        return {**model.model_dump(), "generated_by": model.generated_by}

    @app.post("/api/public-ai/<action>")
    def public_sample_ai(action):
        if action not in {"generate", "advise"}:
            return {"error": "Unknown operation."}, 404
        if request.content_length is None or request.content_length > 24 * 1024:
            return {"error": "This Gemini request is too large."}, 413
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return {"error": "Send a JSON object."}, 400
        if action == "generate":
            question = body.get("question")
            if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
                return {"error": "Enter a question up to 2,000 characters."}, 400
            payload = {"question": question.strip()}
        else:
            if body.get("consent") is not True:
                return {"error": "Consent is required before sharing benchmark SQL with Gemini."}, 400
            benchmarks = body.get("benchmarks")
            if not isinstance(benchmarks, list) or not 2 <= len(benchmarks) <= 5:
                return {"error": "Compare 2 to 5 sample queries first."}, 400
            measurements = []
            for entry in benchmarks:
                if not isinstance(entry, dict):
                    return {"error": "Invalid benchmark measurement."}, 400
                statement, median = entry.get("sql"), entry.get("median_ms")
                if (not isinstance(statement, str) or not 1 <= len(statement) <= 4000
                        or type(median) not in (int, float) or not 0 <= median <= 30000 or not isfinite(median)):
                    return {"error": "Use sample queries up to 4,000 characters with valid benchmark timings."}, 400
                try:
                    checked = query.validate_sql(statement, {"sample_sales": "ds_" + "0" * 32})
                except query.QueryError:
                    return {"error": "Use read-only sample queries for the advisor."}, 400
                measurements.append({"sql": checked, "median_ms": median})
            payload = {"best_sql": min(measurements, key=lambda item: item["median_ms"])["sql"],
                       "measurements": measurements}
        with public_lock:
            now = monotonic()
            while public_calls and now - public_calls[0] >= 86400:
                public_calls.popleft()
            if len(public_calls) >= 30 or sum(now - called < 60 for called in public_calls) >= 4:
                return {"error": "Public Gemini has reached its shared usage limit. Try again later."}, 429
            public_calls.append(now)
        try:
            return model_data(ai.public_sample_ai(action, payload))
        except ai.AdvisorError as exc:
            if exc.stage == "configuration":
                return {"error": "Public Gemini is awaiting server setup."}, 503
            return {"error": str(exc)}, 502
        except query.QueryError:
            return {"error": "Gemini did not return a read-only sample query. Try again."}, 502

    def table_rows(name):
        with db.read_connection() as conn, conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql.SQL("SELECT * FROM {} LIMIT 10").format(
                sql.Identifier(config.SCHEMA, workspace[name]["table"])
            ))
            return cursor.fetchall()

    def upload(action):
        if action == "sample":
            name, filename = "sample_sales", "Sample sales"
            preview = data.sample_sales_preview()
        else:
            file = request.files.get("file")
            if file is None or not file.filename:
                raise data.DatasetError("Choose a CSV file.")
            filename = file.filename
            name = data.validate_table_name(request.form.get("name", data.default_table_name(filename)))
            preview = data.inspect_csv(file.stream.read(config.MAX_FILE_BYTES + 1), filename)
        if action == "inspect":
            return {"name": name, "columns": list(preview.pg_types.items()), "preview": frame_preview(preview.dataframe),
                    "rows": len(preview.dataframe)}
        if not config.uploader_url():
            raise data.DatasetError("Configure UPLOAD_DATABASE_URL to import datasets.")
        if name in workspace:
            raise data.DatasetError("That table name is already in this workspace.")
        workspace[name] = data.create_dataset(preview, filename, name)
        state.clear()
        return snapshot()

    def perform(action):
        if action == "workspace":
            return snapshot()
        if action in {"sample", "inspect", "import"}:
            return upload(action)
        if not workspace:
            raise query.QueryError("Load the sample dataset or import a CSV first.")
        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict):
            raise query.QueryError("Invalid request.")
        tables = {name: dataset["table"] for name, dataset in workspace.items()}
        if action in {"delete", "preview"}:
            name = body.get("name")
            if not isinstance(name, str) or name not in tables:
                raise data.DatasetError("Choose a workspace table.")
            if action == "preview":
                rows = table_rows(name)
                columns = [column for column, _ in workspace[name]["columns"]]
                return {"columns": columns, "rows": [[row[column] for column in columns] for row in rows]}
            if body.get("confirmed") is not True:
                raise data.DatasetError("Confirm table deletion first.")
            data.remove_dataset(tables[name])
            del workspace[name]
            state.clear()
            return snapshot()
        if action == "generate":
            question = body.get("question")
            if not isinstance(question, str) or not question.strip() or len(question) > 2000:
                raise query.QueryError("Enter a question up to 2,000 characters.")
            return model_data(ai.generate_sql(question, workspace))
        if action == "run":
            statement = body.get("sql")
            if not isinstance(statement, str):
                raise query.QueryError("Enter one read-only SELECT.")
            preview = query.run_query_preview(statement, tables)
            return {"columns": preview.columns, "rows": preview.rows, "truncated": preview.truncated}
        if action == "compare":
            statements, runs = body.get("queries"), body.get("runs")
            if not isinstance(statements, list) or not all(isinstance(item, str) for item in statements):
                raise query.QueryError("Enter 2 to 5 SELECT queries.")
            if type(runs) is not int:
                raise query.QueryError("Benchmarks must use 1 or 5 runs.")
            results = query.compare(statements, tables, runs=runs)
            state.clear()
            state["results"] = results
            return snapshot()
        results = state.get("results")
        if not results:
            raise query.QueryError("Run a comparison first.")
        best = min(results, key=lambda result: result["median_ms"])
        if action == "advise":
            if body.get("consent") is not True:
                raise query.QueryError(f"Consent is required to share benchmark context with {ai.workspace_provider()}.")
            sample = body.get("sample")
            samples = None
            if sample is not None:
                if not isinstance(sample, str) or sample not in tables:
                    raise query.QueryError("Choose a workspace table to sample.")
                samples = {sample: table_rows(sample)}
            try:
                indexes = db.workspace_indexes(tables)
            except (DatabaseError, db.ReaderConfigurationError):
                indexes = None
            state["suggestion"] = ai.get_suggestion(workspace, None, best, results, samples, indexes=indexes)
            state.pop("trial", None)
            return snapshot()
        if action == "trial":
            suggestion = state.get("suggestion")
            if not suggestion or suggestion.no_safe_optimization:
                raise query.QueryError("Request an optimization candidate first.")
            state["trial"] = query.compare([best["sql"], suggestion.optimized_sql], tables, runs=5)
            return snapshot()
        baseline, candidate = state.get("trial") or (None, None)
        report = render_report(next(iter(workspace.values())), results, state.get("suggestion"), candidate,
                               workspace=workspace, ai_baseline=baseline)
        return Response(report, mimetype="text/html", headers={
            "Content-Disposition": 'attachment; filename="sql_optimization_report.html"',
        })

    @app.route("/api/<action>", methods=["GET", "POST"])
    def api(action):
        reads = {"workspace", "report"}
        writes = {"sample", "inspect", "import", "delete", "preview", "generate", "run", "compare", "advise", "trial"}
        actions = reads if request.method == "GET" else writes
        if action not in actions:
            return {"error": "Unknown operation."}, 404
        try:
            with lock:
                result = perform(action)
                return result if isinstance(result, Response) else jsonify(result)
        except ai.AdvisorError as exc:
            return {"error": str(exc), "diagnostic": exc.diagnostic}, 502
        except (data.DatasetError, query.QueryError, db.ReaderConfigurationError) as exc:
            return {"error": str(exc)}, 400
        except errors.QueryCanceled:
            return {"error": "PostgreSQL timed out. Try a smaller dataset or a narrower query."}, 400
        except errors.UndefinedColumn:
            return {"error": "The query references a column that does not exist."}, 400
        except DatabaseError:
            return {"error": "PostgreSQL could not complete the operation. Check the SQL and database configuration."}, 502

    @app.errorhandler(413)
    def too_large(_exc):
        return {"error": "CSV files must be 10 MB or smaller."}, 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
