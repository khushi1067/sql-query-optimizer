# SQL Query Optimizer

A **lightweight HTML, CSS, and JavaScript interface with a Flask backend** that loads built-in sample sales or user CSVs into Neon PostgreSQL, benchmarks 2–5 user-written `SELECT` queries with real `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` measurements, and offers an **optional AI Optimization Advisor** that proposes a SQL rewrite and lets you benchmark it.

## Features

- CSV import (up to 10 MB, 50,000 rows, 50 columns), preview and inferred PostgreSQL types
- Built-in fictional sales dataset with 5,000 orders and editable starter queries
- Five-run, alternating-order PostgreSQL benchmarking with median, min/max, planning time and buffer statistics
- Execution-plan tree inspection and conservative performance insights
- AI suggestion (Claude or Gemini API) informed by SQL, schema, execution-plan nodes and real timings
- Explicit consent before sharing SQL/metadata; optional sample rows, off by default
- Benchmark the AI suggestion before accepting any improvement claim
- Download standalone HTML comparison report

## Local setup

1. Create a fresh Python virtual environment and install packages:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env`. Use a **separate Neon database** if you can. Do not reuse owner credentials for the application. For first-time setup, place your Neon owner connection in `ADMIN_DATABASE_URL` **temporarily** in `.env` (never commit it).
3. Review `scripts/provision.py`, then explicitly run:

   ```bash
   python scripts/provision.py
   python scripts/provision.py --apply
   ```

   This creates `optimizer_reader` and `optimizer_uploader` roles, dedicated `optimizer_data` schema, and appends the separate URLs to `.env`. The provisioning command will abort rather than overwrite a pre-existing role. After successful provisioning remove `ADMIN_DATABASE_URL` from `.env` and store owner credentials in a secure password manager.

4. For Claude SQL generation and optimization, set `ANTHROPIC_API_KEY` in your local `.env`. The default model is `claude-sonnet-5-5`. Set `ANTHROPIC_MODEL` to use a different model available to your key. Keep the key in the backend environment.

   When `ANTHROPIC_API_KEY` is empty, the workspace uses `GEMINI_API_KEY` and `GEMINI_MODEL`. The app validates the model's JSON response and returned SQL locally.

   The app loads `.env` from the project directory and keeps values already exported in the launching shell. Restart the backend after changing `.env`. When using Gemini, the generator and optimization advisor try `GEMINI_MODEL` first. Optionally set `GEMINI_FALLBACK_MODELS` to an ordered, comma-separated list of models available to your key. A fallback is used only after retries for HTTP 500 or 503. HTTP 429 stays on the current model and follows Google's retry guidance within a short wait limit. The dashboard identifies the responding model or shows a sanitized failure stage.

5. Run:

   ```bash
   python app.py
   ```

   Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

6. Tests:

   ```bash
   pytest -q
   ```

## GitHub Pages deployment

GitHub Pages serves the frontend files in `docs/`. On the public page, **Use Sample Data** runs PostgreSQL in your browser with PGlite and supports real sample benchmarks, execution plans, and report downloads. Each browser keeps its own temporary database. Under **Uploaded datasets**, visitors can import CSVs, preview columns, benchmark queries, and download reports. CSVs stay in the browser tab and clear on reload. With public Gemini enabled, visitors can use the SQL generator and optimization advisor on the built-in sample without entering a key. Use **Private workspace** to open the hosted Flask application for server-side CSV uploads, PostgreSQL benchmarks, and Claude or Gemini.

To deploy on Render, [create a Blueprint from this repository](https://render.com/deploy?repo=https%3A%2F%2Fgithub.com%2Fkhushi1067%2Fsql-query-optimizer). Select the Free instance and enter a Gemini API key from a Google project with billing disabled as `GEMINI_API_KEY`. The public sample and Gemini workflows need no hosted database. For private CSV uploads, add `READONLY_DATABASE_URL` and `UPLOAD_DATABASE_URL` under the Render service’s Environment settings. Put the service's verified HTTPS origin in `docs/public-ai.json` and push to publish the connection. This file contains only the public origin. For private workspaces, open the Render service URL directly and use the generated `OPTIMIZER_ACCESS_TOKEN` from Render's Environment page. To enable Claude for the private workspace, add `ANTHROPIC_API_KEY` under the existing Render service’s Environment settings and save and deploy. The key stays on Render. Public Gemini defaults to the free-tier Gemini 3.5 Flash-Lite model. Public Gemini is limited to 4 requests per minute and 30 per rolling day per server process. The counters reset when the process restarts.

For a manual deployment on another Python host:

1. Deploy this repository on a Python host with HTTPS. Install `requirements.txt` and start a single server process:

   ```bash
   waitress-serve --listen=0.0.0.0:${PORT:-8000} app:app
   ```

2. Set `READONLY_DATABASE_URL`, `UPLOAD_DATABASE_URL`, and your AI credentials as backend secrets. The public sample AI endpoint uses Gemini settings. Also set `OPTIMIZER_ACCESS_TOKEN` to a long random value and `OPTIMIZER_FRONTEND_ORIGIN` to `https://khushi1067.github.io` (or the origin of your Pages site). The origin excludes the repository path. Configure these before exposing the backend. Keep these values out of Git and the Pages files.
3. In the GitHub repository, open **Settings → Pages**. Choose **Deploy from a branch**, select **main** and **/docs**, then save. Once published, open [the project on GitHub Pages](https://khushi1067.github.io/sql-query-optimizer/) to use the public sample. To access private datasets, operators open the backend URL directly and sign in there.

The backend has one in-memory workspace shared by anyone with its access token. Use one process, share the token only with trusted operators, and expect the workspace to reset on restart. Imported PostgreSQL tables persist until explicitly deleted. Public visitors can open the Pages frontend, while backend operations require the access token.

## Usage

At startup, use **Sample data** to load or reopen `sample_sales`, or select a table under **Uploaded datasets** and click **Open dataset**. Opening a dataset shows the SQL workspace with starter queries for that table. Use **Change dataset** to return to the chooser.

Under **Uploaded datasets**, expand **Upload CSV files** to choose one or more files. Give each file a unique SQL table name and click its **Import into PostgreSQL** button. Removing a file from the uploader leaves its imported table available. Expand a workspace table to inspect its schema, preview its first ten rows, or confirm its deletion. Use **Suggested join keys** to see columns with matching names and types. These hints require checking against your data.

Use 1 to 40 lowercase letters, digits, or underscores, starting with a letter. Reserved PostgreSQL keywords and internal names are unavailable. Use `FROM customers`, `FROM optimizer_data.customers`, or an explicit alias. Qualify columns with the table name or alias, as in `customers.id` or `c.id`.

```sql
SELECT c.customer_id, sum(s.amount) AS total
FROM sales AS s
JOIN customers AS c ON c.customer_id = s.customer_id
GROUP BY c.customer_id;
```

Enter two or more queries and click **Analyze and compare**. PostgreSQL plan summaries identify join operators and their join types. To get a rewrite, consent to sharing benchmark and schema metadata, click **Ask AI to optimize**, then use **Test AI Query** to measure it before downloading the HTML report.

Use **AI SQL Generator** to draft a query in English. The selected AI provider receives the question and workspace schema metadata. The app checks the returned SQL and binds its names using PostgreSQL's parse step without running the query. Review the assumptions and edit the draft in its own SQL editor. **Copy SQL** copies the current text. **Run Generated Query** explicitly executes the draft through the restricted reader and displays up to 100 rows in a separate preview. The generator leaves the comparison editors, benchmarks, and optimization advisor state alone.

If **Load sample sales** or **Import into PostgreSQL** is disabled, check that the project has a `.env` file with the provisioned `UPLOAD_DATABASE_URL`. The backend reads `.env` and environment variables. The `.env.example` file is a template. After updating the configuration, restart the backend.

## Architecture

```mermaid
flowchart TD
  A[Browser dashboard and Flask API] --> B[CSV validator and import service]
  A --> C[AST SQL validation and PostgreSQL benchmarking]
  B --> D[(Neon PostgreSQL: optimizer_data)]
  C --> D
  C --> E[EXPLAIN JSON metrics and report]
  E --> F[Optional AI advisor using Claude or Gemini]
  F --> G[Candidate SQL validation and re-benchmark]
```

### Security model and important limitations

- The uploader can create/delete tables in `optimizer_data` only; the reader has SELECT grants on workspace tables, `default_transaction_read_only`, and application-level transaction read-only enforcement.
- AST validation rejects modifying statements, admin SQL, most functions and references outside the active workspace tables. SQL still executes only as the restricted reader. Do not mistake parser checks for complete SQL security.
- **This is a single-workspace educational prototype.** The backend access token grants access to the whole workspace. A shared read-only DB role can access other uploaded tables if their names are learned. Do not deploy to untrusted multiple users without real authentication, per-user privileges, database-enforced isolation, resource controls and a cleanup service.
- Importing another CSV leaves the existing workspace tables in place. Confirm deletion in an individual table panel to remove it. Restarting the backend can leave tables behind. Audit and remove stale `optimizer_data.ds_*` tables with a privileged administrator.
- Runtime measurements vary with cache state, background workload and dataset size; five runs do not guarantee statistical significance. Small CSV datasets may yield almost identical execution plans. SQL equivalence is **not** proven automatically.
- With consent, the advisor sends submitted SQL, bounded plan summaries, and schemas, sizes, possible join keys, and available index metadata for the relevant tables. Sharing up to ten rows from one selected table requires separate opt-in. SQL literals can contain sensitive information. Treat uploaded data as confidential and read your provider's data policies.
- Never upload secrets or personal information to a public instance. Keep `.env` outside Git.

## What it demonstrates

Python backend services, PostgreSQL DDL/DML separation, data ingestion with transactional COPY, SQL AST validation, PostgreSQL query plans, repeatable benchmarks, interactive visualization, optional AI integration and automated testing.
