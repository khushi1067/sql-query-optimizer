"use strict";

const byId = (id) => document.getElementById(id);
const application = byId("application");
const connection = byId("connection");
const status = byId("status");
let endpoint = "";
let token = "";
let workspace = {};
let uploadConfigured = false;
let activeDataset = null;
let dashboard = null;
let showBenchmark = false;
let pending = false;
const onPages = location.hostname.endsWith(".github.io");
const browserMode = onPages;
let sampleWorker;
let browserState = { upload_configured: true, tables: {}, relationships: [], results: [] };
const browserFiles = new Map();

async function runInBrowser(action, body = {}) {
  if (!sampleWorker) {
    sampleWorker = new Worker("./sample-worker.js?v=6", { type: "module" });
    if (Object.hasOwn(browserState.tables, "sample_sales")) await sendWorkerRequest("sample");
    for (const [name, file] of browserFiles) await sendWorkerRequest("import", { name, file });
  }
  return sendWorkerRequest(action, body);
}

function sendWorkerRequest(action, body = {}) {
  const worker = sampleWorker;
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => {
      worker.terminate();
      sampleWorker = null;
      reject(new Error("The database operation timed out. Try again or use a narrower query."));
    }, 30000);
    worker.onmessage = ({ data }) => {
      clearTimeout(timeout);
      if (data.error) reject(new Error(data.error));
      else resolve(data.result);
    };
    worker.onerror = () => {
      clearTimeout(timeout);
      worker.terminate();
      sampleWorker = null;
      reject(new Error("Could not load PostgreSQL in this browser. Refresh the page and try again."));
    };
    worker.postMessage({ action, ...body });
  });
}

function element(tag, value) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  return node;
}

function button(label, handler) {
  const node = element("button", label);
  node.type = "button";
  node.className = "secondary";
  node.addEventListener("click", handler);
  return node;
}

function table(columns, rows) {
  const wrapper = element("div");
  wrapper.className = "table-wrap";
  const grid = element("table");
  const header = grid.createTHead().insertRow();
  columns.forEach((column) => header.append(element("th", column)));
  const body = grid.createTBody();
  rows.forEach((row) => {
    const line = body.insertRow();
    row.forEach((value) => {
      const cell = line.insertCell();
      cell.textContent = value === null ? "NULL" : typeof value === "object" ? JSON.stringify(value) : value;
    });
  });
  wrapper.append(grid);
  return wrapper;
}

function recordTable(rows) {
  const columns = [...new Set(rows.flatMap(Object.keys))];
  return table(columns, rows.map((row) => columns.map((column) => row[column] ?? "")));
}

async function request(action, body, base = endpoint, access = token) {
  const headers = { "X-Optimizer-Client": "1" };
  if (access) headers.Authorization = `Bearer ${access}`;
  let payload = body;
  if (body !== undefined && !(body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  const response = await fetch(`${base}/api/${action}`, {
    method: body === undefined ? "GET" : "POST", headers, body: payload, redirect: "error",
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error([error.error || `Request failed (HTTP ${response.status}).`, error.diagnostic].filter(Boolean).join(" "));
  }
  return action === "report" ? response.blob() : response.json();
}

async function hostedBackendOrigin() {
  const response = await fetch("./public-ai.json", { cache: "no-store" });
  const { origin } = response.ok ? await response.json() : {};
  if (!origin) throw new Error("Public Gemini is awaiting server setup.");
  const url = new URL(origin);
  if (url.protocol !== "https:" || url.origin !== origin) {
    throw new Error("Public Gemini is awaiting server setup.");
  }
  return url.origin;
}

async function askPublicGemini(action, body) {
  return request(`public-ai/${action}`, body, await hostedBackendOrigin(), "");
}

async function operate(action, body) {
  if (!browserMode) return request(action, body);
  if (action === "sample") {
    browserState = { ...browserState, tables: { ...browserState.tables, sample_sales: await runInBrowser(action) }, results: [] };
  } else if (action === "inspect") {
    return runInBrowser(action, body);
  } else if (action === "import") {
    if (Object.hasOwn(browserState.tables, body.name)) throw new Error("That table name is already in this workspace.");
    const dataset = await runInBrowser(action, body);
    browserFiles.set(body.name, body.file);
    browserState = { ...browserState, tables: { ...browserState.tables, [body.name]: dataset }, results: [] };
  } else if (action === "delete") {
    await runInBrowser(action, body);
    browserFiles.delete(body.name);
    const tables = { ...browserState.tables };
    delete tables[body.name];
    browserState = { ...browserState, tables, results: [] };
  } else if (action === "compare") {
    browserState = { ...browserState, results: await runInBrowser(action, body), suggestion: null, trial: null };
  } else if (action === "generate") {
    return askPublicGemini(action, { question: body.question });
  } else if (action === "run") {
    return runInBrowser(action, body);
  } else if (action === "advise") {
    if (!body.consent) throw new Error("Consent is required to share benchmark context with Gemini.");
    const benchmarks = browserState.results.map(({ sql, median_ms }) => ({ sql, median_ms }));
    const suggestion = await askPublicGemini(action, { benchmarks, consent: body.consent });
    browserState = { ...browserState, suggestion, trial: null };
  } else if (action === "trial") {
    const baseline = browserState.results.reduce((best, result) => result.median_ms < best.median_ms ? result : best);
    const trial = await runInBrowser("compare", { queries: [baseline.sql, browserState.suggestion.optimized_sql], runs: 5 });
    browserState = { ...browserState, trial };
  } else if (action === "report") {
    const report = element("main");
    report.append(element("h1", "SQL Query Optimizer"),
      element("p", "PostgreSQL benchmarks measured in the browser. Result equivalence is unverified."));
    for (const result of browserState.results) {
      report.append(element("h2", result.name), element("pre", result.sql),
        element("p", `Median: ${result.median_ms} ms · Min: ${result.min_ms} ms · Max: ${result.max_ms} ms`),
        recordTable(result.metrics.nodes));
    }
    return new Blob([`<!doctype html><meta charset="utf-8"><title>SQL benchmark report</title>${report.outerHTML}`],
      { type: "text/html" });
  } else {
    throw new Error("Connect a private workspace to use this feature.");
  }
  return browserState;
}

async function task(message, run) {
  if (pending) return;
  pending = true;
  application.disabled = true;
  status.className = "";
  status.textContent = message;
  try {
    await run();
    status.textContent = "";
  } catch (error) {
    status.className = "error";
    status.textContent = error instanceof TypeError ? "Could not reach the backend. Check its URL and allowed frontend origin." : error.message;
    status.focus();
  } finally {
    pending = false;
    application.disabled = false;
  }
}

function addEditor(value) {
  const container = byId("queries");
  const label = element("label", `Query ${String.fromCharCode(65 + container.children.length)}`);
  const editor = element("textarea", value);
  editor.required = true;
  editor.spellcheck = false;
  label.append(editor);
  container.append(label);
  updateEditorButtons();
}

function updateEditorButtons() {
  const count = byId("queries").children.length;
  byId("add").disabled = count >= 5;
  byId("remove").disabled = count <= 2;
}

function tableSql(name) {
  return browserMode && name !== "sample_sales" ? `"${name}"` : name;
}

function browserRelationships(tables) {
  const datasets = Object.entries(tables);
  return datasets.flatMap(([left, dataset], index) => datasets.slice(index + 1)
    .flatMap(([right, other]) => dataset.columns
      .filter(([column, type]) => other.columns.some(([key, otherType]) => column === key && type === otherType))
      .map(([column, type]) => ({ left_table: left, right_table: right, column, type }))));
}

function openDataset(name) {
  if (!Object.hasOwn(workspace, name)) return;
  if (activeDataset !== name) {
    byId("queries").replaceChildren();
    byId("draft").hidden = true;
    byId("preview").replaceChildren();
    byId("consent").checked = false;
    byId("include-sample").checked = false;
    byId("sample-label").hidden = true;
    showBenchmark = false;
  }
  activeDataset = name;
  update(dashboard);
  requestAnimationFrame(() => byId("change-dataset").focus());
}

function update(data) {
  dashboard = data;
  const previous = Object.keys(workspace);
  workspace = data.tables;
  uploadConfigured = data.upload_configured;
  const provider = browserMode ? "Gemini" : (data.ai_provider || "Gemini");
  byId("advisor-provider").textContent = provider === "Gemini" ? "Google Gemini" : provider;
  byId("generator-provider").textContent = provider;
  const names = Object.keys(workspace);
  const membershipChanged = previous.join(",") !== names.join(",");
  if (!names.includes(activeDataset)) activeDataset = null;
  byId("dataset-start").hidden = Boolean(activeDataset);
  byId("dataset-view").hidden = !activeDataset;
  byId("workspace-link").hidden = !activeDataset;
  byId("active-dataset").textContent = activeDataset ? `Selected dataset: ${activeDataset}` : "";

  const sample = byId("sample");
  const hasSample = workspace.sample_sales?.label === "Sample sales";
  const sampleAvailable = !Object.hasOwn(workspace, "sample_sales");
  byId("include-sample-label").hidden = browserMode;
  byId("uploaded-datasets").hidden = false;
  const localUpload = browserMode && activeDataset !== "sample_sales";
  byId("generator").hidden = localUpload;
  byId("csv-ai-note").hidden = !localUpload;
  byId("browser-note").hidden = !browserMode;
  sample.disabled = !hasSample && ((!browserMode && !uploadConfigured) || !sampleAvailable);
  byId("sample-note").hidden = browserMode || hasSample || (uploadConfigured && sampleAvailable);
  byId("sample-note").textContent = sampleAvailable
    ? "Dataset imports are unavailable until the backend is configured."
    : "An uploaded dataset already uses the sample_sales table name.";
  const uploaded = names.filter((name) => name !== "sample_sales" || !hasSample);
  const chooser = byId("dataset-select");
  const lastChoice = chooser.value;
  chooser.replaceChildren(...uploaded.map((name) => new Option(name, name)));
  if (uploaded.includes(lastChoice)) chooser.value = lastChoice;
  byId("choose-dataset").hidden = !uploaded.length;
  byId("uploaded-empty").hidden = Boolean(uploaded.length);
  byId("upload-help").textContent = uploadConfigured
    ? (browserMode
      ? "CSV files stay in this browser tab until you reload or close it. Limits per file are 10 MB, 50,000 rows, and 50 columns."
      : "Import CSV files up to 10 MB, 50,000 rows, and 50 columns each.")
    : "Set UPLOAD_DATABASE_URL on the backend to enable dataset imports.";
  if (membershipChanged) {
    byId("draft").hidden = true;
    byId("preview").replaceChildren();
    byId("consent").checked = false;
    byId("include-sample").checked = false;
    byId("sample-label").hidden = true;
  }
  if (!activeDataset) {
    byId("queries").replaceChildren();
    showBenchmark = false;
  } else if (!byId("queries").children.length) {
    addEditor(`SELECT * FROM ${tableSql(activeDataset)} LIMIT 100`);
    addEditor(`SELECT * FROM ${tableSql(activeDataset)} ORDER BY 1 LIMIT 100`);
  }

  const tables = byId("tables");
  const expanded = new Set(Array.from(tables.querySelectorAll("details[open]"), (item) => item.dataset.name));
  tables.replaceChildren();
  const sampleSelect = byId("sample-table");
  const selected = sampleSelect.value;
  sampleSelect.replaceChildren();
  for (const name of names) {
    const dataset = workspace[name];
    sampleSelect.add(new Option(name, name));
    const panel = element("details");
    panel.dataset.name = name;
    panel.open = expanded.has(name);
    panel.append(element("summary", `${name} · ${dataset.rows.toLocaleString()} rows · ${dataset.label}`),
      table(["Column", "PostgreSQL type"], dataset.columns));
    const preview = element("div");
    if (dataset.preview) {
      preview.append(element("p", "First 10 rows"), table(dataset.preview.columns, dataset.preview.rows));
    } else {
      preview.append(button("Load preview", () => task("Loading rows…", async () => {
        const rows = await request("preview", { name });
        preview.replaceChildren(table(rows.columns, rows.rows));
      })));
    }
    panel.append(preview);
    if (!browserMode || name !== "sample_sales") panel.append(button(`Delete ${name}`, () => {
      if (window.confirm(`Remove ${name} from this workspace?`)) {
        task("Deleting table…", async () => {
          update(await operate("delete", { name, confirmed: true }));
        });
      }
    }));
    tables.append(panel);
  }
  if (names.includes(selected)) sampleSelect.value = selected;
  byId("relationships").hidden = names.length < 2;
  const joins = browserMode ? browserRelationships(workspace) : data.relationships;
  byId("join-table").replaceChildren(joins.length ? recordTable(joins) : element("p", "No columns share a name and type."));
  const match = joins[0];
  const key = match && `"${match.column.replaceAll('"', '""')}"`;
  byId("join-example").hidden = !match;
  byId("join-example").textContent = match
    ? `SELECT * FROM ${tableSql(match.left_table)} AS a\nJOIN ${tableSql(match.right_table)} AS b ON a.${key} = b.${key}\nLIMIT 10`
    : "";
  renderResults(showBenchmark ? data : { results: [] });
}

function renderResults(data) {
  const results = data.results;
  byId("benchmark").hidden = !results.length;
  byId("advisor").hidden = !results.length || (browserMode && activeDataset !== "sample_sales");
  const target = byId("results");
  const proposal = byId("suggestion");
  target.replaceChildren();
  proposal.replaceChildren();
  if (!results.length) return;
  const times = results.map((result) => result.median_ms);
  const max = Math.max(...times);
  const best = results[times.indexOf(Math.min(...times))];
  target.append(element("p", `Fastest measured: ${best.name} · ${best.median_ms.toFixed(3)} ms`));
  for (const result of results) {
    const bar = element("div");
    bar.className = "bar-row";
    const meter = element("meter");
    meter.max = max || 1;
    meter.value = result.median_ms;
    meter.setAttribute("aria-label", `${result.name} median execution time`);
    bar.append(element("span", result.name), meter, element("span", `${result.median_ms.toFixed(3)} ms`));
    target.append(bar);
  }
  target.append(recordTable(results.map((result) => ({
    Query: result.name, "Median ms": result.median_ms, "Min ms": result.min_ms, "Max ms": result.max_ms,
    "Planning ms": result.metrics.planning_ms, "Shared hits": result.metrics.buffer_hits,
    "Shared reads": result.metrics.buffer_reads,
    "Join operations": (result.metrics.join_operations || []).map((node) => node.node).join(", "),
  }))));
  for (const result of results) {
    const plan = element("details");
    plan.append(element("summary", `${result.name} execution plan`));
    for (const observation of result.insights) plan.append(element("p", observation));
    plan.append(recordTable(result.metrics.nodes));
    target.append(plan);
  }

  const suggestion = data.suggestion;
  if (!suggestion) return;
  if (suggestion.generated_by) proposal.append(element("p", `Generated by ${suggestion.generated_by}`));
  if (suggestion.no_safe_optimization) proposal.append(element("p", "No safe optimization recommended."));
  else proposal.append(element("pre", suggestion.optimized_sql));
  for (const note of [suggestion.explanation, suggestion.expected_mechanism, suggestion.cautions]) {
    proposal.append(element("p", note));
  }
  if (suggestion.no_safe_optimization) return;
  proposal.append(button("Test AI query", () => task("Benchmarking candidate…", async () => {
    update(await operate("trial", {}));
  })));
  if (data.trial) {
    const [baseline, candidate] = data.trial;
    proposal.append(element("p", `Retested original: ${baseline.median_ms.toFixed(3)} ms · AI candidate: ${candidate.median_ms.toFixed(3)} ms`),
      element("p", candidate.median_ms < baseline.median_ms ? "The candidate was faster in this benchmark. Equivalence is unverified."
        : "The candidate was not faster in this benchmark."));
  }
}

function csvBody(file, name) {
  const body = new FormData();
  body.append("file", file);
  if (name !== undefined) body.append("name", name);
  return body;
}

byId("files").addEventListener("change", (event) => task("Inspecting CSV files…", async () => {
  const uploads = byId("uploads");
  uploads.replaceChildren();
  for (const file of event.target.files) {
    const panel = element("details");
    panel.open = true;
    panel.append(element("summary", file.name));
    uploads.append(panel);
    try {
      const preview = await operate("inspect", browserMode ? { file } : csvBody(file));
      const label = element("label", "Table name");
      const name = element("input");
      name.value = preview.name;
      name.maxLength = 40;
      label.append(name);
      const importButton = button(browserMode ? "Import CSV" : "Import into PostgreSQL", () => task("Importing dataset…", async () => {
        update(await operate("import", browserMode ? { file, name: name.value } : csvBody(file, name.value)));
        byId("dataset-select").value = name.value;
        panel.remove();
      }));
      importButton.disabled = !uploadConfigured;
      panel.append(element("p", `${preview.rows.toLocaleString()} rows`), label,
        table(preview.preview.columns, preview.preview.rows),
        table(["Column", "PostgreSQL type"], preview.columns), importButton);
    } catch (error) {
      panel.append(element("p", error.message));
    }
  }
}));

byId("sample").onclick = () => {
  if (workspace.sample_sales?.label === "Sample sales") {
    openDataset("sample_sales");
    return;
  }
  task("Loading sample sales…", async () => {
    update(await operate("sample", {}));
    openDataset("sample_sales");
  });
};
byId("choose-dataset").onsubmit = (event) => {
  event.preventDefault();
  openDataset(byId("dataset-select").value);
};
byId("change-dataset").onclick = () => {
  activeDataset = null;
  update(dashboard);
  byId(byId("choose-dataset").hidden ? "dataset-heading" : "dataset-select").focus();
};
byId("add").onclick = () => addEditor(`SELECT * FROM ${tableSql(activeDataset)} LIMIT 100`);
byId("remove").onclick = () => {
  byId("queries").lastElementChild.remove();
  updateEditorButtons();
};
byId("include-sample").onchange = (event) => { byId("sample-label").hidden = !event.target.checked; };
byId("compare-form").onsubmit = (event) => {
  event.preventDefault();
  const queries = Array.from(byId("queries").querySelectorAll("textarea"), (editor) => editor.value);
  task("Running PostgreSQL benchmarks…", async () => {
    const result = await operate("compare", { queries, runs: Number(byId("runs").value) });
    showBenchmark = true;
    update(result);
  });
};
byId("advise-form").onsubmit = (event) => {
  event.preventDefault();
  task("Requesting an optimization…", async () => update(await operate("advise", {
    consent: byId("consent").checked, sample: byId("include-sample").checked ? byId("sample-table").value : null,
  })));
};
byId("generate-form").onsubmit = (event) => {
  event.preventDefault();
  task("Generating SQL…", async () => {
    const draft = await operate("generate", { question: byId("question").value });
    const notes = [draft.generated_by && `Generated by ${draft.generated_by}`, draft.explanation,
      ...draft.assumptions.map((note) => `Assumption: ${note}`), ...draft.warnings.map((note) => `Warning: ${note}`)];
    byId("explanation").replaceChildren(...notes.filter(Boolean).map((note) => element("p", note)));
    byId("generated-sql").value = draft.generated_sql;
    byId("preview").replaceChildren();
    byId("draft").hidden = false;
    byId("generated-sql").oninput();
  });
};
byId("generated-sql").oninput = () => {
  byId("preview").replaceChildren();
  byId("copy").disabled = byId("run").disabled = !byId("generated-sql").value.trim();
};
byId("copy").onclick = () => task("Copying SQL…", () => navigator.clipboard.writeText(byId("generated-sql").value));
byId("run").onclick = () => task("Running generated SQL…", async () => {
  const rows = await operate("run", { sql: byId("generated-sql").value });
  byId("preview").replaceChildren(element("p", `${rows.truncated ? "Showing first " : ""}${rows.rows.length} rows`), table(rows.columns, rows.rows));
});
byId("report").onclick = () => task("Preparing report…", async () => {
  const url = URL.createObjectURL(await operate("report"));
  const link = element("a");
  link.href = url;
  link.download = "sql_optimization_report.html";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function connect(base, access) {
  return task("Connecting…", async () => {
    const data = await request("workspace", undefined, base, access);
    if (endpoint !== base || token !== access) {
      workspace = {};
      activeDataset = null;
      byId("queries").replaceChildren();
      byId("uploads").replaceChildren();
      byId("draft").hidden = true;
    }
    endpoint = base;
    token = access;
    byId("token").value = "";
    update(data);
    application.hidden = false;
    connection.hidden = true;
  });
}

if (onPages) {
  connection.remove();
  hostedBackendOrigin().then((origin) => {
    const link = byId("private-workspace");
    link.href = origin;
    link.hidden = false;
  }).catch(() => {
    // Browser-local features remain available without a hosted backend.
  });
  update(browserState);
  application.hidden = false;
} else {
  connection.hidden = false;
  connection.open = true;
  byId("connection-help").textContent = "Leave the URL blank to connect to the backend serving this page.";
  byId("connect-form").onsubmit = (event) => {
    event.preventDefault();
    const value = byId("endpoint").value.trim();
    if (value) {
      const url = new URL(value);
      if (url.protocol !== "https:" || url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
        status.className = "error";
        status.textContent = "Enter the HTTPS origin of the backend, without a path or credentials.";
        return;
      }
      connect(url.origin, byId("token").value);
    } else {
      connect("", byId("token").value);
    }
  };
  connect("", "");
}
