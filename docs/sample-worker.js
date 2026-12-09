import { PGlite } from "https://cdn.jsdelivr.net/npm/@electric-sql/pglite@0.6.2/dist/index.js";
import { benchmarkSample, loadSample, previewSample } from "./sample-engine.mjs";
import { importCsv, inspectCsv, quoteIdentifier, validateTableName } from "./browser-csv.mjs";

const db = new PGlite();
let sample;
let csvParser;

async function parseCsv() {
  csvParser ??= (await import("https://cdn.jsdelivr.net/npm/papaparse@5.7.1/+esm")).default;
  return csvParser.parse;
}

self.onmessage = async ({ data: { action, queries, runs, sql, file, name } }) => {
  try {
    let result;
    if (action === "sample") result = sample ??= await loadSample(db);
    else if (action === "compare") result = await benchmarkSample(db, queries, runs);
    else if (action === "run") result = await previewSample(db, sql);
    else if (action === "inspect") result = (await inspectCsv(file, await parseCsv())).preview;
    else if (action === "import") result = await importCsv(db, file, name, await parseCsv());
    else if (action === "delete") {
      validateTableName(name);
      await db.exec(`DROP TABLE public.${quoteIdentifier(name)}`);
    }
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
