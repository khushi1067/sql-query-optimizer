import { PGlite } from "https://cdn.jsdelivr.net/npm/@electric-sql/pglite@0.6.2/dist/index.js";
import { benchmarkSample, loadSample, previewSample } from "./sample-engine.mjs";

const db = new PGlite();
let sample;

self.onmessage = async ({ data: { action, queries, runs, sql } }) => {
  try {
    sample ??= await loadSample(db);
    let result = sample;
    if (action === "compare") result = await benchmarkSample(db, queries, runs);
    if (action === "run") result = await previewSample(db, sql);
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
