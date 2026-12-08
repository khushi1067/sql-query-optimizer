import { PGlite } from "https://cdn.jsdelivr.net/npm/@electric-sql/pglite@0.6.2/dist/index.js";
import { benchmarkSample, loadSample } from "./sample-engine.mjs";

const db = new PGlite();
let sample;

self.onmessage = async ({ data: { action, queries, runs } }) => {
  try {
    sample ??= await loadSample(db);
    const result = action === "compare" ? await benchmarkSample(db, queries, runs) : sample;
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
