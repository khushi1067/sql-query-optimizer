const MAX_FILE_BYTES = 10 * 1024 * 1024;
const MAX_ROWS = 50_000;
const MAX_COLUMNS = 50;

export function quoteIdentifier(name) {
  return `"${name.replaceAll('"', '""')}"`;
}

function identifier(value, fallback, limit) {
  const name = value.trim().toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "");
  if (!name) return fallback;
  return (/^[a-z]/.test(name) ? name : `${fallback}_${name}`).slice(0, limit);
}

function columnType(rows, index) {
  const values = rows.map((row) => row[index]).filter((value) => value !== "");
  if (!values.length) return "TEXT";
  if (values.every((value) => /^(true|false)$/i.test(value))) return "BOOLEAN";
  if (values.every((value) => /^-?(0|[1-9]\d{0,17})$/.test(value))) return "BIGINT";
  if (values.every((value) => /^-?(0|[1-9]\d{0,17})(\.\d{1,18})?$/.test(value))) return "NUMERIC";
  if (values.every((value) => {
    if (!/^[1-9]\d{3}-\d{2}-\d{2}$/.test(value)) return false;
    const date = new Date(value);
    return Number.isFinite(date.getTime()) && date.toISOString().slice(0, 10) === value;
  })) return "DATE";
  return "TEXT";
}

export async function inspectCsv(file, parse) {
  if (!file || !/\.csv$/i.test(file.name) || !file.size || file.size > MAX_FILE_BYTES) {
    throw new Error("Choose a nonempty CSV file up to 10 MB.");
  }
  let content;
  try {
    content = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
  } catch {
    throw new Error("Save the CSV as UTF-8 and try again.");
  }
  if (content.includes("\0")) throw new Error("The CSV contains an invalid null character.");
  const parsed = parse(content, { delimiter: ",", skipEmptyLines: true, preview: MAX_ROWS + 2 });
  const [headers, ...rows] = parsed.data;
  if (parsed.errors.length || !headers || !rows.length || headers.length > MAX_COLUMNS
      || rows.length > MAX_ROWS || rows.some((row) => row.length !== headers.length)) {
    throw new Error("Use a comma-separated CSV with a header, 1 to 50,000 rows, and up to 50 consistent columns.");
  }
  const seen = new Set();
  const columns = headers.map((header, index) => {
    const base = identifier(header, `column_${index + 1}`, 55);
    let name = base;
    for (let suffix = 2; seen.has(name); suffix++) name = `${base}_${suffix}`;
    seen.add(name);
    return [name, columnType(rows, index)];
  });
  return {
    rows,
    preview: {
      name: identifier(file.name.replace(/\.csv$/i, ""), "dataset", 40),
      label: file.name.slice(0, 100),
      rows: rows.length,
      columns,
      preview: { columns: columns.map(([name]) => name), rows: rows.slice(0, 10) },
    },
  };
}

export function validateTableName(name) {
  if (typeof name !== "string" || !/^[a-z][a-z0-9_]{0,39}$/.test(name) || name === "sample_sales") {
    throw new Error("Use 1–40 lowercase letters, digits, or underscores, starting with a letter. The sample_sales name is reserved.");
  }
}

export async function importCsv(db, file, name, parse) {
  validateTableName(name);
  const { rows, preview } = await inspectCsv(file, parse);
  const table = `public.${quoteIdentifier(name)}`;
  const columns = preview.columns.map(([column, type]) => `${quoteIdentifier(column)} ${type}`).join(", ");
  const content = rows.map((row) => row.map((value) =>
    value === "" ? "" : `"${value.replaceAll('"', '""')}"`,
  ).join(",") + "\n");
  await db.transaction(async (tx) => {
    await tx.exec(`CREATE TABLE ${table} (${columns})`);
    await tx.exec(`COPY ${table} FROM '/dev/blob' WITH (FORMAT CSV)`, { blob: new Blob(content) });
    await tx.exec(`ANALYZE ${table}`);
  });
  return preview;
}
