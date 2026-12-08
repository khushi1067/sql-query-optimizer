const columns = [
  ["order_id", "INTEGER"], ["order_date", "DATE"], ["region", "TEXT"],
  ["category", "TEXT"], ["quantity", "INTEGER"], ["unit_price", "NUMERIC"],
];

export async function loadSample(db) {
  await db.exec(`
    CREATE TABLE IF NOT EXISTS sample_sales AS
    SELECT n AS order_id, DATE '2025-01-01' + (n * 17 % 365) AS order_date,
           (ARRAY['North', 'South', 'East', 'West'])[1 + n % 4] AS region,
           (ARRAY['Books', 'Electronics', 'Home', 'Sports'])[1 + n * 7 % 9 % 4] AS category,
           1 + n * 3 % 7 AS quantity, (500 + n * 7919 % 19500)::numeric / 100 AS unit_price
    FROM generate_series(1, 5000) AS orders(n);
    ANALYZE sample_sales;
  `);
  const { rows } = await db.query("SELECT * FROM sample_sales ORDER BY order_id LIMIT 10", [], { rowMode: "array" });
  return {
    columns, rows: 5000, label: "Sample sales",
    preview: { columns: columns.map(([name]) => name), rows },
  };
}

function metricsFromPlan(plan) {
  const nodes = [];
  function visit(node, depth) {
    nodes.push({
      depth, node: node["Node Type"], relation: node["Relation Name"] ?? "",
      rows: node["Actual Rows"], estimated: node["Plan Rows"], time: node["Actual Total Time"],
      cost: node["Total Cost"], ...(node["Join Type"] && { join_type: node["Join Type"] }),
    });
    (node.Plans ?? []).forEach((child) => visit(child, depth + 1));
  }
  visit(plan.Plan, 0);
  return {
    execution_ms: plan["Execution Time"], planning_ms: plan["Planning Time"],
    buffer_hits: plan.Plan["Shared Hit Blocks"] ?? 0, buffer_reads: plan.Plan["Shared Read Blocks"] ?? 0,
    nodes, join_operations: nodes.filter((node) => node.join_type),
  };
}

function selectStatement(query) {
  const statement = query.trim();
  if (statement.length > 20_000 || !/^(select|with)\b/i.test(statement)) {
    throw new Error("Enter one SELECT query per editor, up to 20,000 characters.");
  }
  return statement;
}

export async function previewSample(db, query) {
  const statement = selectStatement(query).replace(/;\s*$/, "");
  return db.transaction(async (tx) => {
    await tx.exec("SET TRANSACTION READ ONLY");
    const result = await tx.query(
      `SELECT * FROM (\n${statement}\n) AS preview LIMIT 101`, [], { rowMode: "array" },
    );
    return {
      columns: result.fields.map((field) => field.name),
      rows: result.rows.slice(0, 100),
      truncated: result.rows.length > 100,
    };
  });
}

export async function benchmarkSample(db, queries, runs) {
  if (!Array.isArray(queries) || queries.length < 2 || queries.length > 5 || ![1, 5].includes(runs)) {
    throw new Error("Provide 2 to 5 SELECT queries and select 1 or 5 repetitions.");
  }
  const statements = queries.map(selectStatement);
  const measurements = statements.map(() => []);
  await db.transaction(async (tx) => {
    await tx.exec("SET TRANSACTION READ ONLY");
    for (let round = 0; round < runs; round++) {
      const order = statements.map((_, index) => index);
      if (round % 2) order.reverse();
      for (const index of order) {
        const { rows } = await tx.query(
          "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + statements[index],
        );
        measurements[index].push(metricsFromPlan(rows[0]["QUERY PLAN"][0]));
      }
    }
  });
  return measurements.map((repeats, index) => {
    const sorted = [...repeats].sort((left, right) => left.execution_ms - right.execution_ms);
    const metrics = sorted[Math.floor(sorted.length / 2)];
    return {
      name: `Query ${String.fromCharCode(65 + index)}`, sql: statements[index],
      median_ms: metrics.execution_ms, min_ms: sorted[0].execution_ms, max_ms: sorted.at(-1).execution_ms,
      metrics, insights: metrics.nodes.some((node) => node.node === "Seq Scan")
        ? ["PostgreSQL used a sequential scan. This can be efficient for small tables and broad filters."]
        : [],
    };
  });
}
