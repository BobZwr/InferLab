import { test, expect } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const offlineUrl = pathToFileURL(path.resolve("dist/index.html")).href;

test.describe("offline single-file build", () => {
  test("opens from file://, scans and navigates all pages", async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(offlineUrl);
    await expect(page.getByRole("heading", { name: "总览与帕累托" })).toBeVisible();
    await expect(page.locator(".status-pill")).toContainText(/已完成|搜索中/, { timeout: 25_000 });
    await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
    await expect(page.locator("table tbody tr").first()).toBeVisible();
    await expect(page.getByRole("heading", { name: "内存模块：Capacity vs Read" })).toBeVisible();
    await expect(page.locator(".mem-module-chart .mem-row").first()).toBeVisible();

    const pages = [
      ["模型结构", "模型结构"],
      ["算子分析", "算子分析"],
      ["并行策略", "并行策略"],
      ["PD 分离", "PD 分离"],
      ["敏感性扫描", "敏感性扫描"],
      ["端到端 SLO", "端到端 SLO"],
      ["实测对比", "实测对比"],
      ["真实数据集", "真实数据集与回放"],
      ["资产管理", "资产管理"],
    ];
    for (const [link, heading] of pages) {
      await page.getByRole("link", { name: link, exact: true }).click();
      await expect(page.getByRole("heading", { name: heading, level: 1 })).toBeVisible();
    }
    expect(errors).toEqual([]);
  });

  test("configures scan factors offline", async ({ page }) => {
    await page.goto(offlineUrl);
    await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
    await page.getByRole("button", { name: "搜索因素" }).click();
    await expect(page.getByRole("dialog", { name: "搜索因素" })).toBeVisible();
    const ppRow = page.locator(".factor-row").filter({ hasText: "PP" }).first();
    await ppRow.getByRole("button", { name: "全选" }).click();
    await page.getByRole("button", { name: "应用并搜索" }).click();
    await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 30_000 });
    await expect(page.locator(".filter-bar span.tag[title]")).toHaveAttribute("title", /PP\[1,2,3,4,5,6,7,8\]/);
  });

  test("config drawer and report export work offline", async ({ page }) => {
    await page.goto(offlineUrl);
    await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
    await page.getByRole("button", { name: "场景配置" }).click();
    await expect(page.getByRole("dialog", { name: "场景配置" })).toBeVisible();
    await page.getByRole("dialog", { name: "场景配置" }).getByRole("button", { name: "应用并重算" }).click();
    await expect(page.getByRole("dialog", { name: "场景配置" })).toHaveCount(0);
    await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
    await page.locator("details.menu summary").click();
    const downloadPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: "报告 JSON" }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toBe("inference-report.json");
    const reportPath = await download.path();
    expect(reportPath).toBeTruthy();
    const report = JSON.parse(fs.readFileSync(reportPath!, "utf8"));
    expect(report.schemaVersion).toBe(1);
    expect(report.selected.opCosts.length).toBeGreaterThan(0);
    await page.locator("details.menu summary").click();
    const xlsxPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: "算子 XLSX" }).click();
    const xlsx = await xlsxPromise;
    expect(xlsx.suggestedFilename()).toBe("operators.xlsx");
    await page.getByRole("link", { name: "总览与帕累托" }).click();
    const pngPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: "PNG" }).first().click();
    const png = await pngPromise;
    expect(png.suggestedFilename()).toBe("prefill-frontier.png");
    await page.getByRole("link", { name: "资产管理" }).click();
    await page.getByTestId("scene-input").setInputFiles(reportPath!);
    await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
  });

  test("trace replay and PD search work offline", async ({ page }) => {
    await page.goto(offlineUrl);
    await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
    await page.getByRole("link", { name: "真实数据集" }).click();
    await page.getByRole("button", { name: "生成演示流量" }).click();
    await page.getByRole("button", { name: "开始回放" }).click();
    await expect(page.getByText("显存可行率")).toBeVisible({ timeout: 25_000 });
    await page.getByRole("link", { name: "PD 分离" }).click();
    await page.getByRole("button", { name: "独立寻优" }).click();
    await expect(page.getByText("配比明细")).toBeVisible();
    await expect(page.locator("table tbody tr").first()).toBeVisible({ timeout: 25_000 });
  });
});

test("imports a model config and a calibrated efficiency offline", async ({ page }) => {
  await page.goto(offlineUrl);
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
  await page.getByRole("link", { name: "资产管理" }).click();

  const modelConfig = {
    text_config: {
      model_type: "demo-import",
      num_hidden_layers: 3,
      hidden_size: 512,
      num_attention_heads: 8,
      num_key_value_heads: 2,
      head_dim: 64,
      intermediate_size: 1024,
      vocab_size: 4096,
      tie_word_embeddings: true,
    },
  };
  await page.getByTestId("model-config-input").setInputFiles({
    name: "config.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(modelConfig)),
  });
  await expect(page.getByRole("button", { name: "注册并应用" })).toBeVisible();
  await page.getByRole("button", { name: "注册并应用" }).click();
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
  await expect(page.getByText(/导入 · demo-import/).first()).toBeVisible();

  const efficiency = {
    id: "calibrated-test-v1",
    label: "Calibrated Test",
    compute: 0.82,
    hbm: 0.78,
    l2: 0.85,
    network: 0.9,
    vector: 0.82,
    host: 1,
    assumed: false,
    source: "e2e",
  };
  await page.getByTestId("efficiency-input").setInputFiles({
    name: "efficiency.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(efficiency)),
  });
  await expect(page.getByRole("button", { name: "注册效率档" })).toBeVisible();
  await page.getByRole("button", { name: "注册效率档" }).click();
  await page.getByRole("button", { name: "场景配置" }).click();
  await page
    .getByRole("combobox", { name: "效率档" })
    .selectOption({ label: "Calibrated Test · calibrated-test-v1" });
  await page.getByRole("dialog", { name: "场景配置" }).getByRole("button", { name: "应用并重算" }).click();
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
});

test("switches model and hardware from the chart data-source bar", async ({ page }) => {
  await page.goto(offlineUrl);
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
  const model = page.getByLabel("图表模型");
  await model.selectOption({ label: "Qwen4-35B-A3B" });
  await page.locator(".workspace-bar").getByRole("button", { name: "应用并重算" }).click();
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 30_000 });
  await expect(model).toHaveValue("qwen4-35b-a3b");

  await page.locator(".workspace-bar summary").click();
  await page.locator(".source-pop").getByRole("button", { name: "A100 SXM" }).click();
  await page.locator(".workspace-bar").getByRole("button", { name: "应用并重算" }).click();
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 30_000 });
  await expect(page.locator(".workspace-bar summary")).toContainText("硬件 2/");
});

test("applies the DeepSeek official preset and exposes Qwen3.5 models", async ({ page }) => {
  await page.goto(offlineUrl);
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
  const model = page.getByLabel("图表模型");
  const precision = page.getByLabel("图表精度");
  const labels = await model.locator("option").allTextContents();
  expect(labels).toEqual(
    expect.arrayContaining(["Qwen3.5-27B", "Qwen3.5-35B-A3B", "Qwen3.5-397B-A17B"]),
  );
  expect(await precision.locator("option").allTextContents()).toEqual([
    "官方原生 FP8/FP4",
    "W8A8（INT8 部署口径）",
  ]);

  await page.locator("details.menu summary").click();
  await page.getByRole("button", { name: "V4.1-Flash · 官方原生 FP8/FP4" }).click();
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 30_000 });
  await expect(model).toHaveValue("deepseek-v4.1-flash");
  await expect(precision).toHaveValue("official-fp8-fp4");
});

test("imports trace and measured files offline", async ({ page }) => {
  await page.goto(offlineUrl);
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });

  await page.getByRole("link", { name: "真实数据集" }).click();
  const trace = [
    { id: "r1", arrivalMs: 0, inputTokens: 128, outputTokens: 8 },
    { id: "r2", arrivalMs: 10, inputTokens: 256, outputTokens: 4 },
    { id: "r3", arrivalMs: 20, inputTokens: 64, outputTokens: 1 },
  ];
  await page.getByTestId("trace-input").setInputFiles({
    name: "trace.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(trace)),
  });
  await expect(page.getByText("3 条请求").first()).toBeVisible();
  await page.getByRole("button", { name: "开始回放" }).click();
  await expect(page.getByText("显存可行率")).toBeVisible({ timeout: 25_000 });

  await page.getByRole("link", { name: "实测对比" }).click();
  const measured = [
    { opId: "qkv", shape: "M=32768 N=384 K=256", dtype: "BF16", deviceUs: 12.5, eagerUs: 16.2 },
    { opId: "down", shape: "M=32768 N=256 K=512", dtype: "BF16", deviceUs: 8.1 },
  ];
  await page.getByTestId("measured-input").setInputFiles({
    name: "measured.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(measured)),
  });
  await expect(page.getByText("2 条").first()).toBeVisible();
  await expect(page.getByText("demo-synthetic")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "67 × 7 精度矩阵" })).toBeVisible();
});

test("chart hover and legend toggle work offline", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(offlineUrl);
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
  const chart = page.locator(".chart-frame").first();
  await chart.locator("circle.point-hit").first().hover();
  await expect(chart.locator(".chart-tip-bg")).toBeVisible();
  await expect(chart.locator(".chart-tip-title")).toContainText("TTFT");
  await chart.scrollIntoViewIfNeeded();
  const svgBox = await chart.locator("svg").boundingBox();
  if (svgBox) {
    const cx = svgBox.x + svgBox.width / 2;
    const cy = svgBox.y + svgBox.height / 2;
    // Right-drag at fit must not move/zoom the chart.
    await page.mouse.move(cx, cy);
    await page.mouse.down({ button: "right" });
    await page.mouse.move(cx + 120, cy + 60);
    await page.mouse.up({ button: "right" });
    await expect(chart.locator("svg > g")).toHaveAttribute("data-zoomed", "false");
    // Left-drag box-select zooms into the region while keeping axes on screen.
    await page.mouse.move(cx - 120, cy - 70);
    await page.mouse.down();
    await page.mouse.move(cx + 120, cy + 70, { steps: 6 });
    await page.mouse.up();
    await expect(chart.locator("svg > g")).toHaveAttribute("data-zoomed", "true");
    await expect(chart.locator("svg text").first()).toBeVisible();
    await page.mouse.dblclick(cx, cy);
    await expect(chart.locator("svg > g")).toHaveAttribute("data-zoomed", "false");
  }
  await chart.locator(".chart-legend-item").first().click();
  await expect(chart.locator(".chart-legend-item.off")).toHaveCount(1);
});

test("mobile layout has no horizontal overflow", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(offlineUrl);
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
  const routes = [
    "overview",
    "structure",
    "operators",
    "parallel",
    "pd",
    "sensitivity",
    "endtoend",
    "bench",
    "trace",
    "assets",
  ];
  for (const route of routes) {
    await page.goto(`${offlineUrl}#/${route}`);
    await page.waitForTimeout(250);
    const { scrollWidth, clientWidth } = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
    }));
    expect(scrollWidth, `${route} overflows ${scrollWidth} > ${clientWidth}`).toBeLessThanOrEqual(
      clientWidth + 1,
    );
  }
});


test("speculative Pareto tab works offline", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(offlineUrl);
  await expect(page.locator(".status-pill")).toContainText("已完成", { timeout: 25_000 });
  await page.getByRole("link", { name: "敏感性扫描", exact: true }).click();
  await page.getByRole("button", { name: "投机 Pareto", exact: true }).click();
  await expect(page.getByRole("heading", { name: "投机解码 Pareto 与 TPOT 约束" })).toBeVisible();
  await page.getByRole("button", { name: "扫描", exact: true }).click();
  await expect(page.locator("table tbody tr").first()).toBeVisible({ timeout: 20_000 });
  await page.getByRole("button", { name: "约束反解最大 batch" }).click();
  await expect(page.getByText(/最大可行 batch|没有可行投机 batch/)).toBeVisible();
  expect(errors).toEqual([]);
});
