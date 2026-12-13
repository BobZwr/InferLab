import { chromium } from "@playwright/test";
import path from "node:path";
import { pathToFileURL } from "node:url";
const browser = await chromium.launch();
const targets = [["DEV", "http://127.0.0.1:5173/"], ["DIST", pathToFileURL(path.resolve("dist/index.html")).href]];
for (const [label, target] of targets) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push("console: " + m.text()); });
  await page.goto(target, { waitUntil: "networkidle" });
  await page.locator(".status-pill").filter({ hasText: "已完成" }).waitFor({ timeout: 60000 });
  await page.goto(target + "#/endtoend");
  await page.waitForTimeout(1200);
  const info = await page.evaluate(() => Array.from(document.querySelectorAll(".chart-frame")).map((frame) => {
    const svg = frame.querySelector("svg");
    return {
      viewBox: svg?.getAttribute("viewBox"),
      circles: frame.querySelectorAll("circle").length,
      polylines: frame.querySelectorAll("polyline").length,
      texts: frame.querySelectorAll("text").length,
      clipped: frame.querySelectorAll("g[clip-path]").length,
      zoom: frame.querySelector("svg > g")?.getAttribute("data-zoomed"),
      rect: svg ? { w: Math.round(svg.getBoundingClientRect().width), h: Math.round(svg.getBoundingClientRect().height) } : null,
    };
  }));
  console.log(label, JSON.stringify(info), "errors", errors.slice(0,3));
  await page.screenshot({ path: `tmp-${label.toLowerCase()}-e2e.png` });
  await page.close();
}
await browser.close();
