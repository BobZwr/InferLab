import { downloadBlob } from "./report";

export interface PngOptions {
  dark?: boolean;
  scale?: number;
  filename?: string;
}

function svgSize(svg: SVGSVGElement): { width: number; height: number } {
  const viewBox = svg.viewBox?.baseVal;
  if (viewBox && viewBox.width > 0 && viewBox.height > 0) {
    return { width: viewBox.width, height: viewBox.height };
  }
  const width = Number(svg.getAttribute("width")) || svg.clientWidth || 800;
  const height = Number(svg.getAttribute("height")) || svg.clientHeight || 400;
  return { width, height };
}

const PRESENTATION_PROPS = [
  "fill",
  "fill-opacity",
  "stroke",
  "stroke-width",
  "stroke-opacity",
  "stroke-dasharray",
  "stroke-linejoin",
  "opacity",
  "font-family",
  "font-size",
  "font-weight",
  "text-anchor",
  "dominant-baseline",
] as const;

/**
 * The SVG on screen is styled by the document stylesheet. Serializing a clone
 * drops that stylesheet (and CSS variables), so copy the resolved presentation
 * values onto the clone before rasterizing.
 */
function inlinePresentationStyles(source: SVGSVGElement, clone: SVGSVGElement): void {
  const sourceNodes = [source, ...Array.from(source.querySelectorAll<SVGElement>("*"))];
  const cloneNodes = [clone, ...Array.from(clone.querySelectorAll<SVGElement>("*"))];
  const count = Math.min(sourceNodes.length, cloneNodes.length);
  for (let index = 0; index < count; index++) {
    const computed = getComputedStyle(sourceNodes[index]);
    const target = cloneNodes[index];
    for (const prop of PRESENTATION_PROPS) {
      const value = computed.getPropertyValue(prop);
      if (value) target.setAttribute(prop, value.trim());
    }
  }
}

export async function exportSvgToPngBlob(
  svg: SVGSVGElement,
  options: PngOptions = {},
): Promise<Blob> {
  const scale = Math.max(1, options.scale ?? 2);
  const { width, height } = svgSize(svg);
  const clone = svg.cloneNode(true) as SVGSVGElement;
  inlinePresentationStyles(svg, clone);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.setAttribute("width", String(width));
  clone.setAttribute("height", String(height));
  const xml = new XMLSerializer().serializeToString(clone);
  const url = URL.createObjectURL(new Blob([xml], { type: "image/svg+xml;charset=utf-8" }));
  try {
    const image = new Image();
    image.decoding = "sync";
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve();
      image.onerror = () => reject(new Error("SVG 转 PNG 失败"));
      image.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Canvas 2D 不可用");
    context.scale(scale, scale);
    context.fillStyle = options.dark ? "#0f1b2a" : "#ffffff";
    context.fillRect(0, 0, width, height);
    context.drawImage(image, 0, 0, width, height);
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error("PNG 编码失败"));
      }, "image/png");
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function downloadSvgPng(
  svg: SVGSVGElement,
  filename: string,
  options: PngOptions = {},
): Promise<void> {
  const blob = await exportSvgToPngBlob(svg, options);
  downloadBlob(blob, filename);
}
