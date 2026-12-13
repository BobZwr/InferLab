import ExcelJS from "exceljs";
import { downloadBlob } from "./report";

export interface SheetSpec {
  name: string;
  columns: Array<{ header: string; key: string; width?: number }>;
  rows: Array<Record<string, string | number | null>>;
}

function safeCell(value: string | number | null): string | number {
  if (value === null) return "";
  if (typeof value === "string" && /^[=+\-@\t\r]/.test(value)) return `'${value}`;
  return value;
}

export async function buildWorkbook(sheets: SheetSpec[]): Promise<Blob> {
  const workbook = new ExcelJS.Workbook();
  workbook.creator = "LLM Inference Estimator";
  workbook.created = new Date(0);
  for (const sheet of sheets) {
    const worksheet = workbook.addWorksheet(sheet.name);
    worksheet.columns = sheet.columns.map((column) => ({
      header: column.header,
      key: column.key,
      width: column.width ?? 16,
    }));
    for (const row of sheet.rows) {
      const record: Record<string, string | number> = {};
      for (const column of sheet.columns) {
        record[column.key] = safeCell(row[column.key] ?? null);
      }
      worksheet.addRow(record);
    }
    worksheet.getRow(1).font = { bold: true };
  }
  const buffer = await workbook.xlsx.writeBuffer();
  return new Blob([buffer], {
    type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  });
}

export async function downloadWorkbook(sheets: SheetSpec[], filename: string): Promise<void> {
  const blob = await buildWorkbook(sheets);
  downloadBlob(blob, filename);
}
