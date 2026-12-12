<script setup lang="ts">
import { computed, ref } from "vue";
import { downloadWorkbook } from "../export/workbook";

export interface Column {
  key: string;
  label: string;
  align?: "left" | "right";
  format?: (row: Record<string, unknown>) => string;
}

const props = withDefaults(
  defineProps<{
    columns: Column[];
    rows: Array<Record<string, unknown>>;
    title?: string;
    filename?: string;
    rowKey?: string;
    clickable?: boolean;
    pageSize?: number;
  }>(),
  { filename: "table", pageSize: 40, clickable: false },
);

const emit = defineEmits<{ (event: "select", row: Record<string, unknown>): void }>();
const filter = ref("");
const sortKey = ref("");
const sortDir = ref<1 | -1>(1);
const limit = ref(props.pageSize);

const filtered = computed(() => {
  const needle = filter.value.trim().toLowerCase();
  let rows = props.rows;
  if (needle) {
    rows = rows.filter((row) =>
      props.columns.some((column) => {
        const value = column.format ? column.format(row) : row[column.key];
        return String(value ?? "").toLowerCase().includes(needle);
      }),
    );
  }
  if (sortKey.value) {
    const key = sortKey.value;
    const dir = sortDir.value;
    rows = [...rows].sort((a, b) => {
      const av = a[key];
      const bv = b[key];
      if (typeof av === "number" && typeof bv === "number") return (av - bv) * dir;
      return String(av ?? "").localeCompare(String(bv ?? "")) * dir;
    });
  }
  return rows;
});

const visible = computed(() => filtered.value.slice(0, limit.value));

function value(column: Column, row: Record<string, unknown>): string {
  if (column.format) return column.format(row);
  const raw = row[column.key];
  if (raw === null || raw === undefined) return "—";
  if (typeof raw === "number") {
    if (!Number.isFinite(raw)) return "—";
    return Math.abs(raw) >= 1000 ? raw.toLocaleString("en-US", { maximumFractionDigits: 1 }) : String(raw);
  }
  return String(raw);
}

function sort(column: Column): void {
  if (sortKey.value === column.key) {
    sortDir.value = sortDir.value === 1 ? -1 : 1;
  } else {
    sortKey.value = column.key;
    sortDir.value = 1;
  }
}

function choose(row: Record<string, unknown>): void {
  if (props.clickable) emit("select", row);
}

async function exportXlsx(): Promise<void> {
  const rows = filtered.value.map((row) => {
    const record: Record<string, string | number | null> = {};
    for (const column of props.columns) {
      const raw = row[column.key];
      record[column.key] =
        typeof raw === "string" || typeof raw === "number" ? raw : value(column, row);
    }
    return record;
  });
  await downloadWorkbook(
    [
      {
        name: "data",
        columns: props.columns.map((column) => ({
          header: column.label,
          key: column.key,
          width: 16,
        })),
        rows,
      },
    ],
    `${props.filename}.xlsx`,
  );
}
</script>

<template>
  <div class="card" style="padding: 14px 16px">
    <div class="card-head">
      <div>
        <h2 v-if="title">{{ title }}</h2>
        <div class="sub">{{ filtered.length }} 行</div>
      </div>
      <div class="table-tools" style="margin: 0">
        <input v-model="filter" type="search" placeholder="筛选…" aria-label="筛选表格" />
        <button class="small" @click="exportXlsx">导出 XLSX</button>
      </div>
    </div>
    <div class="scroll" style="max-height: 460px">
      <table>
        <thead>
          <tr>
            <th
              v-for="column in columns"
              :key="column.key"
              class="sortable"
              :style="{ textAlign: column.align ?? 'left' }"
              @click="sort(column)"
            >
              {{ column.label }}
              <span v-if="sortKey === column.key">{{ sortDir === 1 ? "↑" : "↓" }}</span>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="(row, index) in visible"
            :key="String(row[rowKey ?? '__index'] ?? index)"
            :data-clickable="clickable"
            :class="{ selected: row.__selected }"
            @click="choose(row)"
          >
            <td
              v-for="column in columns"
              :key="column.key"
              :style="{ textAlign: column.align ?? 'left' }"
            >
              {{ value(column, row) }}
            </td>
          </tr>
        </tbody>
      </table>
      <div v-if="visible.length === 0" class="empty">没有匹配行</div>
    </div>
    <div v-if="filtered.length > limit" class="row" style="margin-top: 8px">
      <button class="small" @click="limit += pageSize">再显示 {{ pageSize }} 行</button>
      <span class="sub">已显示 {{ visible.length }} / {{ filtered.length }}</span>
    </div>
  </div>
</template>
