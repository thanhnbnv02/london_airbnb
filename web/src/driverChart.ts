import { h } from "./dom";
import { capitalise, signedPercent } from "./format";
import type { RateComparison } from "./types";

interface Row {
  label: string;
  detail: string | null;
  percent: number;
  isOther: boolean;
}

/**
 * The rows of the chart. Short: the drivers the text names and one bar for the rest, so the
 * chart shows the text's own numbers. Full: every driver, and a smaller bar for what is left.
 */
export function driverRows(comparison: RateComparison, isFull: boolean): Row[] {
  const shown = comparison.drivers.filter((driver) => isFull || driver.is_in_text);
  return [
    ...shown.map((driver) => ({
      label: capitalise(driver.description),
      detail: driver.comparison && capitalise(driver.comparison),
      percent: driver.effect_pct,
      isOther: false,
    })),
    {
      label: isFull ? "Everything else" : "All other details together",
      detail: null,
      percent: isFull ? comparison.other_details_pct : comparison.text_other_details_pct,
      isOther: true,
    },
  ];
}

/** Bars left and right of zero, as a table, so every value is also text. */
export function driverChart(comparison: RateComparison): HTMLElement {
  const hasMore = comparison.drivers.some((driver) => !driver.is_in_text);
  // One scale for both views, so a bar keeps its length when the rest opens.
  const largest = Math.max(
    ...[...driverRows(comparison, false), ...driverRows(comparison, true)].map((row) => Math.abs(row.percent)),
    1,
  );
  const body = h("tbody");
  const toggle = h("button", { type: "button", class: "button", "aria-expanded": "false" });
  const show = (isFull: boolean) => {
    body.replaceChildren(...driverRows(comparison, isFull).map((row) => chartRow(row, largest)));
    toggle.setAttribute("aria-expanded", String(isFull));
    toggle.textContent = isFull ? "Show fewer details" : "Show every detail";
  };
  toggle.addEventListener("click", () => show(toggle.getAttribute("aria-expanded") === "false"));
  show(false);
  return h(
    "div",
    {},
    h(
      "table",
      { class: "drivers" },
      h("caption", { class: "visually-hidden" }, "How much each detail goes with a higher or lower rate, our estimate"),
      h(
        "thead",
        {},
        h(
          "tr",
          {},
          h("th", { scope: "col" }, "Detail"),
          h("th", { scope: "col", class: "axis" }, h("span", {}, "← Lower"), h("span", {}, "Higher →")),
          h("th", { scope: "col", class: "num" }, "Our estimate"),
        ),
      ),
      body,
    ),
    hasMore && toggle,
  );
}

function chartRow(row: Row, largest: number): HTMLTableRowElement {
  const width = (Math.abs(row.percent) / largest) * 48;
  const direction = row.isOther ? "other" : row.percent >= 0 ? "higher" : "lower";
  const side = row.percent >= 0 ? "left" : "right";
  const effect =
    row.percent === 0
      ? "no clear effect"
      : `goes with a rate about ${Math.abs(row.percent)}% ${row.percent > 0 ? "higher" : "lower"}`;
  return h(
    "tr",
    { title: `${row.label}: ${effect}` },
    h("th", { scope: "row" }, row.label, row.detail && h("small", {}, row.detail)),
    h(
      "td",
      { class: "track", "aria-hidden": "true" },
      h("span", { class: "zero" }),
      width > 0 && h("span", { class: `bar ${direction} from-${side}`, style: `${side}:50%;width:${width.toFixed(1)}%` }),
    ),
    h("td", { class: "num" }, signedPercent(row.percent)),
  );
}
