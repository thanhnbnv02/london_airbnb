import { h } from "./dom";

type Content = Node | string | null | false;

/** A figure with an optional caption. */
export function figure(caption: string | null, ...content: Content[]): HTMLElement {
  return h("figure", {}, ...content, caption && h("figcaption", { class: "muted small" }, caption));
}

/** One illustrated section: the words on one side, its figure on the other. */
export function section(id: string, eyebrow: string, title: string, words: Content[], ...figures: HTMLElement[]): HTMLElement {
  return h(
    "section",
    { class: "card story", id, "aria-labelledby": `${id}-title` },
    h("div", { class: "words" }, h("p", { class: "eyebrow" }, eyebrow), h("h2", { id: `${id}-title` }, title), ...words),
    h("div", { class: "figures" }, ...figures),
  );
}

export function p(...content: Content[]): HTMLElement {
  return h("p", {}, ...content);
}

/** The colours of a figure and what they stand for. */
export function legend(...entries: [className: string, label: string][]): HTMLElement {
  return h(
    "ul",
    { class: "legend" },
    ...entries.map(([className, label]) => h("li", {}, h("span", { class: `swatch ${className}`, "aria-hidden": "true" }), label)),
  );
}

/**
 * A line under a figure that describes the mark under the pointer. `marks` carry their words in
 * `data-readout`. The same facts are always in the figure's text or table too.
 */
export function withReadout(prompt: string, graphic: Element): HTMLElement {
  const line = h("p", { class: "readout", "aria-hidden": "true" }, prompt);
  const point = (event: Event) => {
    const mark = (event.target as Element).closest("[data-readout]");
    graphic.querySelectorAll(".pointed").forEach((node) => node.classList.remove("pointed"));
    mark?.classList.add("pointed");
    line.textContent = mark?.getAttribute("data-readout") ?? prompt;
  };
  graphic.addEventListener("pointerover", point);
  graphic.addEventListener("pointerleave", () => {
    graphic.querySelectorAll(".pointed").forEach((node) => node.classList.remove("pointed"));
    line.textContent = prompt;
  });
  return h("div", {}, graphic, line);
}

/** The figure's numbers as a table, closed until asked for. */
export function dataTable(summary: string, head: string[], rows: (string | number)[][]): HTMLElement {
  return h(
    "details",
    { class: "data" },
    h("summary", { class: "link" }, summary),
    h(
      "table",
      {},
      h("thead", {}, h("tr", {}, ...head.map((cell) => h("th", { scope: "col" }, cell)))),
      h("tbody", {}, ...rows.map(([first, ...rest]) => h("tr", {}, h("th", { scope: "row" }, first), ...rest.map((cell) => h("td", {}, cell))))),
    ),
  );
}
