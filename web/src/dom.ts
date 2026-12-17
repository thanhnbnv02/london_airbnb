type Child = Node | string | number | null | undefined | false;
type Attrs = Record<string, string | number | boolean | EventListener | null | undefined>;

/**
 * Create an element. Strings become text nodes, never HTML, so API text is always safe.
 * `on*` attributes become listeners; `false`/`null`/`undefined` attributes are skipped.
 */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === false || value === null || value === undefined) continue;
    if (typeof value === "function") {
      element.addEventListener(name.slice(2).toLowerCase(), value);
    } else {
      element.setAttribute(name, value === true ? "" : String(value));
    }
  }
  append(element, children);
  return element;
}

export function append(parent: Node, children: Child[]): void {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    parent.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

/** Join nodes with a separator, as in HN's "12 points | 3 hours ago | discuss". */
export function joined(parts: Child[], separator = " | "): Child[] {
  const kept = parts.filter((part) => part !== null && part !== undefined && part !== false);
  return kept.flatMap((part, index) => (index === 0 ? [part] : [separator, part]));
}
