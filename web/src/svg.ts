type Attrs = Record<string, string | number>;

/** Create an SVG element, like `h` for HTML. Strings become text, never markup. */
export function s(tag: string, attrs: Attrs = {}, ...children: (Node | string | null | false)[]): SVGElement {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, String(value));
  for (const child of children) if (child) element.append(child);
  return element;
}
