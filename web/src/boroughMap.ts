import map from "./generated/boroughs.json";
import { s } from "./svg";

interface MapOptions {
  label: string;
  /** Extra class and words for each borough. */
  describe: (borough: string) => { className?: string; readout?: string };
  showExample?: boolean;
}

/** The 32 London boroughs and the City, from Inside Airbnb's outlines. */
export function boroughMap({ label, describe, showExample = false }: MapOptions): SVGElement {
  const [x, y] = map.example;
  return s(
    "svg",
    { class: "map", viewBox: `-2 -2 ${map.width + 4} ${map.height + 4}`, role: "img", "aria-label": label },
    ...map.boroughs.map(({ name, path }) => {
      const { className = "", readout } = describe(name);
      return s("path", { d: path, class: `borough ${className}`, ...(readout && { "data-readout": readout }) });
    }),
    showExample && s("circle", { class: "here", cx: x, cy: y, r: 9 }),
  );
}
