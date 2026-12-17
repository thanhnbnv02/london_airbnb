import "./style.css";
import { wakeApi } from "./api";
import { h } from "./dom";
import { createEstimator, type Screen } from "./estimate";
import { matchPage, openLinksInPlace, type Page } from "./router";

const SITE = "London STR Market Estimator";

const NAV: { page: Page; href: string; label: string }[] = [
  { page: "home", href: "/", label: "Estimate" },
  { page: "how", href: "/how-it-works", label: "How it works" },
  { page: "methodology", href: "/methodology", label: "Our methodology" },
];

export function mountApp(root: HTMLElement): void {
  const main = h("main", { id: "main" });
  const links = NAV.map(({ href, label }) => h("a", { href }, label));
  root.replaceChildren(
    h("a", { href: "#main", class: "skip" }, "Skip to content"),
    h(
      "header",
      { class: "topbar" },
      h("a", { href: "/", class: "brand" }, h("span", { class: "logo", "aria-hidden": "true" }), SITE),
      h("nav", { "aria-label": "Pages" }, ...links),
    ),
    main,
    h(
      "footer",
      {},
      h(
        "p",
        {},
        "STR means short‑term rental. An independent project, not affiliated with Airbnb. Listing data: ",
        external("https://insideairbnb.com/get-the-data/", "Inside Airbnb"),
        ", London, September 2026 (",
        external("https://creativecommons.org/licenses/by/4.0/", "CC BY 4.0"),
        ").",
      ),
    ),
  );

  const estimator = createEstimator(main);
  let current: Page | null = null;

  async function render(): Promise<void> {
    const page = matchPage(location.pathname);
    const isNewPage = page !== current;
    if (current === "home" && isNewPage) estimator.leave();
    const isFirst = current === null;
    current = page;
    const label = NAV.find((item) => item.page === page)?.label;
    document.title = page === "home" || !label ? SITE : `${label} | ${SITE}`;
    links.forEach((link, index) => {
      if (NAV[index].page === page) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    if (page === "home") return estimator.show((history.state as { screen?: Screen } | null)?.screen);
    const view = await loadView(page);
    // Another page may have opened while this one's code was loading.
    if (current !== page) return;
    main.replaceChildren(view);
    if (!isFirst && isNewPage) view.querySelector<HTMLElement>("h1")?.focus({ preventScroll: true });
  }

  openLinksInPlace(root, (url) => {
    const isSamePage = matchPage(url.pathname) === current;
    // Clicking "Estimate" on the estimate page goes back to the start of the form, with the answers kept.
    history.pushState(isSamePage && current === "home" ? { screen: 0 } : null, "", url);
    window.scrollTo(0, 0);
    void render();
  });
  window.addEventListener("popstate", () => void render());
  void render();
}

/** The two explainer pages load on demand: they carry the map and the figures. */
async function loadView(page: Page): Promise<HTMLElement> {
  if (page === "how") return (await import("./how")).howView();
  if (page === "methodology") return (await import("./methodology")).methodologyView();
  return h(
    "div",
    {},
    h("h1", { tabindex: "-1" }, "We can’t find that page"),
    h("p", { class: "lede" }, h("a", { href: "/" }, "Go to the estimate")),
  );
}

function external(href: string, label: string): HTMLElement {
  return h("a", { href, target: "_blank", rel: "noopener noreferrer" }, label);
}

const root = document.getElementById("app");
if (root) {
  wakeApi();
  mountApp(root);
}
