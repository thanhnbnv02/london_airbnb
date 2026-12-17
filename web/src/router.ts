export type Page = "home" | "how" | "methodology" | "notFound";

const PAGES: Record<string, Page> = { "/": "home", "/how-it-works": "how", "/methodology": "methodology" };

export function matchPage(pathname: string): Page {
  return PAGES[pathname.replace(/\/+$/, "") || "/"] ?? "notFound";
}

/** Open links to this site without reloading, so a host's answers survive reading another page. */
export function openLinksInPlace(root: HTMLElement, navigate: (url: URL) => void): void {
  root.addEventListener("click", (event) => {
    if (event.defaultPrevented || event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = (event.target as Element).closest("a");
    if (!link || link.target) return;
    const url = new URL(link.href, location.href);
    if (url.origin !== location.origin || url.hash) return;
    event.preventDefault();
    navigate(url);
  });
}
