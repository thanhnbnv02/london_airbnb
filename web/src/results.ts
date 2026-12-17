import { h } from "./dom";
import { driverChart } from "./driverChart";
import { bedroomsLabel, capitalise, count, distanceLabel, ENTIRE_HOME, pounds, propertyLabel, roomTypeLabel } from "./format";
import type { ComparableListing, Explanation, ListingInput, ListingRates, StayRate } from "./types";

/** "Entire home · Lambeth · 1 bedroom · 2 guests", without the borough until the API has found it. */
export function summariseListing(listing: ListingInput, borough: string | null): string {
  return [
    roomTypeLabel(listing.room_type),
    borough,
    bedroomsLabel(listing.bedrooms),
    count(listing.accommodates, "guest"),
  ]
    .filter(Boolean)
    .join(" · ");
}

/** Everything the API said about the rate. The explanation comes later, through `setExplanation`. */
export function resultsView(rates: ListingRates): {
  element: HTMLElement;
  setExplanation: (explanation: Explanation | null) => void;
} {
  const explanation = h("div", { "aria-live": "polite" }, h("p", { class: "waiting" }, waitingMessage(rates)));
  const element = h(
    "div",
    {},
    h("h1", { class: "result-title", tabindex: "-1" }, "Your market rate ", estimateTag()),
    h("div", { class: "rates" }, rateCard("Weekday", rates.weekday, rates), rateCard("Weekend", rates.weekend, rates)),
    h(
      "p",
      { class: "muted small after-rates" },
      "A market rate is what similar listings ask, for 2 nights booked 14 days ahead. This estimate uses only the " +
        "details you entered. It doesn’t see photos, condition or style.",
    ),
    h(
      "div",
      { class: "two" },
      h("section", { class: "card panel", "aria-labelledby": "why" }, h("h2", { id: "why" }, "Why this rate"), explanation),
      comparisonPanel(rates),
    ),
    comparablesSection(rates.comparables),
  );
  return {
    element,
    setExplanation: (result) => explanation.replaceChildren(...explanationNodes(result)),
  };
}

function waitingMessage({ n_comparables }: ListingRates): string {
  if (n_comparables === 0) return "Writing your explanation…";
  return `Comparing your listing with ${n_comparables === 1 ? "1 similar one" : `${n_comparables} similar ones`}…`;
}

function explanationNodes(explanation: Explanation | null): HTMLElement[] {
  if (!explanation) {
    return [h("p", {}, "We couldn’t write the explanation this time. The chart and the listings on this page show the evidence.")];
  }
  const paragraphs = explanation.text.split("\n\n").map((text) => h("p", {}, text));
  if (explanation.source === "llm") {
    paragraphs.push(
      h("p", { class: "muted small" }, "Written by AI, which can make mistakes. The chart shows the exact figures."),
    );
  }
  return paragraphs;
}

function estimateTag(): HTMLElement {
  return h("span", { class: "tag" }, "our estimate");
}

function rateCard(day: string, stay: StayRate, rates: ListingRates): HTMLElement {
  // Both cards share one scale, so the two bars can be compared.
  const scaleEnd = Math.max(rates.weekday.high, rates.weekend.high) * 1.15;
  const position = (amount: number) => `${((100 * amount) / scaleEnd).toFixed(1)}%`;
  const isLow = rates.is_low_confidence;
  const low = pounds(stay.low);
  const high = pounds(stay.high);
  return h(
    "section",
    { class: "card rate", "aria-label": day },
    h("h2", {}, day),
    h("p", { class: "big" }, isLow ? `${low}–${high}` : pounds(stay.rate), h("small", {}, "a night")),
    h(
      "div",
      { class: `range${isLow ? " hatched" : ""}`, "aria-hidden": "true" },
      h("span", {
        class: "fill",
        style: `left:${position(stay.low)};width:${position(stay.high - stay.low)}`,
      }),
      !isLow && h("span", { class: "mark", style: `left:${position(stay.rate)}` }),
      h("span", { class: "end", style: `left:${position(stay.low)}` }, low),
      h("span", { class: "end", style: `left:${position(stay.high)}` }, high),
    ),
    isLow
      ? h("p", { class: "muted" }, h("strong", {}, rates.low_confidence_reason), ", so we can’t give a reliable single rate. About 8 in 10 listings like yours ask within this range.")
      : h("p", { class: "muted" }, "About 8 in 10 listings like yours ask between ", h("strong", {}, low), " and ", h("strong", {}, high), "."),
  );
}

function comparisonPanel(rates: ListingRates): HTMLElement {
  const { comparison, n_comparables } = rates;
  const isLondon = comparison.baseline === "london";
  // A Low Confidence listing gets no single rate, so no amount that would reveal one.
  const amount = rates.is_low_confidence ? "" : `${pounds(comparison.baseline_rate)} `;
  const baseline = isLondon ? "the average London listing" : `the ${n_comparables} comparable listings`;
  const gap =
    comparison.gap_pct === 0
      ? "In line with"
      : `About ${Math.abs(comparison.gap_pct)}% ${comparison.gap_pct > 0 ? "above" : "below"}`;
  return h(
    "section",
    { class: "card panel", "aria-labelledby": "compare" },
    h(
      "h2",
      { id: "compare" },
      `How your listing compares with ${isLondon ? "the average London listing" : "similar ones"} `,
      estimateTag(),
    ),
    h("p", { class: "muted" }, `${gap} our ${amount}weekday estimate for ${baseline}. Each bar shows whether a detail goes with a lower or a higher rate. The percentages multiply, so they don’t add up.`),
    driverChart(comparison),
  );
}

function comparablesSection(comparables: ComparableListing[]): HTMLElement | null {
  if (comparables.length === 0) return null;
  return h(
    "section",
    { class: "comparables", "aria-labelledby": "comparables" },
    h("h2", { id: "comparables" }, "Comparable listings"),
    h("p", { class: "loud" }, "These are real prices from Airbnb, not our estimates."),
    h("ul", { class: "comparable-grid" }, ...comparables.map(comparableCard)),
  );
}

export function comparableCard(listing: ComparableListing): HTMLElement {
  const isHome = listing.room_type === ENTIRE_HOME;
  const size = `sleeps ${listing.accommodates}`;
  return h(
    "li",
    { class: "card comparable" },
    h("p", { class: "price" }, pounds(listing.airbnb_price), h("small", {}, "a night on Airbnb")),
    h("p", { class: "muted small" }, listing.airbnb_price_note),
    h("p", { class: "facts" }, isHome ? propertyLabel(listing.property_group) : `Private room (${propertyLabel(listing.property_group).toLowerCase()})`),
    h("p", {}, isHome ? `${bedroomsLabel(listing.bedrooms)}, ${size}` : capitalise(size)),
    h("p", {}, distanceLabel(listing.distance_m)),
  );
}
