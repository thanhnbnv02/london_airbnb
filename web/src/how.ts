import { boroughMap } from "./boroughMap";
import { h } from "./dom";
import { figure, p, section, withReadout } from "./figure";
import { bedroomsLabel, count, distanceLabel, pounds, propertyLabel, roomTypeLabel } from "./format";
import example from "./generated/example.json";
import figures from "./generated/figures.json";
import form from "./generated/form.json";
import { s } from "./svg";
import type { ComparableListing, ListingRates, PriceDriver } from "./types";

const { listing } = example;
const rates = example.rates as ListingRates;

/** One listing, from the form to the result. Every number is the model's own, saved with the page. */
export function howView(): HTMLElement {
  return h(
    "div",
    {},
    h(
      "header",
      { class: "hero" },
      h("p", { class: "eyebrow" }, "How it works"),
      h("h1", { tabindex: "-1" }, "How the estimate works"),
      h(
        "p",
        { class: "lede" },
        "Here is what happens to one listing, a one‑bedroom flat for two near Brixton Windmill. We made the flat up, but the prices are what the estimator gives for it.",
      ),
    ),
    describeSection(),
    estimateSection(),
    rangeSection(),
    comparablesSection(),
    differencesSection(),
    h("p", { class: "next" }, h("a", { href: "/", class: "button primary" }, "Estimate my listing"), h("a", { href: "/methodology" }, "How accurate is it?")),
  );
}

function describeSection(): HTMLElement {
  const labels = new Map(form.amenity_groups.flatMap((group) => group.amenities).map(({ value, label }) => [value, label]));
  const facts: [string, string][] = [
    ["Postcode", listing.postcode],
    ["Listing", roomTypeLabel(listing.room_type)],
    ["Type", propertyLabel(listing.property_group)],
    ["Guests", String(listing.accommodates)],
    ["Bedrooms", String(listing.bedrooms)],
    ["Beds", String(listing.beds)],
    ["Bathrooms", String(listing.bathrooms)],
    ["London listings you manage", String(listing.host_listings_count)],
  ];
  return section(
    "describe",
    "Step 1 of 5",
    "You describe your home",
    [
      p("Three short steps: where it is, how big it is, and what it has."),
      p("You don’t need any reviews or past bookings."),
    ],
    figure(
      null,
      h("dl", { class: "facts-card" }, ...facts.map(([name, value]) => h("div", {}, h("dt", {}, name), h("dd", {}, value)))),
      h("ul", { class: "chips", "aria-label": "Amenities ticked" }, ...listing.amenities.map((name) => h("li", {}, `✓ ${labels.get(name)}`))),
    ),
  );
}

function estimateSection(): HTMLElement {
  return section(
    "estimate",
    "Step 2 of 5",
    "The model estimates a rate",
    [
      p(`Our machine learning model has studied ${figures.split.dev.listings.toLocaleString("en-GB")} London listings to learn how prices change with location, size and amenities.`),
      p("It gives you two prices, one for weekdays and one for weekends. Both are for a 2‑night stay booked two weeks ahead."),
    ],
    figure(
      null,
      h(
        "div",
        { class: "flow" },
        h("ul", { class: "flow-in" }, ...["Location", "Type and size", "Amenities", "Listings you manage"].map((name) => h("li", {}, name))),
        h("div", { class: "flow-model" }, treeIcon(), h("strong", {}, "Our machine learning model"), h("span", {}, `${figures.split.dev.listings.toLocaleString("en-GB")} London listings`)),
        h(
          "ul",
          { class: "flow-out" },
          h("li", {}, "Weekday ", h("strong", {}, pounds(rates.weekday.rate))),
          h("li", {}, "Weekend ", h("strong", {}, pounds(rates.weekend.rate))),
        ),
      ),
    ),
  );
}

/** A small branching tree: the model is made of many of them. */
function treeIcon(): SVGElement {
  const points = [[40, 8], [20, 30], [60, 30], [10, 52], [30, 52], [50, 52], [70, 52]];
  const edges = [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [2, 6]];
  return s(
    "svg",
    { viewBox: "0 0 80 60", width: 80, height: 60, "aria-hidden": "true", class: "tree" },
    ...edges.map(([from, to]) => s("line", { x1: points[from][0], y1: points[from][1], x2: points[to][0], y2: points[to][1] })),
    ...points.map(([cx, cy]) => s("circle", { cx, cy, r: 5 })),
  );
}

function rangeSection(): HTMLElement {
  const { low, high, rate } = rates.weekday;
  const end = high * 1.25;
  const start = low * 0.6;
  const position = (amount: number) => `left:${((100 * (amount - start)) / (end - start)).toFixed(1)}%`;
  // Ten homes: one below the range, eight inside, one above. Only these counts mean something.
  const homes = [0.8 * low, ...[0.06, 0.18, 0.3, 0.42, 0.54, 0.66, 0.8, 0.94].map((share) => low + share * (high - low)), 1.13 * high];
  return section(
    "range",
    "Step 3 of 5",
    "We give you a price range",
    [
      p(`About 8 in 10 listings like this one ask between ${pounds(low)} and ${pounds(high)} on a weekday. When we have little data to be sure, we show only the range and say why.`),
    ],
    figure(
      "The exact position of each home is only an illustration.",
      h(
        "div",
        { class: "ten-homes", role: "img", "aria-label": `Ten homes on a price line: one asks less than ${pounds(low)}, eight ask between ${pounds(low)} and ${pounds(high)}, one asks more` },
        h("span", { class: "band", style: `${position(low)};right:${(100 - (100 * (high - start)) / (end - start)).toFixed(1)}%` }),
        ...homes.map((amount) => h("span", { class: `home${amount >= low && amount <= high ? " inside" : ""}`, style: position(amount) })),
        h("span", { class: "axis-line" }),
        ...[low, rate, high].map((amount) => h("span", { class: `price-label${amount === rate ? " main" : ""}`, style: position(amount) }, pounds(amount))),
      ),
    ),
  );
}

/** Directions in degrees for the dots, chosen so that no two labels touch. They mean nothing. */
const DIRECTIONS = [205, 335, 30, 100, 255, 150, 310, 55];
const METRES_PER_UNIT = 1 / 0.62;

function comparablesSection(): HTMLElement {
  const rings = [300, 200, 100];
  const centre = { x: 210, y: 205 };
  const describe = (home: ComparableListing) =>
    `${pounds(home.airbnb_price)} a night on Airbnb: ${bedroomsLabel(home.bedrooms).toLowerCase()}, sleeps ${home.accommodates}, ${distanceLabel(home.distance_m).toLowerCase()}`;
  const ringMap = s(
    "svg",
    { class: "rings", viewBox: "0 0 420 410", role: "img", "aria-label": `${rates.n_comparables} similar listings around the example flat, by distance. ${rates.comparables.map(describe).join(". ")}` },
    ...rings.flatMap((metres) => {
      const radius = metres / METRES_PER_UNIT;
      return [
        s("circle", { class: "ring", cx: centre.x, cy: centre.y, r: radius }),
        s("text", { class: "ring-label", x: centre.x, y: centre.y - radius - 4 }, `${metres} m`),
      ];
    }),
    ...rates.comparables.map((home, index) => {
      const angle = (DIRECTIONS[index] * Math.PI) / 180;
      const x = centre.x + (home.distance_m / METRES_PER_UNIT) * Math.cos(angle);
      const y = centre.y + (home.distance_m / METRES_PER_UNIT) * Math.sin(angle);
      const isRight = x >= centre.x;
      return s(
        "g",
        { class: "dot-home", "data-readout": describe(home) },
        s("circle", { class: "target", cx: x, cy: y, r: 22 }),
        s("circle", { cx: x, cy: y, r: 8 }),
        s("text", { x: x + (isRight ? 13 : -13), y: y + 5, "text-anchor": isRight ? "start" : "end" }, pounds(home.airbnb_price)),
      );
    }),
    s("rect", { class: "you", x: centre.x - 11, y: centre.y - 11, width: 22, height: 22, rx: 4, transform: `rotate(45 ${centre.x} ${centre.y})` }),
  );
  return section(
    "nearby",
    "Step 4 of 5",
    "We find similar listings nearby",
    [
      p(`We look for the ${rates.n_comparables} closest homes of the same type and a similar size. We pick only one per host, so a single host with lots of flats can’t skew the picture.`),
      p(h("strong", {}, "These are real prices from Airbnb, not our estimates."), " They don’t change your estimate. They are there so you can compare."),
      boroughMap({
        label: `Map of London’s boroughs, with the example flat in ${rates.borough}`,
        describe: (borough) => ({ className: borough === rates.borough ? "chosen" : "" }),
        showExample: true,
      }),
      h("p", { class: "muted small" }, `The example flat is in ${rates.borough}.`),
    ],
    figure(
      "Distances are rounded to 50 m. We made up the directions to protect hosts’ privacy. Prices are from September 2026.",
      withReadout("Tap or point at a listing to see what it is.", ringMap),
    ),
  );
}

function differencesSection(): HTMLElement {
  const { comparison, comparables } = rates;
  const ours = rates.weekday.rate;
  const theirs = comparison.baseline_rate;
  return section(
    "different",
    "Step 5 of 5",
    "We show how yours is different",
    [
      p("You’ll see how your home differs from the similar ones nearby, and whether each difference goes with a higher or a lower price."),
      p("This flat is smaller than most of the homes around it, and its estimate is lower."),
      p("Please don’t read this as advice. Buying a dishwasher, for example, won’t necessarily raise your price."),
    ],
    figure(
      null,
      h("p", { class: "label" }, "Our weekday estimates"),
      h(
        "ul",
        { class: "price-bars versus" },
        h("li", {}, h("span", { class: "bar-label" }, "Similar homes"), h("span", { class: "length plain", style: "width:44%" }), h("strong", {}, pounds(theirs))),
        h("li", {}, h("span", { class: "bar-label" }, "This flat"), h("span", { class: "length", style: `width:${((44 * ours) / theirs).toFixed(1)}%` }), h("strong", {}, pounds(ours))),
      ),
    ),
    figure(
      null,
      h("p", { class: "label" }, "What’s different about this flat"),
      h("ul", { class: "differences" }, ...comparison.drivers.filter((driver) => driver.is_in_text).map((driver) => difference(driver, comparables))),
    ),
  );
}

/** One way the example differs from the homes nearby, in everyday words. */
function difference(driver: PriceDriver, comparables: ComparableListing[]): HTMLElement {
  const total = comparables.length;
  const countMore = (key: "accommodates" | "bedrooms") => comparables.filter((home) => home[key] > listing[key]).length;
  // "5 of the 8 comparables list it": the API's count for an amenity.
  const countListing = parseInt(driver.comparison ?? "", 10);
  const words: Record<string, [string, string]> = {
    accommodates: [`Sleeps ${listing.accommodates}`, `${countMore("accommodates")} of the ${total} similar homes sleep more`],
    bedrooms: [count(listing.bedrooms, "bedroom"), `${countMore("bedrooms")} of the ${total} have more`],
    dishwasher: ["Has a dishwasher", `${countListing} of the ${total} have one too`],
  };
  const [title, detail] = words[driver.name];
  const isHigher = driver.effect_pct > 0;
  return h(
    "li",
    {},
    h("div", {}, h("strong", {}, title), h("p", { class: "muted" }, detail)),
    h("span", { class: `direction ${isHigher ? "up" : "down"}` }, isHigher ? "↑ Higher price" : "↓ Lower price"),
  );
}
