import { boroughMap } from "./boroughMap";
import { h } from "./dom";
import { dataTable, figure, legend, p, section, withReadout } from "./figure";
import { pounds } from "./format";
import example from "./generated/example.json";
import figures from "./generated/figures.json";
import { s } from "./svg";

type View = "simple" | "nerd";

const { funnel, split, holdout, recorded } = figures;
const number = (value: number) => value.toLocaleString("en-GB");
const share = (value: number) => `${value.toFixed(1)}%`;
const signed = (value: number, unit = "") => `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toFixed(1)}${unit}`;

/** How the model was built and how far to trust it, in plain words or in full. */
export function methodologyView(): HTMLElement {
  const sections = h("div", {});
  const buttons = (["simple", "nerd"] as const).map((view) =>
    h("button", { type: "button", onclick: () => choose(view) }, view === "simple" ? "Simple" : "Nerd"),
  );
  const lede = h("p", { class: "lede" });

  function show(view: View): void {
    lede.textContent =
      view === "simple"
        ? "Where the prices come from, how we tested the estimator, and when to be careful with it."
        : "The same topics in more detail, for readers who know some statistics or machine learning.";
    sections.replaceChildren(...(view === "simple" ? simpleSections() : nerdSections()));
    buttons.forEach((button, index) => button.setAttribute("aria-pressed", String((index === 0) === (view === "simple"))));
  }

  function choose(view: View): void {
    // Keep the reader at the section they were on: both versions have the same ones, in the same order.
    const reading = [...sections.children].find((node) => node.getBoundingClientRect().bottom > 120);
    const top = reading?.getBoundingClientRect().top ?? 0;
    history.replaceState(history.state, "", view === "nerd" ? "?view=nerd" : location.pathname);
    show(view);
    const same = reading && sections.querySelector(`#${reading.id}`);
    if (same && top < 0) same.scrollIntoView();
    else if (same) window.scrollBy(0, same.getBoundingClientRect().top - top);
  }

  show(new URLSearchParams(location.search).get("view") === "nerd" ? "nerd" : "simple");
  return h(
    "div",
    {},
    h("header", { class: "hero" }, h("p", { class: "eyebrow" }, "Our methodology"), h("h1", { tabindex: "-1" }, "How we built the estimator"), lede),
    h("div", { class: "view-bar" }, h("div", { class: "view-switch", role: "group", "aria-label": "Level of detail" }, ...buttons)),
    sections,
    h("p", { class: "next" }, h("a", { href: "/", class: "button primary" }, "Estimate my listing"), h("a", { href: "/how-it-works" }, "See how it works")),
  );
}

/* ---------- Simple ---------- */

function simpleSections(): HTMLElement[] {
  const total = split.dev.hosts + split.holdout.hosts;
  const testShare = Math.round((50 * split.holdout.hosts) / total);
  const { blocking_example: blocking } = figures;
  const within = Math.round(holdout.within_20_pct);
  const baseline = Math.round(recorded.holdout_baseline_within_20_pct);
  const luxury = figures.bias_pct.real.at(-1)!;
  const bySize = recorded.within_20_pct_by_size;
  const cheapest = boroughsByMedian()[0];
  const dearest = boroughsByMedian().at(-1)!;
  return [
    section(
      "data",
      "1 · The data",
      "Where the prices come from",
      [
        p(`We started with ${number(funnel.raw)} London listings that Inside Airbnb collected in September 2026. We took out shared and hotel rooms, listings without a price, stays of 28 nights or more, and prices that weren’t realistic. That left ${number(funnel.table)}.`),
        p(`Location makes a big difference. A one‑bedroom home typically asks ${pounds(cheapest.median)} a night in ${cheapest.borough} and ${pounds(dearest.median)} in the ${dearest.borough}.`),
      ],
      boroughPrices(),
    ),
    section(
      "cleaning",
      "2 · Cleaning",
      "Removing unrealistic prices",
      [
        p(`Some hosts set a very high price when they don’t want bookings. One private room was listed at ${pounds(blocking.price)} a night, while similar rooms nearby asked between ${pounds(Math.min(...blocking.comparables))} and ${pounds(Math.max(...blocking.comparables))}.`),
        p(`We compared each price with similar listings nearby and removed ${number(funnel.too_high + funnel.too_low)} that were far too high or too low. We didn’t set one price limit for all of London, because that would have removed real luxury homes too.`),
      ],
      blockingPrice(),
    ),
    section(
      "testing",
      "3 · Testing",
      "How we tested it",
      [
        p(`We set aside 1 in 5 hosts, with all their listings, and trained the model on the other ${number(split.dev.hosts)}.`),
        p(`When the model was finished, we estimated prices for the ${number(split.holdout.hosts)} hosts it had never seen and compared them with the prices those hosts really ask.`),
      ],
      figure(
        `Each dot stands for about ${number(Math.round(total / 50 / 10) * 10)} hosts.`,
        dotGrid(50, 50 - testShare, 10, "learn", "test", `${50 - testShare} of 50 dots are hosts the model learned from, ${testShare} are hosts it was tested on`),
        legend(["learn", "Used for training"], ["test", "Used for testing"]),
      ),
    ),
    section(
      "accuracy",
      "4 · Accuracy",
      "How accurate it is",
      [
        p(`In the test, ${within} out of 100 estimates were within 20% of the real price. Using the typical price for the same kind of home in the same borough, it would be ${baseline} out of 100.`),
        p(`Half of the estimates were less than ${pounds(Math.round(holdout.median_error_gbp))} away from the real price.`),
        p("Prices vary a lot between similar homes, so we also show a range."),
      ],
      h(
        "div",
        { class: "pair" },
        figure(null, h("p", { class: "label" }, "Our model", h("span", { class: "score" }, `${within} out of 100`)), dotGrid(100, within, 10, "hit", "miss", `${within} of 100 estimates are within 20% of the real price`)),
        figure(null, h("p", { class: "label" }, "Typical local price", h("span", { class: "score" }, `${baseline} out of 100`)), dotGrid(100, baseline, 10, "hit-plain", "miss", `${baseline} of 100 are within 20% of the real price`)),
      ),
      legend(["hit", "Within 20%"], ["miss", "More than 20% away"]),
    ),
    section(
      "limits",
      "5 · Limits",
      "When to be careful",
      [p("The estimate is less reliable in some cases, and there are things it doesn’t know.")],
      h(
        "ul",
        { class: "limit-cards" },
        limitCard("Photos and style", "The model doesn’t know what your home looks like, what condition it’s in or what view it has."),
        limitCard("6 or more bedrooms", `${Math.round(bySize["6_or_more_bedrooms"])} out of 100 estimates are within 20% of the real price, compared with ${Math.round(bySize.under_6_bedrooms)} for smaller homes.`),
        limitCard("Expensive homes", `When a home really asks ${luxury.label.replace("+", " or more")} a night, our estimate is typically ${Math.abs(Math.round(luxury.bias_pct))}% too low.`),
        limitCard("Time of year", "All the prices were collected in September 2026. We don’t adjust for summer or Christmas."),
        limitCard("Bookings", "These are the prices hosts ask. We don’t know how often they get booked, or what they earn."),
      ),
    ),
  ];
}

function boroughsByMedian(): typeof figures.borough_medians {
  return [...figures.borough_medians].sort((a, b) => a.median - b.median);
}

const PRICE_STEPS = [120, 140, 170, 200];

function boroughPrices(): HTMLElement {
  const byName = new Map(figures.borough_medians.map((row) => [row.borough, row]));
  const shade = (median: number) => `shade-${PRICE_STEPS.filter((step) => median >= step).length}`;
  const steps = [`Under ${pounds(PRICE_STEPS[0])}`, ...PRICE_STEPS.map((from, index) => (index + 1 < PRICE_STEPS.length ? `${pounds(from)}–${PRICE_STEPS[index + 1] - 1}` : `${pounds(from)} or more`))];
  return figure(
    "Median price a night of one‑bedroom entire homes.",
    withReadout(
      "Tap or point at a borough to see its price.",
      boroughMap({
        label: "Map of London. One-bedroom homes ask most in the centre and least at the edges. The table below has every borough.",
        describe: (name) => {
          const row = byName.get(name)!;
          return { className: shade(row.median), readout: `${name}: ${pounds(row.median)} a night (${number(row.listings)} homes)` };
        },
      }),
    ),
    legend(...steps.map((label, index): [string, string] => [`shade-${index}`, label])),
    dataTable("See every borough", ["Borough", "Median", "Homes"], boroughsByMedian().reverse().map((row) => [row.borough, pounds(row.median), number(row.listings)])),
  );
}

function blockingPrice(): HTMLElement {
  const { comparables, price, ratio } = figures.blocking_example;
  const largest = Math.max(...comparables);
  return figure(
    `We cut the last bar short. At full length it would be ${ratio} times as long as a typical blue one.`,
    h(
      "ul",
      { class: "price-bars" },
      ...comparables.map((amount) => h("li", {}, h("span", { class: "length", style: `width:${(40 * amount) / largest}%` }), h("span", {}, pounds(amount)))),
      h("li", { class: "absurd" }, h("span", { class: "length torn" }), h("span", {}, h("strong", {}, pounds(price)))),
    ),
    legend(["learn", "8 similar rooms nearby"], ["test", "Removed"]),
  );
}

function dotGrid(total: number, first: number, columns: number, firstClass: string, restClass: string, label: string): HTMLElement {
  return h(
    "div",
    { class: "dot-grid", role: "img", "aria-label": label, style: `grid-template-columns:repeat(${columns},1fr)` },
    ...Array.from({ length: total }, (_, index) => h("span", { class: index < first ? firstClass : restClass })),
  );
}

function limitCard(title: string, words: string): HTMLElement {
  return h("li", {}, h("strong", {}, title), h("p", {}, words));
}

/* ---------- Nerd ---------- */

const MODEL_NAMES: Record<string, string> = {
  lightgbm: "LightGBM",
  xgboost: "XGBoost",
  catboost: "CatBoost",
  random_forest: "Random forest",
  ridge: "Ridge",
  segment_median: "Segment median",
  knn: "kNN on comparables",
  dummy: "Global median",
};

function nerdSections(): HTMLElement[] {
  const coverage = figures.ranges.coverage_pct;
  return [
    section(
      "data",
      "1 · The data",
      `From ${number(funnel.raw)} listings to ${number(funnel.table)}`,
      [
        p("The model predicts the nightly price Airbnb showed for one specific stay when Inside Airbnb collected the data. We removed prices for stays of 28 nights or more, because those are monthly rates."),
        p("The check‑in day, the number of days until check‑in and the length of the stay also affect the price, so we included them in training. For your estimate they are fixed at 2 nights, 14 days ahead."),
        h("p", { class: "label" }, "What the model uses"),
        h("ul", { class: "chips" }, ...["Location", "Borough", "Distance to centre", "Room and property type", "Guests, bedrooms, beds, baths", "30 amenities", "Host’s London listings"].map((name) => h("li", {}, name))),
        h("p", { class: "label" }, "What we left out"),
        h("ul", { class: "chips out" }, ...["Reviews", "Ratings", "Occupancy", "Availability", "Superhost", "Estimated revenue"].map((name) => h("li", {}, name))),
        h("p", { class: "muted small" }, "A new host doesn’t have these yet. Estimated revenue is also calculated from the price, so it would give the model the answer."),
      ],
      funnelChart(),
    ),
    section(
      "cleaning",
      "2 · Cleaning",
      "Removing unrealistic prices",
      [
        p("For each listing we took the nearest 8 with the same room type, within 1 bedroom and 2 guests, and at most one per host. They have to be within 2 km, or in the same borough when there are fewer than 5. We then divided the listing’s price by their median price."),
        p(`We removed prices more than ${figures.ratio_limit} times above or below that median, and anything under ${pounds(figures.price_floor)}: ${funnel.too_high} were too high and ${funnel.too_low} too low.`),
        p(`Another ${funnel.unverified} listings had fewer than 5 comparables, so we couldn’t check their price. We used them for training but left them out of the scores on this page.`),
      ],
      ratioHistogram(),
    ),
    section(
      "testing",
      "3 · Testing",
      "Cross‑validation, split by host",
      [
        p(`${recorded.same_host_twin_pct}% of listings have a nearly identical one from the same host. If one were in training and the other in testing, the scores would look better than they should. So all of a host’s listings always stay together.`),
        p(`To compare models, we split the training hosts into ${split.outer_folds} groups and tested on each in turn. Models with settings to tune got ${split.trials} Optuna trials each time, scored on ${split.inner_folds} inner splits by mean absolute error of log price.`),
        p(`We scored the holdout (${number(split.holdout.listings)} listings) once, with the final model.`),
      ],
      foldGrid(),
    ),
    section(
      "accuracy",
      "4 · Accuracy",
      "Comparing eight models",
      [
        p("We compared the models by how many estimates were within 20% of the real price, on hosts they weren’t trained on. The 95% intervals come from a paired bootstrap over hosts."),
        p("LightGBM, XGBoost and CatBoost scored too close to call. We had decided beforehand that a tie would go to the lowest median error (MdAPE), which was LightGBM’s."),
        h(
          "dl",
          { class: "tiles" },
          tile(share(holdout.within_20_pct), "within ±20% on the holdout", `95% interval ${recorded.holdout_interval_pct.join(" to ")}`),
          tile(share(holdout.mdape_pct), "median absolute % error", "holdout"),
          tile(`£${holdout.mae_gbp.toFixed(1)}`, "mean absolute error", `median £${holdout.median_error_gbp.toFixed(1)}`),
        ),
      ],
      leaderboard(),
      priceBands(),
      figure(
        "Measured by cross‑validation on the training hosts.",
        h("p", { class: "label" }, "Real prices that fall inside our range (target 80%)"),
        h(
          "ul",
          { class: "value-bars" },
          valueBar("Ordinary", coverage.ordinary, share(coverage.ordinary), 80),
          valueBar("Rate of £500 or more", coverage.high_rate, share(coverage.high_rate), 80),
          valueBar("Low confidence", coverage.low_confidence, share(coverage.low_confidence), 80),
        ),
      ),
    ),
    section(
      "why",
      "5 · Why this rate",
      "How we explain an estimate",
      [
        p("SHAP values show how much each detail adds to or takes off an estimate. Normally they compare a listing with the average of all the data. For us that gave nearly every host the same explanation: it’s an entire home, with this many bedrooms."),
        p("So we compare each listing with its comparables. We take the listing’s SHAP values and subtract the average SHAP values of its comparables. The model works with the log of the price, so the effects multiply instead of adding up."),
        p("This shows which details go with a higher or lower price. It doesn’t show what would happen if a host changed something."),
      ],
      effectsChart(),
      driverShares(),
    ),
    section(
      "limits",
      "6 · Limits",
      "Where the model is wrong",
      [
        p("If we group listings by their real price, the estimates are too high for cheap homes and too low for expensive ones. The model doesn’t see everything that makes a home cheap or expensive, so its estimates stay closer to the middle."),
        p("A host only knows our estimate, not the real price. Grouped by estimate, the pattern nearly disappears: in every group, the middle estimate is within 3% of the real price. So we don’t show a warning just because an estimate is high."),
        p(`Some error is unavoidable. We found ${number(recorded.twin_pairs)} pairs of listings with the same host, place and size. Only ${recorded.twins_within_20_pct}% of the pairs were priced within 20% of each other, and they differed by ${pounds(recorded.twins_mean_gap_gbp)} on average.`),
      ],
      biasChart(),
    ),
    section("tried", "7 · Other ideas", "Ideas we didn’t use", [p("We tested the first four before deciding against them.")], triedCards()),
  ];
}

function tile(value: string, label: string, note: string): HTMLElement {
  return h("div", {}, h("dt", {}, label), h("dd", {}, value, h("small", {}, note)));
}

/** A labelled bar from 0 to 100, with an optional target line. */
function valueBar(label: string, percent: number, value: string, target?: number, className = ""): HTMLElement {
  return h(
    "li",
    {},
    h("span", { class: "bar-label" }, label),
    h("span", { class: "bar-track", "aria-hidden": "true" }, h("span", { class: `length ${className}`, style: `width:${percent}%` }), target !== undefined && h("span", { class: "target-line", style: `left:${target}%` })),
    h("span", { class: "num" }, value),
  );
}

function funnelChart(): HTMLElement {
  const steps: [string, number][] = [
    ["Raw listings", funnel.raw],
    ["Entire homes and private rooms", funnel.room_type],
    ["With a price quote", funnel.priced],
    ["Quote under 28 nights", funnel.population],
    ["Price passes the check", funnel.table],
  ];
  return figure(
    null,
    h("ul", { class: "value-bars funnel" }, ...steps.map(([label, listings], index) => {
      const lost = index > 0 ? steps[index - 1][1] - listings : 0;
      return valueBar(label, (100 * listings) / funnel.raw, `${number(listings)}${lost ? ` (−${number(lost)})` : ""}`);
    })),
  );
}

function ratioHistogram(): HTMLElement {
  const bars = figures.ratio_histogram;
  const tallest = Math.max(...bars.map((bar) => bar.listings));
  const width = 600 / bars.length;
  const limit = figures.ratio_limit;
  const left = bars.findIndex((bar) => bar.low >= 1 / limit - 1e-9) * width;
  const right = bars.findIndex((bar) => bar.low >= limit) * width;
  const middle = bars.findIndex((bar) => bar.low === 1) * width;
  const times = (value: number) => `${value.toFixed(2)}×`;
  const chart = s(
    "svg",
    { class: "histogram", viewBox: "0 0 600 270", role: "img", "aria-label": `Histogram of price divided by the comparables' median, on a log scale. Most listings are between a half and twice the median. ${funnel.too_high} are more than ${limit} times above it.` },
    s("rect", { class: "cut", x: 0, y: 20, width: left, height: 210 }),
    s("rect", { class: "cut", x: right, y: 20, width: 600 - right, height: 210 }),
    ...bars.map((bar, index) => {
      const height = bar.listings === 0 ? 0 : Math.max((200 * bar.listings) / tallest, 1.5);
      const isDropped = bar.low >= limit || (bar.high !== null && bar.high <= 1 / limit + 1e-9);
      const span = bar.high === null ? `over ${times(bar.low)}` : `${times(bar.low)} to ${times(bar.high)}`;
      return s(
        "g",
        { "data-readout": `${span} the comparables’ median: ${number(bar.listings)} listings${isDropped ? ", removed" : ""}` },
        s("rect", { class: "target", x: index * width, y: 20, width, height: 210 }),
        s("rect", { class: isDropped ? "bar-dropped" : "bar-kept", x: index * width + 1, y: 230 - height, width: width - 2, height, rx: 2 }),
      );
    }),
    s("line", { class: "baseline", x1: 0, x2: 600, y1: 230, y2: 230 }),
    ...([[left, `1/${limit}×`], [middle, "1×"], [right, `${limit}×`]] as [number, string][]).map(([x, label]) => s("text", { class: "tick", x, y: 252 }, label)),
    s("text", { class: "note", x: 600, y: 14, "text-anchor": "end" }, "Removed"),
    s("text", { class: "note", x: 0, y: 14 }, "Removed"),
  );
  return figure(
    "Price ÷ median of the comparable listings, log scale. The removed prices are too few to see here, so tap or point at them for the numbers. The 10 on the left plus 1 more under £20 make the 11 too low.",
    withReadout("Tap or point at a bar for its count.", chart),
  );
}

function foldGrid(): HTMLElement {
  const folds = Array.from({ length: split.outer_folds }, (_, index) => index);
  const inner = Array.from({ length: split.inner_folds }, (_, index) => index);
  return figure(
    `Each column is a group of hosts: ${number(split.dev.hosts)} for training and ${number(split.holdout.hosts)} in the holdout.`,
    h(
      "div",
      { class: "folds", role: "img", "aria-label": `${split.outer_folds} rounds. In each, a different fifth of dev is scored and the rest trains. The holdout is untouched until the end.` },
      h("span", {}),
      h("span", { class: "fold-head", style: `grid-column:span ${folds.length}` }, "Training hosts (80%)"),
      h("span", { class: "fold-head" }, "Holdout"),
      ...folds.flatMap((fold) => [
        h("span", { class: "fold-name" }, `Fold ${fold + 1}`),
        ...folds.map((block) => h("span", { class: `fold ${block === fold ? "test" : "learn"}` })),
        h("span", { class: "fold locked" }),
      ]),
    ),
    legend(["learn", "Training"], ["test", "Testing"], ["locked", "Not used until the end"]),
    h("p", { class: "label" }, "Tuning inside one of the folds"),
    h(
      "div",
      { class: "folds inner", "aria-hidden": "true", style: `grid-template-columns:auto repeat(${split.inner_folds},1fr)` },
      ...inner.flatMap((fold) => [h("span", { class: "fold-name" }, `Inner ${fold + 1}`), ...inner.map((block) => h("span", { class: `fold ${block === fold ? "test" : "learn"}` }))]),
    ),
  );
}

function leaderboard(): HTMLElement {
  // The global median is far below the rest. Leaving it off the axis makes the intervals readable.
  const [start, end] = [-4, 13];
  const position = (points: number) => (100 * (points - start)) / (end - start);
  return figure(
    "The bars show the difference in percentage points from the segment median (by room type, borough and bedrooms), with its 95% interval. The three benchmarks were only there for comparison.",
    h(
      "table",
      { class: "board" },
      h("thead", {}, h("tr", {}, ...["Model", "Compared with segment median", "Within 20%", "MdAPE"].map((head, index) => h("th", { scope: "col", class: index > 1 ? "num" : "" }, head)))),
      h(
        "tbody",
        {},
        ...figures.leaderboard.map((row) =>
          h(
            "tr",
            { class: row.status, title: `${MODEL_NAMES[row.kind]}: ${signed(row.gap)} points (${signed(row.gap_low)} to ${signed(row.gap_high)})` },
            h("th", { scope: "row" }, MODEL_NAMES[row.kind], h("small", {}, row.status)),
            h(
              "td",
              { class: "gap" },
              h("span", { class: "zero", style: `left:${position(0)}%` }),
              ...(row.gap < start
                ? [h("span", { class: "off-axis", "aria-hidden": "true" }, `← ${signed(row.gap)}`)]
                : [
                    h("span", { class: "interval", style: `left:${position(row.gap_low)}%;width:${position(row.gap_high) - position(row.gap_low)}%` }),
                    h("span", { class: "estimate", style: `left:${position(row.gap)}%` }),
                  ]),
              h("span", { class: "visually-hidden" }, `${signed(row.gap)} points, ${signed(row.gap_low)} to ${signed(row.gap_high)}`),
            ),
            h("td", { class: "num" }, share(row.within_20_pct)),
            h("td", { class: "num" }, share(row.mdape_pct)),
          ),
        ),
      ),
    ),
  );
}

function priceBands(): HTMLElement {
  const largest = Math.max(...figures.price_bands.map((band) => band.mae_gbp));
  return figure(
    "LightGBM, measured by cross‑validation on the training hosts.",
    h("p", { class: "label" }, "Average error by real price"),
    h("ul", { class: "value-bars" }, ...figures.price_bands.map((band) => valueBar(band.label, (100 * band.mae_gbp) / largest, `£${band.mae_gbp.toFixed(0)}`))),
  );
}

/** For the How it works example: its SHAP effect and its comparables' average, per driver. */
function effectsChart(): HTMLElement {
  const limit = 12;
  const position = (percent: number) => (100 * (percent + limit)) / (2 * limit);
  return figure(
    "The example flat from How it works. Each dot is compared with the average London listing. The number on the right compares the flat with its comparables.",
    h("p", { class: "label" }, "Where four of the differences come from"),
    h(
      "ul",
      { class: "dumbbells" },
      ...example.effects.map((effect) => {
        const [low, high] = [effect.listing_pct, effect.comparables_pct].sort((a, b) => a - b);
        return h(
          "li",
          { title: `${effect.description}: listing ${signed(effect.listing_pct, "%")}, comparables ${signed(effect.comparables_pct, "%")}` },
          h("span", { class: "bar-label" }, effect.description.replace(/^./, (letter) => letter.toUpperCase())),
          h(
            "span",
            { class: "span-track" },
            h("span", { class: "zero", style: "left:50%" }),
            h("span", { class: "interval", style: `left:${position(low)}%;width:${position(high) - position(low)}%` }),
            h("span", { class: "point other-point", style: `left:${position(effect.comparables_pct)}%` }),
            h("span", { class: "point", style: `left:${position(effect.listing_pct)}%` }),
            h("span", { class: "visually-hidden" }, `listing ${signed(effect.listing_pct, "%")}, comparables ${signed(effect.comparables_pct, "%")}`),
          ),
          h("span", { class: "num" }, signed(effect.effect_pct, "%").replace(".0", "")),
        );
      }),
    ),
    legend(["learn", "This listing"], ["test", "Average of its 8 comparables"]),
  );
}

function driverShares(): HTMLElement {
  return figure(
    "Measured on 2,000 training listings. Comparables always have the same room type, so it never appears with our method.",
    h("p", { class: "label" }, "How often each detail appears in an explanation"),
    h(
      "ul",
      { class: "dumbbells" },
      ...Object.entries(recorded.driver_share_pct).map(([name, shares]) => {
        const [low, high] = [shares.london, shares.comparables].sort((a, b) => a - b);
        return h(
          "li",
          { title: `${name}: ${shares.london}% against London, ${shares.comparables}% against comparables` },
          h("span", { class: "bar-label" }, name),
          h(
            "span",
            { class: "span-track" },
            h("span", { class: "interval", style: `left:${low}%;width:${high - low}%` }),
            h("span", { class: "point other-point", style: `left:${shares.london}%` }),
            h("span", { class: "point", style: `left:${shares.comparables}%` }),
          ),
          h("span", { class: "num" }, `${shares.london}% → ${shares.comparables}%`),
        );
      }),
    ),
    legend(["test", "Compared with London"], ["learn", "Compared with similar listings"]),
  );
}

function biasChart(): HTMLElement {
  const { real, predicted } = figures.bias_pct;
  const limit = 32;
  const y = (percent: number) => 130 - (110 * percent) / limit;
  const x = (index: number) => 80 + index * 125;
  const line = (bands: typeof real, className: string, words: string) => [
    s("polyline", { class: `trend ${className}`, points: bands.map((band, index) => `${x(index)},${y(band.bias_pct)}`).join(" ") }),
    ...bands.map((band, index) =>
      s(
        "g",
        { "data-readout": `${words} ${band.label}: typical estimate ${signed(band.bias_pct, "%")} (${number(band.listings)} listings)` },
        s("circle", { class: "target", cx: x(index), cy: y(band.bias_pct), r: 18 }),
        s("circle", { class: `trend-point ${className}`, cx: x(index), cy: y(band.bias_pct), r: 6 }),
      ),
    ),
  ];
  const chart = s(
    "svg",
    { class: "bias", viewBox: "-22 0 642 280", role: "img", "aria-label": "Two lines of median error by price band. By real price it falls from +15.9% to −28.8%. By predicted price it stays between +2.9% and −0.7%. The table below has every value." },
    ...[20, 0, -20].flatMap((percent) => [
      s("line", { class: percent === 0 ? "baseline" : "gridline", x1: 46, x2: 610, y1: y(percent), y2: y(percent) }),
      s("text", { class: "tick", x: 38, y: y(percent) + 5, "text-anchor": "end" }, percent === 0 ? "0" : signed(percent).replace(".0", "") + "%"),
    ]),
    ...line(predicted, "learn", "Estimated at"),
    ...line(real, "test", "Really asking"),
    ...real.map((band, index) => s("text", { class: "tick", x: x(index), y: 272 }, band.label)),
  );
  return figure(
    "How far the typical estimate is from the real price. LightGBM, measured by cross‑validation on the training hosts.",
    withReadout("Tap or point at a dot for its value.", chart),
    legend(["test", "Grouped by real price"], ["learn", "Grouped by our estimate"]),
    dataTable("See the values", ["Price band", "By real price", "By our estimate"], real.map((band, index) => [band.label, signed(band.bias_pct, "%"), signed(predicted[index].bias_pct, "%")])),
  );
}

function triedCards(): HTMLElement {
  const card = (title: string, why: string, ...bars: HTMLElement[]) =>
    h("li", {}, h("strong", {}, title), bars.length > 0 && h("ul", { class: "value-bars" }, ...bars), h("p", {}, why));
  const ruleB = funnel.too_high + funnel.too_low;
  const other = recorded.price_per_guest_rule_dropped;
  return h(
    "ul",
    { class: "limit-cards tried" },
    card(
      "One price‑per‑guest limit for London",
      "It removed more listings, including real homes in Mayfair and Chelsea.",
      valueBar("This limit", 100, number(other), undefined, "plain"),
      valueBar("Our method", (100 * ruleB) / other, number(ruleB)),
    ),
    card(
      "Quantile models for the range",
      "On low‑confidence listings, too few real prices fell inside their range. The target is 80%. We didn’t tune these models.",
      valueBar("Quantile", recorded.quantile_model_coverage_pct, `${recorded.quantile_model_coverage_pct}%`, 80, "plain"),
      valueBar("Ours", figures.ranges.coverage_pct.low_confidence, `${Math.round(figures.ranges.coverage_pct.low_confidence)}%`, 80),
    ),
    card(
      "Asking about all 87 amenities",
      "The score was 0.6 points higher, but hosts would have had 57 more boxes to go through.",
      valueBar("87 amenities", recorded.all_amenities_within_20_pct, share(recorded.all_amenities_within_20_pct), undefined, "plain"),
      valueBar("30 amenities", recorded.form_amenities_within_20_pct, share(recorded.form_amenities_within_20_pct)),
    ),
    card(
      "Adjusting nearby prices to the same dates",
      "It was slightly more accurate, but hosts would have seen adjusted prices instead of real ones.",
      valueBar("Adjusted", recorded.restated_prices_within_20_pct, share(recorded.restated_prices_within_20_pct), undefined, "plain"),
      valueBar("Real prices", recorded.real_quotes_within_20_pct, share(recorded.real_quotes_within_20_pct)),
    ),
    card("Using guest reviews in explanations", "Reviews are about staying in someone else’s home. They don’t explain the price of yours."),
  );
}
