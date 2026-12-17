import { estimate, EstimateError } from "./api";
import { h } from "./dom";
import { type Answers, emptyAnswers, findProblems, formView, type Problems, stepOfField, STEPS, toListing } from "./form";
import { resultsView, summariseListing } from "./results";
import type { Explanation, ListingInput, ListingRates } from "./types";

/** After this long without rates, say that the API is probably waking up. */
export const SLOW_AFTER_MS = 4000;

const LAST_STEP = STEPS.length - 1;

/** A form step, or the result. Kept in the browser's history, so Back works; the URL never changes. */
export type Screen = number | "result";

export interface Estimator {
  /** Show a screen, or the one the host left when there is none to go back to. */
  show: (screen?: Screen) => void;
  /** Another page opens. Answers and rates are kept; rates still on their way are not. */
  leave: () => void;
}

interface Result {
  listing: ListingInput;
  rates: ListingRates;
  /** undefined while it is being written, null when it never came. */
  explanation: Explanation | null | undefined;
}

/** The home page: the form, then the rates in its place. Answers live in memory only. */
export function createEstimator(main: HTMLElement): Estimator {
  const answers: Answers = emptyAnswers();
  let result: Result | null = null;
  let request = new AbortController();
  let lastStep = 0;
  let isFirstView = true;
  let showExplanation: (explanation: Explanation | null) => void = () => {};

  function goTo(screen: Screen): void {
    history.pushState({ screen }, "");
    render(screen);
  }

  function render(screen: Screen, problems?: Problems, failure?: string): void {
    if (screen === "result" && result) renderResult(result);
    else renderForm(screen === "result" ? 0 : screen, problems, failure);
  }

  function renderForm(step: number, problems?: Problems, failure?: string): void {
    lastStep = step;
    const form = formView({ answers, step, problems, failure, onStep: goTo, onSubmit: submit });
    main.replaceChildren(hero(), h("div", { class: "home-page" }, form, whatYouGet()));
    if (problems) form.querySelector<HTMLElement>("[aria-invalid=true]")?.focus();
    else if (!isFirstView) form.querySelector("h2")?.focus({ preventScroll: true });
    if (form.getBoundingClientRect().top < 0) form.scrollIntoView();
    isFirstView = false;
  }

  function renderResult({ listing, rates, explanation }: Result): void {
    const view = resultsView(rates);
    showExplanation = view.setExplanation;
    if (explanation !== undefined) view.setExplanation(explanation);
    main.replaceChildren(summaryBar(listing, rates.borough, () => goTo(0)), view.element);
    window.scrollTo(0, 0);
    view.element.querySelector("h1")?.focus({ preventScroll: true });
  }

  async function submit(): Promise<void> {
    request.abort();
    request = new AbortController();
    result = null;
    const { signal } = request;
    const listing = toListing(answers);
    const stopWaiting = renderWaiting(listing);
    let current: Result | null = null;
    try {
      const explanation = await estimate(
        listing,
        (rates) => {
          stopWaiting();
          result = current = { listing, rates, explanation: undefined };
          goTo("result");
        },
        signal,
      );
      if (signal.aborted || !current) return;
      (current as Result).explanation = explanation;
      showExplanation(explanation);
    } catch (error) {
      stopWaiting();
      if (signal.aborted) return;
      if (!(error instanceof EstimateError)) throw error;
      showError(error);
    }
  }

  function showError(error: EstimateError): void {
    const step = error.field === null ? null : stepOfField(error.field);
    if (error.field === null || step === null) return render(LAST_STEP, undefined, error.message);
    if (step !== LAST_STEP) history.pushState({ screen: step }, "");
    render(step, { [error.field]: error.message });
  }

  function renderWaiting(listing: ListingInput): () => void {
    const message = h("p", { role: "status" }, "Finding your postcode and estimating the market rate…");
    const timer = setTimeout(() => {
      message.textContent = "Waking up our server. This can take about 20 seconds.";
    }, SLOW_AFTER_MS);
    main.replaceChildren(
      summaryBar(listing, null, () => {
        request.abort();
        clearTimeout(timer);
        goTo(0);
      }),
      h("div", { class: "card waiting-card" }, h("span", { class: "spinner", "aria-hidden": "true" }), message),
    );
    window.scrollTo(0, 0);
    return () => clearTimeout(timer);
  }

  return {
    show(screen = result ? "result" : lastStep) {
      // Leaving while waiting for rates cancels them, so they can't replace what the host opened.
      if (!result) request.abort();
      render(typeof screen === "number" ? firstOpenStep(answers, screen) : screen);
    },
    leave() {
      if (!result) request.abort();
      isFirstView = true;
    },
  };
}

/** `step`, or the first one before it that is still incomplete, such as after a reload. */
function firstOpenStep(answers: Answers, step: number): number {
  for (let earlier = 0; earlier < step; earlier++) {
    if (Object.keys(findProblems(answers, earlier)).length > 0) return earlier;
  }
  return step;
}

function hero(): HTMLElement {
  return h(
    "div",
    { class: "hero" },
    h("p", { class: "eyebrow" }, "Market rate"),
    h("h1", {}, "What do short‑term rentals like yours ask per night?"),
    h("p", { class: "lede" }, "Describe your London home in three short steps. We’ll show you the market rate and the listings to compare it with."),
  );
}

function whatYouGet(): HTMLElement {
  return h(
    "aside",
    { class: "card side" },
    h("h2", {}, "What you’ll see"),
    h(
      "ul",
      {},
      h("li", {}, "A weekday and a weekend rate"),
      h("li", {}, "The range that 8 in 10 similar listings ask"),
      h("li", {}, "What sets your listing apart from similar ones"),
      h("li", {}, "Real prices on Airbnb nearby"),
    ),
  );
}

function summaryBar(listing: ListingInput, borough: string | null, onEdit: () => void): HTMLElement {
  return h(
    "div",
    { class: "summary" },
    h("p", {}, summariseListing(listing, borough)),
    h("button", { type: "button", class: "button", onclick: onEdit }, "Edit"),
  );
}
