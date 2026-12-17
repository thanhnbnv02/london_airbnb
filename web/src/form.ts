import { checkPostcode } from "./api";
import { h } from "./dom";
import { ENTIRE_HOME, roomTypeLabel } from "./format";
import form from "./generated/form.json";
import type { ListingInput } from "./types";

export const STEPS = ["Where and what", "Size", "Amenities"] as const;

type NumberField = keyof typeof form.limits;

/** The host's answers so far. `null` is a question with no answer yet. */
export interface Answers {
  postcode: string;
  room_type: string | null;
  property_group: string | null;
  /** Text as typed, so a half-typed or wrong number stays visible next to its message. */
  numbers: Record<NumberField, string>;
  bathroom_shared: boolean | null;
  amenities: Set<string>;
}

export type Problems = Partial<Record<string, string>>;

export function emptyAnswers(): Answers {
  return {
    postcode: "",
    room_type: null,
    property_group: null,
    numbers: { accommodates: "2", bedrooms: "1", beds: "1", bathrooms: "1", host_listings_count: "1" },
    bathroom_shared: null,
    amenities: new Set(),
  };
}

const NUMBER_NAMES: Record<NumberField, string> = {
  accommodates: "guests",
  bedrooms: "bedrooms",
  beds: "beds",
  bathrooms: "bathrooms",
  host_listings_count: "listings",
};

const STEP_FIELDS: string[][] = [
  ["postcode", "room_type", "property_group", "host_listings_count"],
  ["accommodates", "bedrooms", "beds", "bathrooms", "bathroom_shared"],
  ["amenities"],
];

/** The step that asks for a field, for an error the API reports. */
export function stepOfField(field: string): number | null {
  const step = STEP_FIELDS.findIndex((fields) => fields.includes(field));
  return step === -1 ? null : step;
}

/** What is wrong with the answers of one step, by field. Limits come from the API's own. */
export function findProblems(answers: Answers, step: number): Problems {
  const problems: Problems = {};
  for (const field of STEP_FIELDS[step]) {
    const problem = findProblem(answers, field);
    if (problem) problems[field] = problem;
  }
  return problems;
}

function findProblem(answers: Answers, field: string): string | null {
  switch (field) {
    case "postcode":
      if (!answers.postcode.trim()) return "Enter your listing’s postcode.";
      if (answers.postcode.trim().length > form.postcode_max_length) return "That’s too long for a postcode.";
      return null;
    case "room_type":
      return answers.room_type ? null : "Choose one.";
    case "property_group":
      return answers.property_group ? null : "Choose a property type.";
    case "bathroom_shared":
      return needsSharedAnswer(answers) && answers.bathroom_shared === null ? "Choose one." : null;
    case "amenities":
      return null;
    default:
      return findNumberProblem(answers.numbers[field as NumberField], field as NumberField);
  }
}

function findNumberProblem(text: string, field: NumberField): string | null {
  const { min, max, step } = form.limits[field];
  const value = Number(text);
  if (text.trim() === "" || !Number.isFinite(value)) return `Enter a number of ${NUMBER_NAMES[field]}.`;
  if (value < min || (max !== null && value > max)) {
    return max === null ? `Enter ${min} or more.` : `Enter a number from ${min} to ${max}.`;
  }
  if (!Number.isInteger(value / step)) return step === 1 ? "Enter a whole number." : "Use whole or half bathrooms.";
  return null;
}

/** Only a private room can share its bathroom: the API rejects it for an entire home. */
function needsSharedAnswer(answers: Answers): boolean {
  return answers.room_type !== null && answers.room_type !== ENTIRE_HOME;
}

/** The request for the API. Call it only when no step has a problem. */
export function toListing(answers: Answers): ListingInput {
  if (answers.room_type === null || answers.property_group === null) throw new Error("the form is not complete");
  return {
    postcode: answers.postcode.trim(),
    room_type: answers.room_type,
    property_group: answers.property_group,
    accommodates: Number(answers.numbers.accommodates),
    bedrooms: Number(answers.numbers.bedrooms),
    beds: Number(answers.numbers.beds),
    bathrooms: Number(answers.numbers.bathrooms),
    bathroom_shared: needsSharedAnswer(answers) && answers.bathroom_shared === true,
    host_listings_count: Number(answers.numbers.host_listings_count),
    amenities: [...answers.amenities],
  };
}

interface FormOptions {
  answers: Answers;
  step: number;
  /** Problems to show at once, such as a postcode the API didn't accept. */
  problems?: Problems;
  /** A failure that no single answer caused. */
  failure?: string;
  onStep: (step: number) => void;
  onSubmit: () => void;
}

/** One step of the form. Answers are written into `answers` as they are given. */
export function formView({ answers, step, problems = {}, failure, onStep, onSubmit }: FormOptions): HTMLFormElement {
  const isLast = step === STEPS.length - 1;
  const fields = h("div");
  const nudge = h("div", { "aria-live": "polite" });
  const show = (found: Problems) => fields.replaceChildren(...stepFields(answers, step, found, () => show({})));
  show(problems);

  const refuse = (found: Problems) => {
    show(found);
    fields.querySelector<HTMLElement>("[aria-invalid=true]")?.focus();
  };
  const submit = h("button", { type: "submit", class: "button primary" }, isLast ? "See my market rate" : `Next: ${STEPS[step + 1].toLowerCase()}`);

  const next = async (hasConfirmedNone = false) => {
    const found = findProblems(answers, step);
    if (Object.keys(found).length > 0) return refuse(found);
    if (step === 0) {
      const label = submit.textContent;
      submit.disabled = true;
      submit.textContent = "Checking your postcode…";
      const postcode = answers.postcode.trim();
      const refusal = await checkPostcode(postcode);
      submit.disabled = false;
      submit.textContent = label;
      // The host may have left this step, or typed another postcode, while it was checked.
      if (!view.isConnected || answers.postcode.trim() !== postcode) return;
      if (refusal) return refuse({ postcode: refusal });
    }
    if (!isLast) return onStep(step + 1);
    if (answers.amenities.size === 0 && !hasConfirmedNone) {
      nudge.replaceChildren(noneOfThese(() => void next(true), () => nudge.replaceChildren()));
      nudge.querySelector("button")?.focus();
      return;
    }
    onSubmit();
  };

  const view = h(
    "form",
    {
      class: "card form",
      novalidate: true,
      onsubmit: (event) => {
        event.preventDefault();
        if (!submit.disabled) void next();
      },
    },
    progress(step),
    h("h2", { class: "visually-hidden", tabindex: "-1" }, `Step ${step + 1} of ${STEPS.length}: ${STEPS[step]}`),
    failure && h("p", { class: "failure", role: "alert" }, failure),
    fields,
    nudge,
    h(
      "div",
      { class: "actions" },
      step > 0 && h("button", { type: "button", class: "button", onclick: () => onStep(step - 1) }, "Back"),
      submit,
    ),
    privacyNote(),
  );
  return view;
}

function progress(step: number): HTMLElement {
  return h(
    "ol",
    { class: "steps", "aria-label": "Progress" },
    ...STEPS.map((label, index) =>
      h(
        "li",
        { class: index === step ? "current" : index < step ? "done" : "", "aria-current": index === step && "step" },
        h("span", { class: "dot", "aria-hidden": "true" }, index < step ? "✓" : index + 1),
        h("span", {}, label),
      ),
    ),
  );
}

function stepFields(answers: Answers, step: number, problems: Problems, refresh: () => void): HTMLElement[] {
  const number = (field: NumberField, label: string, hint?: string) =>
    numberField(answers, field, label, problems[field], hint);
  if (step === 0) {
    return [
      postcodeField(answers, problems.postcode),
      choiceField("room_type", "What are you listing?", form.room_types.map((value) => ({ value, label: roomTypeLabel(value) })), answers.room_type, problems.room_type, (value) => {
        answers.room_type = value;
      }),
      propertyField(answers, problems.property_group),
      number("host_listings_count", "How many London listings do you manage, including this one?"),
    ];
  }
  if (step === 1) {
    return [
      number("accommodates", "How many guests can stay?"),
      number("bedrooms", "Bedrooms", "0 for a studio"),
      number("beds", "Beds"),
      number("bathrooms", "Bathrooms", "Half steps are fine: 1.5 is a bathroom and a separate toilet"),
      ...(needsSharedAnswer(answers)
        ? [
            choiceField(
              "bathroom_shared",
              "Is the bathroom shared?",
              [
                { value: "yes", label: "Shared" },
                { value: "no", label: "Private" },
              ],
              answers.bathroom_shared === null ? null : answers.bathroom_shared ? "yes" : "no",
              problems.bathroom_shared,
              (value) => {
                answers.bathroom_shared = value === "yes";
              },
            ),
          ]
        : []),
    ];
  }
  return amenityFields(answers, refresh);
}

function field(name: string, label: Node, control: Node, problem: string | undefined, hint?: string): HTMLElement {
  return h(
    "div",
    { class: "field" },
    label,
    hint && h("p", { class: "muted small", id: `${name}-hint` }, hint),
    control,
    problem && h("p", { class: "problem", id: `${name}-problem` }, problem),
  );
}

function describedBy(name: string, problem: string | undefined, hint?: string): string | null {
  return [hint && `${name}-hint`, problem && `${name}-problem`].filter(Boolean).join(" ") || null;
}

function postcodeField(answers: Answers, problem: string | undefined): HTMLElement {
  const input = h("input", {
    id: "postcode",
    type: "text",
    value: answers.postcode,
    autocomplete: "postal-code",
    autocapitalize: "characters",
    spellcheck: "false",
    placeholder: "For example SW2 5BZ",
    "aria-invalid": problem ? "true" : null,
    "aria-describedby": describedBy("postcode", problem),
    oninput: () => {
      answers.postcode = input.value;
    },
  });
  return field("postcode", h("label", { for: "postcode" }, "Postcode"), input, problem);
}

function propertyField(answers: Answers, problem: string | undefined): HTMLElement {
  const select = h(
    "select",
    {
      id: "property_group",
      "aria-invalid": problem ? "true" : null,
      "aria-describedby": describedBy("property_group", problem),
      onchange: () => {
        answers.property_group = select.value || null;
      },
    },
    h("option", { value: "" }, "Choose…"),
    ...form.property_groups.map(({ value, label }) =>
      h("option", { value, selected: value === answers.property_group }, label),
    ),
  );
  return field("property_group", h("label", { for: "property_group" }, "Property type"), select, problem);
}

function choiceField(
  name: string,
  label: string,
  options: { value: string; label: string }[],
  chosen: string | null,
  problem: string | undefined,
  onChoose: (value: string) => void,
): HTMLElement {
  return h(
    "fieldset",
    { class: "field", "aria-describedby": describedBy(name, problem) },
    h("legend", {}, label),
    h(
      "div",
      { class: "choices" },
      ...options.map((option) =>
        h(
          "label",
          {},
          h("input", {
            type: "radio",
            name,
            value: option.value,
            checked: option.value === chosen,
            "aria-invalid": problem ? "true" : null,
            onchange: () => onChoose(option.value),
          }),
          h("span", {}, option.label),
        ),
      ),
    ),
    problem && h("p", { class: "problem", id: `${name}-problem` }, problem),
  );
}

function numberField(
  answers: Answers,
  name: NumberField,
  label: string,
  problem: string | undefined,
  hint?: string,
): HTMLElement {
  const { min, max, step } = form.limits[name];
  const input = h("input", {
    id: name,
    type: "text",
    inputmode: step === 1 ? "numeric" : "decimal",
    value: answers.numbers[name],
    autocomplete: "off",
    "aria-invalid": problem ? "true" : null,
    "aria-describedby": describedBy(name, problem, hint),
    oninput: () => {
      answers.numbers[name] = input.value;
    },
  });
  const change = (direction: 1 | -1) => {
    const current = Number(input.value);
    const moved = (Number.isFinite(current) ? current : min) + direction * step;
    input.value = String(Math.min(Math.max(moved, min), max ?? Infinity));
    answers.numbers[name] = input.value;
  };
  return field(
    name,
    h("label", { for: name }, label),
    h(
      "div",
      { class: "stepper" },
      h("button", { type: "button", "aria-label": `Fewer ${NUMBER_NAMES[name]}`, onclick: () => change(-1) }, "−"),
      input,
      h("button", { type: "button", "aria-label": `More ${NUMBER_NAMES[name]}`, onclick: () => change(1) }, "+"),
    ),
    problem,
    hint,
  );
}

function amenityFields(answers: Answers, refresh: () => void): HTMLElement[] {
  const total = form.amenity_groups.reduce((sum, group) => sum + group.amenities.length, 0);
  const ticked = h("p", { class: "muted small" });
  const countTicked = () => {
    ticked.textContent = `${answers.amenities.size} of ${total} ticked`;
  };
  countTicked();
  return [
    h(
      "p",
      { class: "field" },
      h("strong", {}, "Tick everything your listing has."),
      ` These are the ${total} amenities our model relies on most when estimating a market rate. A box left empty means your listing doesn’t have it.`,
    ),
    ...form.amenity_groups.map((group) =>
      h(
        "fieldset",
        { class: "field" },
        h("legend", {}, group.label),
        h(
          "div",
          { class: "amenities" },
          ...group.amenities.map(({ value, label }) =>
            h(
              "label",
              {},
              h("input", {
                type: "checkbox",
                value,
                checked: answers.amenities.has(value),
                onchange: (event) => {
                  if ((event.target as HTMLInputElement).checked) answers.amenities.add(value);
                  else answers.amenities.delete(value);
                  countTicked();
                },
              }),
              h("span", {}, label),
            ),
          ),
        ),
      ),
    ),
    h("div", { class: "ticked" }, ticked, h("button", { type: "button", class: "link", onclick: () => {
      answers.amenities.clear();
      refresh();
    } }, "Clear all")),
  ];
}

function noneOfThese(onConfirm: () => void, onReturn: () => void): HTMLElement {
  return h(
    "div",
    { class: "nudge", role: "group", "aria-label": "No amenities ticked" },
    h("p", {}, h("strong", {}, "None of these?"), " We’ll estimate a rate for a listing without any of them, not even a TV or a kettle."),
    h(
      "div",
      { class: "nudge-actions" },
      h("button", { type: "button", class: "button", onclick: onReturn }, "Go back and tick some"),
      h("button", { type: "button", class: "button", onclick: onConfirm }, "It has none of them"),
    ),
  );
}

/** What really happens to the answers (D64). Checked against the API's code and Cloud Run's logs. */
function privacyNote(): HTMLElement {
  return h(
    "details",
    { class: "privacy" },
    h("summary", {}, "We don’t save your answers. ", h("span", { class: "link" }, "What happens to them?")),
    h("p", {}, "We use them to work out this estimate, then forget them. Two other services help:"),
    h(
      "ul",
      {},
      h("li", {}, h("strong", {}, "postcodes.io"), " turns your postcode into a place on the map. It gets the postcode and nothing else you enter."),
      h(
        "li",
        {},
        h("strong", {}, "An AI model, through OpenRouter,"),
        " writes the explanation. It gets a few details of your listing, such as its size and sometimes its borough, but never your postcode. We only use AI providers that agree not to keep them.",
      ),
    ),
    h("p", {}, "Our web host, Google Cloud, logs each visit (IP address, browser and time) but not your answers. This site sets no cookies."),
  );
}
