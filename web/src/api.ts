import { readEvents } from "./sse";
import type { Explanation, ListingInput, ListingRates } from "./types";

/** nginx (or Vite in development) forwards /api to the API on this same origin. */
const API_URL = "/api";

/** A request the API refused or never answered, with what the host can do about it. */
export class EstimateError extends Error {
  /** The form field to correct, or null when no single answer is at fault. */
  readonly field: string | null;

  constructor(message: string, field: string | null = null) {
    super(message);
    this.name = "EstimateError";
    this.field = field;
  }
}

/** Start the API if it is asleep, so it is awake by the time the form is filled in. */
export function wakeApi(): void {
  // If this fails, the estimate itself will say so.
  fetch(`${API_URL}/health`).catch(() => {});
}

/** How long step 1 waits for the postcode check. An API that is waking up takes longer. */
export const POSTCODE_CHECK_MS = 5000;

/**
 * Return why the API refuses this postcode, or null. Also null when it can't say in time:
 * the estimate checks the postcode again, so a slow check never holds the host up.
 */
export async function checkPostcode(postcode: string): Promise<string | null> {
  try {
    const response = await fetch(`${API_URL}/postcode`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ postcode }),
      signal: AbortSignal.timeout(POSTCODE_CHECK_MS),
    });
    return response.status === 422 ? (await readError(response)).message : null;
  } catch {
    return null;
  }
}

/**
 * Price a listing. `onRates` is called first, then the returned promise gives the explanation,
 * or null when the stream ended without one: the rates still stand.
 */
export async function estimate(
  listing: ListingInput,
  onRates: (rates: ListingRates) => void,
  signal: AbortSignal,
): Promise<Explanation | null> {
  let hasRates = false;
  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "content-type": "application/json", accept: "text/event-stream" },
      body: JSON.stringify(listing),
      signal,
    });
    if (!response.ok) throw await readError(response);
    if (!response.body) throw new EstimateError(UNAVAILABLE);
    for await (const event of readEvents(response.body)) {
      // An event may already be on its way when the host cancels.
      signal.throwIfAborted();
      if (event.name === "rates") {
        const rates = JSON.parse(event.data) as ListingRates;
        hasRates = true;
        onRates(rates);
      } else if (event.name === "explanation") {
        return JSON.parse(event.data) as Explanation;
      }
    }
  } catch (error) {
    if (signal.aborted || error instanceof EstimateError) throw error;
    if (!hasRates) throw new EstimateError("We couldn’t reach the estimator. Check your connection and try again.");
  }
  if (!hasRates) throw new EstimateError(UNAVAILABLE);
  return null;
}

const UNAVAILABLE = "The estimator isn’t answering properly. Please try again in a minute.";

async function readError(response: Response): Promise<EstimateError> {
  if (response.status === 503) {
    return new EstimateError("We can’t look up postcodes right now. Please try again in a minute.");
  }
  if (response.status !== 422) return new EstimateError(UNAVAILABLE);
  const body = (await response.json().catch(() => null)) as {
    detail?: { loc?: (string | number)[]; msg?: string }[];
  } | null;
  const detail = Array.isArray(body?.detail) ? body.detail[0] : undefined;
  const message = detail?.msg ?? "One of your answers wasn’t accepted.";
  return new EstimateError(message[0].toUpperCase() + message.slice(1), detail?.loc?.[1]?.toString() ?? null);
}
