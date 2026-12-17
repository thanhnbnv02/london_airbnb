import form from "./generated/form.json";

export const ENTIRE_HOME = "Entire home/apt";

const PROPERTY_LABELS = new Map(form.property_groups.map(({ value, label }) => [value, label]));

export function pounds(amount: number): string {
  return `£${amount.toLocaleString("en-GB")}`;
}

/** "+6%", "−13%" or "0%", with a real minus sign. */
export function signedPercent(percent: number): string {
  if (percent === 0) return "0%";
  return `${percent > 0 ? "+" : "−"}${Math.abs(percent)}%`;
}

export function count(amount: number, noun: string): string {
  return `${amount} ${noun}${amount === 1 ? "" : "s"}`;
}

export function roomTypeLabel(roomType: string): string {
  return roomType === ENTIRE_HOME ? "Entire home" : roomType;
}

export function propertyLabel(propertyGroup: string): string {
  return PROPERTY_LABELS.get(propertyGroup) ?? propertyGroup;
}

export function bedroomsLabel(bedrooms: number): string {
  return bedrooms === 0 ? "Studio" : count(bedrooms, "bedroom");
}

/** Distances are rounded to 50 m by the API, because Airbnb's map points are not exact. */
export function distanceLabel(metres: number): string {
  if (metres === 0) return "Very close by";
  if (metres < 1000) return `About ${metres} m away`;
  return `About ${(metres / 1000).toFixed(1)} km away`;
}

export function capitalise(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
