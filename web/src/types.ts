/** What `POST /predict` takes and streams back. Mirrors src/london_airbnb/predict.py and drivers.py. */

export interface ListingInput {
  postcode: string;
  room_type: string;
  property_group: string;
  accommodates: number;
  bedrooms: number;
  beds: number;
  bathrooms: number;
  bathroom_shared: boolean;
  host_listings_count: number;
  amenities: string[];
}

export interface StayRate {
  rate: number;
  low: number;
  high: number;
}

export interface ComparableListing {
  airbnb_price: number;
  airbnb_price_note: string;
  distance_m: number;
  room_type: string;
  property_group: string;
  bedrooms: number;
  accommodates: number;
}

export interface PriceDriver {
  name: string;
  description: string;
  comparison: string | null;
  effect_pct: number;
  is_unticked_amenity: boolean;
  is_in_text: boolean;
}

export interface RateComparison {
  baseline: "comparables" | "london";
  baseline_rate: number;
  gap_pct: number;
  drivers: PriceDriver[];
  other_details_pct: number;
  text_other_details_pct: number;
}

export interface ListingRates {
  weekday: StayRate;
  weekend: StayRate;
  is_low_confidence: boolean;
  low_confidence_reason: string | null;
  n_comparables: number;
  comparables: ComparableListing[];
  comparison: RateComparison;
  borough: string;
  model_version: string;
}

export interface Explanation {
  text: string;
  source: "llm" | "template";
}
