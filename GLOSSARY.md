# London Airbnb Market Rate

A tool that tells someone about to list a London Airbnb what comparable listings ask per night, and explains why.

## Language

### Who and what is priced

**Listing**:
One bookable Airbnb unit in London: an entire home or a private room.
_Avoid_: Room, property, unit

**Prospective Host**:
The product's user: someone pricing a Listing before it has any booking history.
_Avoid_: Owner, user, existing host

**Listing Performance**:
What a Listing earns after launch: reviews, ratings, occupancy, availability, revenue and superhost status. A Prospective Host has none of it.
_Avoid_: Listing quality, track record

### Prices

**Price Quote**:
The nightly price Airbnb returned for one specific stay (a check-in date and a number of nights) when the data was scraped.
_Avoid_: Price, base price, listed price

**Market Rate**:
The nightly price that Comparable Listings ask. It is not the price that maximises a host's revenue.
_Avoid_: Optimal price, recommended price, fair price

**Market Range**:
The span expected to contain the asking price of 8 in 10 Listings like this one. It describes what the market asks, not what a host would earn.
_Avoid_: Margin of error, confidence interval, price estimate

**Reference Stay**:
The fixed stay a Market Rate is quoted for: 2 nights, 14 days ahead, checking in on a weekday or a weekend.
_Avoid_: Default dates

**Blocking Price**:
A Price Quote set absurdly high (or a placeholder) so that nobody books. It is not a real asking price.
_Avoid_: Outlier, luxury price

**Unverified Label**:
A Price Quote with too few Comparable Listings to check it for being a Blocking Price.
_Avoid_: Outlier

### Comparison

**Comparable Listing**:
Another host's Listing with the same room type, similar bedrooms and guests, and nearby: one of the nearest 8, at most one per host.
_Avoid_: Neighbour, similar listing, comp

**Low Confidence**:
A Listing whose Market Rate is unreliable because it has fewer than 5 Comparable Listings or has 6 or more bedrooms.
_Avoid_: Unverified, outlier

### The host form

**Form Amenity**:
One of the 30 amenities a Prospective Host can tick when describing a Listing: the ones the Market Rate relies on most, not the most common ones.
_Avoid_: Top amenity, common amenity
