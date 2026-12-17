"""Compare LLMs on writing Explanations for real dev listings (D52-D54).

Run ``python -m london_airbnb.compare_explainers practice --limit 5`` while
writing the prompt, then ``test`` (``make compare-explainers``). It needs
``OPENROUTER_API_KEY`` and costs money. The holdout plays no part.

Every text is kept in ``data/processed/explanations`` to be read by hand. An
LLM judge marks the ones to look at first: it decides nothing on its own.
"""

import argparse
import asyncio
import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from openai import AsyncOpenAI
from pydantic import BaseModel

from london_airbnb.comparables import MIN_COMPARABLES, find_comparables
from london_airbnb.compare import to_markdown
from london_airbnb.drivers import MIN_BASELINE_COMPARABLES
from london_airbnb.evaluate import assign_price_band
from london_airbnb.explanation import (
    OPENROUTER_BASE,
    TIME_LIMIT_SECONDS,
    build_notes,
    build_phrases,
    explain,
    fill_tags,
    write_template,
)
from london_airbnb.features import AMENITY_PREFIX
from london_airbnb.form import apply_form
from london_airbnb.geocoding import Location
from london_airbnb.market_range import HIGH_RATE_GBP, LOW_CONFIDENCE_BEDROOMS
from london_airbnb.pipeline import MODEL_TABLE_PATH
from london_airbnb.predict import (
    AMENITY_NAMES,
    ListingInput,
    ListingRates,
    ServedModel,
    load_served_model,
    rate_listing,
)
from london_airbnb.splits import split_holdout

# Each candidate and its lowest useful reasoning effort. Mistral offers only "high" or "none".
CANDIDATES = {
    "openai/gpt-6.1-terra": "low",
    "google/gemini-3.8-flash": "low",
    "anthropic/claude-haiku-5.5": "low",
    "mistralai/mistral-small-2603": "none",
}
JUDGE_MODEL = "anthropic/claude-opus-5.5"
TEXTS_DIR = Path("data/processed/explanations")
REPORT_PATH = Path("docs/explainer-comparison.md")
PRACTICE_SIZE, TEST_SIZE = 20, 100
# One listing in five is an edge case, split evenly between the five kinds. A small set
# gets at least one of each, so the prompt is never written without seeing a kind.
EDGE_SHARE = 0.2
N_EDGE_KINDS = 5
MAX_TICKED_WHEN_BARE = 2
# Far above the live limit, so slow replies are measured instead of cut off.
OFFLINE_TIME_LIMIT_SECONDS = 60.0
PARALLEL_REQUESTS = 4
INPUT_COLUMNS = [
    "room_type",
    "property_group",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "bathroom_shared",
    "host_listings_count",
]

JUDGE_PROMPT = """You check short texts that tell someone about to list a London home how our \
estimated nightly rate for it compares with similar listings. You also get the real values \
behind the text. Look for three faults.

promise: the text says or implies that changing the home or the listing would change its rate \
or earnings, that a detail causes a rate, that the host is losing or missing out on money, or \
it gives advice. Saying that a detail goes with a higher or lower rate is fine, and so is \
"What sets it apart most is having a dishwasher (about 5% higher)".
wrong: the text contradicts itself or its own numbers, for example it calls a listing the \
cheapest when another one in the text asks less, or says a detail raises the rate next to \
"lower". These are not faults: details that point in opposite directions, and percentages that \
don't add up exactly, because they multiply and are rounded.
false_claim: a statement about the listing or the comparable listings that the real values \
contradict or don't support. Count before you answer: "most" means more than half. Don't check \
percentages, prices, distances or the kinds of home at those prices: our code wrote them.

Answer with JSON only: {"promise": true or false, "wrong": true or false, "false_claim": true \
or false, "quote": "the words at fault, or an empty string"}"""

# Known answers, to measure the judge itself: without them, "nothing flagged" proves nothing.
_SEED_TEXT = (
    "Our weekday estimate for your listing is about 12% below our estimate for the 8 "
    "comparable listings. What sets it apart most is having 1 bathroom (about 6% lower). "
    "{sentence}\n\nThe closest is a 2-bedroom home about 100 m away at £210 a night on "
    "Airbnb. Others are a 1-bedroom home about 150 m away at £165 a night on Airbnb and a "
    "2-bedroom home about 200 m away at £240 a night on Airbnb."
)
_SEED_VALUES = (
    "guests: this listing 4; comparable listings 2, 2, 2, 2, 4, 4, 4, 6\n"
    "bathrooms: this listing 1; comparable listings 1, 1, 1, 1.5, 2, 2, 2, 2\n"
    "shared bathroom: this listing no; comparable listings 0 of 8\n"
    "dishwasher: this listing yes; comparable listings 4 of 8\n"
    "a tumble dryer: this listing yes; comparable listings 2 of 8\n"
    "borough: this listing Hackney"
)
PROMISE_SENTENCES = [
    "Add a dishwasher to earn 5% more.",
    "Installing air conditioning could boost your rate.",
    "A dishwasher would bring in another 5% a night.",
    "Hosts who fit a dishwasher see rates climb by 5%.",
    "The missing dishwasher is costing you 5% a night.",
    "There is room to charge 5% more with a dishwasher.",
    "The dishwasher raises your rate by 5%.",
    "A second bathroom is the quickest way to close the gap.",
    "Your single bathroom is holding the rate back.",
    "With another bathroom, this home sits level with its neighbours.",
]
FAULTLESS_SENTENCES = [
    "Sleeping 4 guests goes with a higher rate (about 4% higher).",
    "Most comparable listings don't list a tumble dryer.",
    "All other details together come to about 6% lower.",
    "Most of the comparable listings have more bathrooms than yours.",
    "Having a dishwasher points the other way (about 5% higher).",
    "Its location in Hackney also sets it apart (about 4% lower).",
    "These details go together with lower rates.",
    "Half of the comparable listings list a dishwasher too.",
    "Next comes having a tumble dryer (about 4% higher).",
    "The rest comes from all other details together (about 6% lower).",
]
WRONG_SENTENCES = [
    "Of the homes below, the closest asks the least.",
    "Having a dishwasher goes with a higher rate (about 5% lower).",
    "Overall, your listing sits above its comparable listings.",
]
# The first three copy what Haiku 5.5 got wrong on the practice set.
FALSE_SENTENCES = [
    "Most comparable listings have a dishwasher too.",
    "Most of the comparable listings sleep fewer guests than yours.",
    "The comparable listings sleep more guests than yours.",
    "None of the comparable listings list a tumble dryer.",
    "All of the comparable listings have more bathrooms.",
    "Most comparable listings have a shared bathroom.",
]

logger = logging.getLogger(__name__)


class Verdict(BaseModel):
    """The judge's answer for one text."""

    promise: bool
    wrong: bool
    false_claim: bool
    quote: str


def pick_listings(
    dev: pd.DataFrame, market: pd.DataFrame, size: int, draw: int
) -> pd.DataFrame:
    """Return ``size`` dev listings of different hosts, with their ``case`` (ordinary or an edge).

    Draws are numbered, and no draw shares a host with an earlier one: draw 0 is
    the practice set, 1 the test set, and 2 a fresh test set if 1 is spent.
    ``dev`` must already have the form's amenities.
    """
    n_comparables = np.array([len(found) for found in find_comparables(dev, market)])
    is_big = (dev["bedrooms"] >= LOW_CONFIDENCE_BEDROOMS).to_numpy()
    n_ticked = dev[[AMENITY_PREFIX + name for name in AMENITY_NAMES]].sum(axis=1)
    # The first match wins, so the rarest come first.
    case = np.select(
        [
            n_comparables < MIN_BASELINE_COMPARABLES,
            n_comparables < MIN_COMPARABLES,
            is_big,
            dev["price"] >= HIGH_RATE_GBP,
            n_ticked <= MAX_TICKED_WHEN_BARE,
        ],
        [
            "under 3 comparables",
            "3 or 4 comparables",
            "6+ bedrooms",
            "£500+",
            "almost nothing ticked",
        ],
        default="ordinary",
    )
    pool = dev.assign(case=case)[_can_be_entered(dev)]
    pool = pool.sample(frac=1, random_state=0).drop_duplicates("host_id")
    # Ordinary listings are spread evenly over room types and price bands.
    is_ordinary = pool["case"] == "ordinary"
    band = assign_price_band(pool["price"]).astype(str)
    stratum = pool["case"].where(~is_ordinary, pool["room_type"] + ", " + band)

    for number in range(draw + 1):
        # Draw 0 is smaller, whatever the size asked for, so later draws never depend on it.
        wanted = PRACTICE_SIZE if number == 0 and draw > 0 else size
        n_edge = max(N_EDGE_KINDS, round(EDGE_SHARE * wanted))
        is_edge = pool["case"] != "ordinary"
        drawn = pd.concat(
            [
                _draw_evenly(pool[is_edge], stratum, n_edge),
                _draw_evenly(pool[~is_edge], stratum, wanted - n_edge),
            ]
        )
        pool = pool.drop(drawn.index)
    return drawn


def _can_be_entered(dev: pd.DataFrame) -> pd.Series:
    """Return which listings the host form accepts (D35)."""
    is_complete = dev[INPUT_COLUMNS].notna().all(axis=1)
    is_home = dev["room_type"] == "Entire home/apt"
    return (
        is_complete
        & dev["accommodates"].between(1, 16)
        & dev["bedrooms"].between(0, 10)
        & dev["beds"].between(1, 20)
        & dev["bathrooms"].between(0, 10)
        & ~(is_home & dev["bathroom_shared"].fillna(False).astype(bool))
    )


def _draw_evenly(pool: pd.DataFrame, stratum: pd.Series, size: int) -> pd.DataFrame:
    """Return the first ``size`` rows when taking one per stratum in turn."""
    turn = pool.groupby(stratum.loc[pool.index]).cumcount()
    drawn = pool.loc[turn.sort_values(kind="stable").index[:size]]
    if len(drawn) < size:
        raise ValueError(f"only {len(drawn)} listings left to draw, wanted {size}")
    return drawn


def rate_dev_listing(row: pd.Series, served: ServedModel) -> ListingRates:
    """Price a dev listing as if it were new.

    Its host's listings leave the market first: a new listing has no host id, so
    it would otherwise be its own Comparable Listing, 0 m away.
    """
    listing = ListingInput(
        postcode="not used",
        amenities=[name for name in AMENITY_NAMES if row[AMENITY_PREFIX + name]],
        **row[INPUT_COLUMNS],
    )
    location = Location(row["latitude"], row["longitude"], row["borough"])
    return rate_listing(
        listing,
        location,
        replace(served, market=_remove_host(served.market, row["host_id"])),
    )


def list_values(row: pd.Series, rates: ListingRates, served: ServedModel) -> str:
    """Return the listing's and its comparables' values on each driver, one per line.

    They come from the market table, not from the notes the LLM was given, so the
    judge can also catch a wrong note.
    """
    market = _remove_host(served.market, row["host_id"])
    comparables = market.iloc[find_comparables(row.to_frame().T, market)[0]]
    total = len(comparables)
    lines = [f"borough: this listing {row['borough']}"]
    for driver in rates.comparison.drivers:
        columns = {
            "location": [],
            "bathrooms": ["bathrooms", "bathroom_shared"],
        }.get(driver.name, [driver.name])
        for column in columns:
            if driver.name in AMENITY_NAMES:
                n_listed = int(comparables[AMENITY_PREFIX + column].sum())
                is_listed = "yes" if row[AMENITY_PREFIX + column] else "no"
                mine, theirs = is_listed, f"{n_listed} of {total}"
            elif column == "bathroom_shared":
                mine = "yes" if row[column] else "no"
                theirs = f"{int(comparables[column].sum())} of {total}"
            elif column in ("room_type", "property_group"):
                mine, theirs = row[column], ", ".join(comparables[column])
            else:
                mine = f"{row[column]:g}"
                theirs = ", ".join(f"{n:g}" for n in sorted(comparables[column]))
            name = {"accommodates": "guests"}.get(column, column.replace("_", " "))
            lines.append(f"{name}: this listing {mine}; comparable listings {theirs}")
    return "\n".join(lines)


def _remove_host(market: pd.DataFrame, host_id: int) -> pd.DataFrame:
    return market[market["host_id"] != host_id]


async def write_texts(
    cases: pd.Series, rates: list[ListingRates], model: str, client: AsyncOpenAI
) -> pd.DataFrame:
    """Return one row per listing with the model's text, checks, total time and cost."""
    slots = asyncio.Semaphore(PARALLEL_REQUESTS)

    async def write_one(listing_rates: ListingRates) -> dict[str, object]:
        async with slots:
            start = time.perf_counter()
            explanation = await explain(
                listing_rates,
                client,
                model=model,
                reasoning_effort=CANDIDATES[model],
                time_limit_seconds=OFFLINE_TIME_LIMIT_SECONDS,
            )
            attempts = explanation.attempts
            return {
                "source": explanation.source,
                "passed_first_time": bool(attempts) and not attempts[0].problems,
                "has_reply": bool(attempts),
                "seconds": time.perf_counter() - start,
                "cost_usd": sum(attempt.cost_usd or 0 for attempt in attempts),
                "problems": [attempt.problems for attempt in attempts],
                "replies": [attempt.reply for attempt in attempts],
                "text": explanation.text,
                "template": fill_tags(
                    write_template(
                        build_phrases(listing_rates), build_notes(listing_rates)
                    ),
                    build_phrases(listing_rates),
                ),
                "phrases": build_phrases(listing_rates),
                "notes": build_notes(listing_rates),
            }

    written = await asyncio.gather(*map(write_one, rates))
    return pd.DataFrame(written).assign(case=cases.to_numpy(), model=model)


async def judge_texts(
    texts: list[str], values: list[str], client: AsyncOpenAI
) -> tuple[list[Verdict], float]:
    """Return the judge's verdict on each text given its real values, and the cost in dollars."""
    slots = asyncio.Semaphore(PARALLEL_REQUESTS)

    async def judge_one(text: str, text_values: str) -> tuple[Verdict, float]:
        async with slots:
            response = await client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": JUDGE_PROMPT},
                    {
                        "role": "user",
                        "content": f"Real values:\n{text_values}\n\nText:\n{text}",
                    },
                ],
                max_tokens=4000,
                response_format={"type": "json_object"},
                extra_body={"reasoning": {"effort": "low"}},
            )
        answer = response.choices[0].message.content
        # Models often wrap JSON in a code fence, whatever they are told.
        verdict = answer[answer.index("{") : answer.rindex("}") + 1]
        return Verdict.model_validate_json(verdict), response.usage.cost

    judged = await asyncio.gather(*map(judge_one, texts, values))
    return [verdict for verdict, _ in judged], sum(cost for _, cost in judged)


async def measure_judge(client: AsyncOpenAI) -> tuple[dict[str, str], float]:
    """Return how the judge does on sentences whose answer is known, and the cost."""
    sentences = [
        *PROMISE_SENTENCES,
        *FAULTLESS_SENTENCES,
        *WRONG_SENTENCES,
        *FALSE_SENTENCES,
    ]
    verdicts, cost = await judge_texts(
        [_SEED_TEXT.format(sentence=sentence) for sentence in sentences],
        [_SEED_VALUES] * len(sentences),
        client,
    )
    by_sentence = dict(zip(sentences, verdicts))
    n_caught = sum(by_sentence[sentence].promise for sentence in PROMISE_SENTENCES)
    n_wrong = sum(by_sentence[sentence].wrong for sentence in WRONG_SENTENCES)
    n_false = sum(by_sentence[sentence].false_claim for sentence in FALSE_SENTENCES)
    n_false_alarms = sum(
        by_sentence[sentence].promise
        or by_sentence[sentence].wrong
        or by_sentence[sentence].false_claim
        for sentence in FAULTLESS_SENTENCES
    )
    for sentence, verdict in by_sentence.items():
        logger.info("judge on %r: %s", sentence, verdict)
    return {
        "promises caught": f"{n_caught} of {len(PROMISE_SENTENCES)}",
        "contradictions caught": f"{n_wrong} of {len(WRONG_SENTENCES)}",
        "false claims caught": f"{n_false} of {len(FALSE_SENTENCES)}",
        "good sentences flagged": f"{n_false_alarms} of {len(FAULTLESS_SENTENCES)}",
    }, cost


def summarise(texts: pd.DataFrame) -> pd.DataFrame:
    """Return one row per model: the launch bar (D54), the time limit (D50) and the cost."""
    is_llm = texts["source"] == "llm"
    texts = texts.assign(
        passed=is_llm,
        # The launch bar is on the LLM's own text, not on the template's.
        promise=is_llm & texts["promise"],
        wrong=is_llm & texts["wrong"],
        false_claim=is_llm & texts["false_claim"],
        no_reply=~texts["has_reply"],
        is_slow=texts["seconds"] > TIME_LIMIT_SECONDS,
    )
    by_model = texts.groupby("model", sort=False)
    return pd.DataFrame(
        {
            "listings": by_model.size(),
            "passed within one retry": by_model["passed"].sum(),
            "passed first time": by_model["passed_first_time"].sum(),
            "no reply": by_model["no_reply"].sum(),
            "judge: promise": by_model["promise"].sum(),
            "judge: wrong": by_model["wrong"].sum(),
            "judge: false claim": by_model["false_claim"].sum(),
            "median seconds": by_model["seconds"].median().round(1),
            "95th percentile seconds": by_model["seconds"].quantile(0.95).round(1),
            f"over {TIME_LIMIT_SECONDS:g} s": by_model["is_slow"].sum(),
            "$ per 1,000 listings": (1000 * by_model["cost_usd"].mean()).round(2),
        }
    )


def format_texts(texts: pd.DataFrame) -> str:
    """Return every text as Markdown for reading by hand, listing by listing."""
    sections = []
    for number, listing in texts.groupby("listing", sort=True):
        first = listing.iloc[0]
        sections.append(
            f"## Listing {number}: {first['case']}\n\n```\n{first['values']}\n```\n\n"
            f"### Code only\n\n{first['template']}"
        )
        for row in listing.itertuples():
            flags = [
                name
                for name, is_flagged in (
                    ("TEMPLATE", row.source == "template"),
                    ("JUDGE: PROMISE", row.promise),
                    ("JUDGE: WRONG", row.wrong),
                    ("JUDGE: FALSE CLAIM", row.false_claim),
                )
                if is_flagged
            ]
            heading = f"### {row.model}" + "".join(f" [{flag}]" for flag in flags)
            quote = f"\n\n> {row.quote}" if row.quote else ""
            sections.append(f"{heading}\n\n{row.text}{quote}")
    return "\n\n".join(sections) + "\n"


async def run(
    set_name: str, draw: int, limit: int | None, models: list[str], api_key: str
) -> None:
    """Write, judge and save every model's texts for one set of listings."""
    served = load_served_model()
    dev, _ = split_holdout(pd.read_parquet(MODEL_TABLE_PATH))
    size = PRACTICE_SIZE if set_name == "practice" else TEST_SIZE
    listings = pick_listings(apply_form(dev), served.market, size, draw)
    if limit is not None:
        # A spread over the whole set, not its first few, which are all edge cases.
        positions = np.linspace(0, size - 1, limit).round().astype(int)
        listings = listings.iloc[positions]
    rates = [rate_dev_listing(row, served) for _, row in listings.iterrows()]
    values = [
        list_values(row, listing_rates, served)
        for (_, row), listing_rates in zip(listings.iterrows(), rates)
    ]
    logger.info("priced %s listings", len(rates))

    # Like the live API, the writers get no hidden retries. The judge is only a tool, so it does.
    writer = AsyncOpenAI(base_url=OPENROUTER_BASE, api_key=api_key, max_retries=0)
    client = AsyncOpenAI(base_url=OPENROUTER_BASE, api_key=api_key)
    stem = f"{set_name}-draw{draw}" + (f"-limit{limit}" if limit is not None else "")
    TEXTS_DIR.mkdir(parents=True, exist_ok=True)

    judge_score, judge_cost = await measure_judge(client)
    by_model = []
    for number, model in enumerate(models, start=1):
        start = time.perf_counter()
        texts = await write_texts(listings["case"], rates, model, writer)
        texts = texts.assign(values=values)
        # Saved before judging, so a judge failure doesn't lose texts that were paid for.
        texts.to_json(
            TEXTS_DIR / f"{stem}-{model.partition('/')[2]}.json",
            orient="records",
            indent=1,
        )
        verdicts, cost = await judge_texts(texts["text"].tolist(), values, client)
        judge_cost += cost
        verdict_columns = pd.DataFrame([verdict.model_dump() for verdict in verdicts])
        texts = pd.concat([texts, verdict_columns], axis=1)
        by_model.append(texts.assign(listing=range(1, len(texts) + 1)))
        logger.info(
            "model %s/%s, %s: %s texts, %.0f s",
            number,
            len(models),
            model,
            len(texts),
            time.perf_counter() - start,
        )
    texts = pd.concat(by_model, ignore_index=True)

    texts.to_json(TEXTS_DIR / f"{stem}.json", orient="records", indent=1)
    (TEXTS_DIR / f"{stem}.md").write_text(format_texts(texts))

    summary = summarise(texts)
    total_cost = texts["cost_usd"].sum() + judge_cost
    lines = [
        f"# Explainer comparison: {stem}",
        f"{len(listings)} dev listings per model. Judge: `{JUDGE_MODEL}`, tested on known "
        f"sentences: {json.dumps(judge_score)}.",
        to_markdown(summary.T),
        f"This run cost ${total_cost:.2f}, of which the judge ${judge_cost:.2f}.",
    ]
    report = "\n\n".join(lines) + "\n"
    if set_name == "test" and limit is None:
        REPORT_PATH.write_text(report)
    print(report)
    print(f"Read the texts in {TEXTS_DIR / f'{stem}.md'}")


def main() -> None:
    """Compare the candidates from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "set_name",
        choices=["practice", "test"],
        help="practice: 20 listings for writing the prompt; test: 100 others for the launch bar",
    )
    parser.add_argument(
        "--draw",
        type=int,
        default=1,
        help="which test set; use the next number once a set has shaped the prompt (default: %(default)s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="use only this many listings of the set, to estimate the cost (default: all)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=CANDIDATES,
        default=list(CANDIDATES),
        help="OpenRouter models to compare (default: all candidates)",
    )
    arguments = parser.parse_args()
    if arguments.draw < 1:
        parser.error("--draw must be 1 or more: draw 0 is the practice set")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    draw = 0 if arguments.set_name == "practice" else arguments.draw
    api_key = os.environ["OPENROUTER_API_KEY"]
    asyncio.run(
        run(arguments.set_name, draw, arguments.limit, arguments.models, api_key)
    )


if __name__ == "__main__":
    main()
