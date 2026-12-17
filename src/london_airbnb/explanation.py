"""Write the Explanation: the short text beside a Market Rate (D46-D51).

The LLM never writes a fact. It writes tags such as ``[C1]``, the text is
checked, and :func:`fill_tags` puts in the numbers. When the LLM is slow, down
or fails the check twice, :func:`write_template` fills the same tags instead.
"""

import asyncio
import logging
import re
import time
from typing import Any, Literal

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from london_airbnb.drivers import PriceDriver
from london_airbnb.predict import PRICE_MONTH, ComparableListing, ListingRates

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
EXPLAINER_MODEL = "openai/gpt-6.1-terra"
TIME_LIMIT_SECONDS = 10.0
MAX_ATTEMPTS = 2
# The cap counts reasoning tokens too, so the effort stays low. Together they bound the cost of a call.
MAX_ANSWER_TOKENS = 2000
REASONING_EFFORT = "low"
MIN_NAMED_COMPARABLES = 3
MAX_WORDS = 130
COMPARABLES_NOTE = (
    f"These are Airbnb's own prices from {PRICE_MONTH}, for different stays."
)

_TAG = re.compile(r"\[[^\[\]]*\]")
_DOUBLED_WORD = re.compile(r"\b(\w+) \1\b", re.IGNORECASE)
_SENTENCE_START = re.compile(r"(^|[.!?]\s+|\n)([a-z])")
_BANNED_IN_REPLY = {
    "a digit": re.compile(r"\d"),
    "a number, currency or percent word": re.compile(
        r"[£$€%]|\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|half|"
        r"twice|double|triple|quarter|pounds?|percent|per cent)\b",
        re.IGNORECASE,
    ),
    "Airbnb, which the tags already name": re.compile(r"\bairbnb", re.IGNORECASE),
    "formatting": re.compile(r"[*_#`]|^\s*[-•]", re.MULTILINE),
    "the words of a tag's phrase": re.compile(r"\bother details\b", re.IGNORECASE),
    "a cause": re.compile(r"\b(pull|push|because|due to)(s|ed|ing)?\b", re.IGNORECASE),
    # A safety net only: it cannot recognise every rewording (D48).
    "a promise or advice": re.compile(
        r"\b(add|adding|install\w*|upgrad\w*|invest\w*|earn\w*|boost\w*|profit\w*|revenue|"
        r"income|gain\w*|potential\w*|consider|should|could|would|if you|charge|room to|"
        r"(rais|increas|lift|improv)(e|es|s|ing) your|cost(s|ing)? you|bring(s|ing)? in)\b",
        re.IGNORECASE,
    ),
}

# How much a reply may claim, and how the note that allows it starts.
_AMOUNT_WORDS = {
    "all": (re.compile(r"\b(all|every|each)\b", re.IGNORECASE), re.compile("All ")),
    "none": (re.compile(r"\bnone\b", re.IGNORECASE), re.compile("None ")),
    "most": (
        re.compile(
            r"\b(most(?= (of|comparable|similar|listings|homes|are|do|have|list|allow|sleep))|"
            r"mostly|majority)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\d|All |None "),
    ),
}

SYSTEM_PROMPT = f"""You explain to someone about to list a London home how our estimated nightly \
rate for it compares with similar listings nearby.

You write tags, and our code replaces each one with a phrase that holds the facts. The user \
message lists every tag and its phrase.
- Write the tag itself, like [D1], never the words of its phrase. Write each tag at most once, \
where its phrase fits the sentence.
- Never write a number yourself, as a digit or a word. Never write a price, a percentage, a \
currency or "Airbnb". Never count anything. The tags do all of that.
- [GAP] is required. It completes "Our weekday estimate for your listing is [GAP]".
- [D] tags are details of the listing, each with its effect in brackets. They are noun \
phrases, largest effect first: "What sets it apart most is [D1], followed by [D2]". Use every \
[D] tag. The effect already says higher or lower, so don't repeat the direction.
- [OTHER], when listed, is everything else, and is required: "The rest comes from [OTHER]."
- [C] tags are comparable listings, nearest first: "The closest is [C1]". Name as many as the \
user message asks for. Don't compare them with each other.

One [D] tag may come with a note: how the comparable listings differ from this one. If there \
is a note, put it into the first paragraph as one sentence in your own words, to help the host \
see why that detail stands out. Use "all", "none" or "most" as the note does, where "most" \
means more than half, and write no count. Say nothing else about how the comparable listings \
differ. Without a note, leave this out.

Describe what similar listings ask. Never say or hint that changing the home would change its \
rate, and give no advice. These details go together with higher or lower rates; they don't cause them.
- Good: "What sets it apart most is [D1]."
- Bad: "Adding a dishwasher would raise your rate." "It is held back by its size." "[D1] \
pulls the figure down." "There is room to charge more."

Use plain British English and short sentences, and speak to the host as "you". Don't praise the \
home, guess why a price is high or low, or describe anything that is not in a phrase. Plain \
text only: no headings, lists or bold.
Keep your own words under sixty, not counting the phrases."""

logger = logging.getLogger(__name__)


class Attempt(BaseModel):
    """One LLM reply, kept to compare models offline."""

    reply: str
    problems: list[str]
    seconds: float
    cost_usd: float | None


class Explanation(BaseModel):
    """The checked text a Prospective Host reads next to the Market Rate."""

    text: str
    source: Literal["llm", "template"]
    attempts: list[Attempt] = Field(default=[], exclude=True)


async def explain(
    rates: ListingRates,
    client: AsyncOpenAI | None,
    *,
    model: str = EXPLAINER_MODEL,
    reasoning_effort: str = REASONING_EFFORT,
    time_limit_seconds: float = TIME_LIMIT_SECONDS,
) -> Explanation:
    """Return the Explanation, always within the time limit.

    The LLM gets a second try when its first reply fails the check. Without a
    client, or when the LLM fails, the text comes from the template.
    """
    phrases, notes = build_phrases(rates), build_notes(rates)
    attempts: list[Attempt] = []
    if client is not None:
        try:
            async with asyncio.timeout(time_limit_seconds):
                await _ask_until_valid(
                    phrases, notes, client, model, reasoning_effort, attempts
                )
        except TimeoutError:
            logger.warning("%s took over %s s", model, time_limit_seconds)
        except openai.APIError as error:
            logger.warning("OpenRouter request failed: %s", type(error).__name__)
    if attempts and not attempts[-1].problems:
        reply, source = attempts[-1].reply, "llm"
    else:
        reply, source = write_template(phrases, notes), "template"
    return Explanation(
        text=_add_notes(fill_tags(reply, phrases), rates),
        source=source,
        attempts=attempts,
    )


def build_phrases(rates: ListingRates) -> dict[str, str]:
    """Return every tag the text may use, with the phrase that replaces it.

    Unticked amenities and the smallest drivers get no tag of their own: they count
    in ``[OTHER]`` (D42), so a text with every tag accounts for the whole gap.
    """
    comparison = rates.comparison
    if comparison.baseline == "london":
        baseline = "the average London listing in our data"
    else:
        baseline = f"our estimate for the {rates.n_comparables} comparable listings"
    gap = comparison.gap_pct
    phrases = {
        "[GAP]": (
            f"in line with {baseline}"
            if gap == 0
            else f"about {abs(gap)}% {'above' if gap > 0 else 'below'} {baseline}"
        )
    }
    named = _pick_text_drivers(rates)
    for number, driver in enumerate(named, start=1):
        effect = _format_effect(driver.effect_pct)
        phrases[f"[D{number}]"] = f"{driver.description} ({effect})"
    if comparison.text_other_details_pct != 0:
        effect = _format_effect(comparison.text_other_details_pct)
        details = "all other details" if named else "all details"
        phrases["[OTHER]"] = f"{details} together ({effect})"
    for number, comparable in enumerate(rates.comparables, start=1):
        phrases[f"[C{number}]"] = _describe_comparable(comparable)
    return phrases


def build_notes(rates: ListingRates) -> dict[str, str]:
    """Return the note of the largest driver that has one, by its ``[D]`` tag.

    Only one, because an LLM merges two: "most don't list a dishwasher or a lock" was
    written when each was true of 5 of the 8, but both together of only 4.
    """
    for number, driver in enumerate(_pick_text_drivers(rates), start=1):
        if driver.note is not None:
            return {f"[D{number}]": driver.note}
    return {}


def find_problems(
    reply: str, phrases: dict[str, str], notes: dict[str, str]
) -> list[str]:
    """Return every reason the LLM's reply may not be shown. An empty list means it passes."""
    tags = _TAG.findall(reply)
    own_words = _TAG.sub(" ", reply)
    problems = [
        f"it contains {name}: {match.group(0)!r}"
        for name, pattern in _BANNED_IN_REPLY.items()
        if (match := pattern.search(own_words))
    ]
    for name, (pattern, opening) in _AMOUNT_WORDS.items():
        # Catches "most" without any such note, not "most" about the wrong detail.
        if pattern.search(own_words) and not any(
            opening.match(note) for note in notes.values()
        ):
            problems.append(f"no note says {name!r} of the comparable listings")
    if unknown := sorted(set(tags) - set(phrases)):
        problems.append(f"unknown tags: {', '.join(unknown)}")
    if repeated := sorted({tag for tag in tags if tags.count(tag) > 1}):
        problems.append(f"repeated tags: {', '.join(repeated)}")
    if "[" in own_words or "]" in own_words:
        problems.append("it has an unmatched bracket")
    required = [tag for tag in phrases if not tag.startswith("[C")]
    problems += [f"{tag} is missing" for tag in required if tag not in tags]
    n_required = _count_required_comparables(phrases)
    n_named = len({tag for tag in tags if tag in phrases and tag.startswith("[C")})
    if n_named < n_required:
        problems.append(f"it names {n_named} [C] tags, not at least {n_required}")
    n_paragraphs = len(_split_paragraphs(reply))
    if n_paragraphs != _count_paragraphs(phrases):
        problems.append(
            f"it has {n_paragraphs} paragraphs, not {_count_paragraphs(phrases)}"
        )
    filled = fill_tags(reply, phrases)
    if match := _DOUBLED_WORD.search(filled):
        problems.append(f"it repeats a word once filled in: {match.group(0)!r}")
    n_words = len(filled.split())
    if n_words > MAX_WORDS:
        problems.append(
            f"it is {n_words} words long with the phrases, over {MAX_WORDS}"
        )
    return problems


def fill_tags(reply: str, phrases: dict[str, str]) -> str:
    """Return the reply with each known tag replaced and each sentence capitalised."""
    filled = _TAG.sub(lambda match: phrases.get(match.group(0), match.group(0)), reply)
    paragraphs = "\n\n".join(_split_paragraphs(filled))
    return _SENTENCE_START.sub(
        lambda match: match.group(1) + match.group(2).upper(), paragraphs
    )


def write_template(phrases: dict[str, str], notes: dict[str, str]) -> str:
    """Return a plain explanation as tags, with the note word for word."""
    details = [tag for tag in phrases if tag.startswith("[D")]
    sentences = ["Our weekday estimate for your listing is [GAP]."]
    if details:
        sentences.append(f"What sets it apart most is {_join(details)}.")
    sentences += notes.values()
    if "[OTHER]" in phrases:
        subject = "The rest" if details else "The difference"
        sentences.append(f"{subject} comes from [OTHER].")
    paragraphs = [" ".join(sentences)]
    if n_comparables := _count_required_comparables(phrases):
        noun = "listing is" if n_comparables == 1 else "listings are"
        closest = _join([f"[C{number}]" for number in range(1, n_comparables + 1)])
        paragraphs.append(f"The closest comparable {noun} {closest}.")
    return "\n\n".join(paragraphs)


def build_prompt(phrases: dict[str, str], notes: dict[str, str]) -> str:
    """Return the user message: the tags, their phrases, the notes and the shape of the answer."""
    tags = "\n".join(f"{tag} = {phrase}" for tag, phrase in phrases.items())
    if notes:
        tags += "\n\nNote:\n" + "\n".join(
            f"{tag}: {note}" for tag, note in notes.items()
        )
    n_comparables = _count_required_comparables(phrases)
    if n_comparables:
        shape = (
            "Write two short paragraphs, separated by an empty line. First what sets the "
            f"listing apart, then exactly {n_comparables} of the [C] tags."
        )
    else:
        shape = "Write one short paragraph on what sets the listing apart. There are no [C] tags."
    return f"{tags}\n\n{shape}"


def _pick_text_drivers(rates: ListingRates) -> list[PriceDriver]:
    return [driver for driver in rates.comparison.drivers if driver.is_in_text]


async def _ask_until_valid(
    phrases: dict[str, str],
    notes: dict[str, str],
    client: AsyncOpenAI,
    model: str,
    reasoning_effort: str,
    attempts: list[Attempt],
) -> None:
    """Append the LLM's replies to ``attempts``, stopping at the first that passes.

    The caller owns the list, so replies from before a timeout are kept.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(phrases, notes)},
    ]
    for _ in range(MAX_ATTEMPTS):
        start = time.perf_counter()
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=MAX_ANSWER_TOKENS,
            # OpenRouter's own fields. It maps the effort onto each provider's setting, and "zdr"
            # limits it to providers that don't keep the request: the website promises so (D64).
            extra_body={
                "reasoning": {"effort": reasoning_effort},
                "provider": {"zdr": True},
            },
        )
        reply = _read_reply(response)
        problems = find_problems(reply, phrases, notes)
        attempts.append(
            Attempt(
                reply=reply,
                problems=problems,
                seconds=time.perf_counter() - start,
                cost_usd=getattr(response.usage, "cost", None),
            )
        )
        if not problems:
            return
        logger.info("%s's reply was rejected: %s", model, "; ".join(problems))
        messages += [
            # Some providers reject an empty assistant message.
            {"role": "assistant", "content": reply or "(empty)"},
            {
                "role": "user",
                "content": f"Not accepted: {'; '.join(problems)}. Write it again in full.",
            },
        ]


def _read_reply(response: Any) -> str:
    """Return the reply's text. OpenRouter can answer 200 without choices or a message."""
    message = response.choices[0].message if response.choices else None
    return (message.content if message is not None else None) or ""


def _add_notes(text: str, rates: ListingRates) -> str:
    """Add the sentences the LLM must not be trusted with: low confidence and price source."""
    if rates.low_confidence_reason is not None:
        text = f"{rates.low_confidence_reason}, so treat this as a rough guide. {text}"
    if rates.comparables:
        text = f"{text} {COMPARABLES_NOTE}"
    return text


def _describe_comparable(comparable: ComparableListing) -> str:
    if comparable.room_type == "Private room":
        kind = "a private room"
    elif comparable.bedrooms == 0:
        kind = "a studio"
    else:
        article = "an" if comparable.bedrooms in (8, 11, 18) else "a"
        kind = f"{article} {comparable.bedrooms}-bedroom home"
    if comparable.distance_m == 0:
        distance = "very close by"
    elif comparable.distance_m < 1000:
        distance = f"about {comparable.distance_m} m away"
    else:
        distance = f"about {comparable.distance_m / 1000:.1f} km away"
    return f"{kind} {distance} at £{comparable.airbnb_price:,} a night on Airbnb"


def _format_effect(effect_pct: int) -> str:
    if effect_pct == 0:
        return "no clear effect"
    return f"about {abs(effect_pct)}% {'higher' if effect_pct > 0 else 'lower'}"


def _count_required_comparables(phrases: dict[str, str]) -> int:
    n_comparables = sum(tag.startswith("[C") for tag in phrases)
    return min(MIN_NAMED_COMPARABLES, n_comparables)


def _count_paragraphs(phrases: dict[str, str]) -> int:
    return 2 if _count_required_comparables(phrases) else 1


def _split_paragraphs(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def _join(tags: list[str]) -> str:
    if len(tags) == 1:
        return tags[0]
    return f"{', '.join(tags[:-1])} and {tags[-1]}"
