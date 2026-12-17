"""The Market Rate API.

Run: ``uv run uvicorn api.fast:app --reload`` (``make run-api``).
"""

import logging
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.sse import EventSourceResponse, ServerSentEvent
from openai import AsyncOpenAI
from pydantic import BaseModel

from london_airbnb.explanation import OPENROUTER_BASE, explain
from london_airbnb.geocoding import (
    GeocodingUnavailableError,
    OutsideLondonError,
    UnknownPostcodeError,
    geocode_postcode,
)
from london_airbnb.predict import (
    ListingInput,
    ListingRates,
    Postcode,
    load_served_model,
    predict,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model before taking requests, so an image with bad files fails to start."""
    app.state.served = load_served_model()
    app.state.llm = _make_llm_client()
    with httpx.Client() as client:
        app.state.client = client
        yield


def _make_llm_client() -> AsyncOpenAI | None:
    """Return an OpenRouter client, or None without a key: the rates work without an LLM."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        logger.warning("OPENROUTER_API_KEY is not set: explanations use the template")
        return None
    # explain() retries within its own time limit.
    return AsyncOpenAI(base_url=OPENROUTER_BASE, api_key=api_key, max_retries=0)


app = FastAPI(title="London Airbnb Market Rate", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    """Health check."""
    return {"status": "ok"}


@contextmanager
def _report_postcode_errors(postcode: str) -> Iterator[None]:
    """Turn a failed postcode lookup into an HTTP error.

    A postcode that is unknown or outside London is a 422, in the same shape as
    any other invalid field. If the postcode lookup is down, it is a 503.
    """
    try:
        yield
    except (UnknownPostcodeError, OutsideLondonError) as error:
        raise RequestValidationError(
            [
                {
                    "type": "postcode",
                    "loc": ("body", "postcode"),
                    "msg": str(error),
                    "input": postcode,
                }
            ]
        ) from error
    except GeocodingUnavailableError as error:
        raise HTTPException(503, str(error)) from error


class PostcodeInput(BaseModel):
    """A postcode to check before the rest of the form is filled in."""

    postcode: Postcode


@app.post("/postcode", status_code=204)
def check_postcode(check: PostcodeInput, request: Request) -> None:
    """Accept a London postcode, or refuse it as ``/predict`` would.

    A POST, because Cloud Run logs URLs and the website promises that a host's
    answers are not logged (D64).
    """
    with _report_postcode_errors(check.postcode):
        geocode_postcode(check.postcode, request.app.state.client)


def price_listing(listing: ListingInput, request: Request) -> ListingRates:
    """Price the listing before the response starts, so a failure still gets its own status."""
    with _report_postcode_errors(listing.postcode):
        return predict(listing, request.app.state.served, request.app.state.client)


@app.post("/predict", response_class=EventSourceResponse)
async def predict_rates(
    rates: Annotated[ListingRates, Depends(price_listing)], request: Request
) -> AsyncIterator[ServerSentEvent]:
    """Stream what comparable London listings ask per night, then why.

    Two server-sent events. ``rates`` comes at once, with the weekday and weekend
    rates, the price drivers and the comparable listings. ``explanation`` follows
    within about 10 seconds: ``text``, and ``source`` ("llm" or "template").
    """
    yield ServerSentEvent(event="rates", data=rates)
    yield ServerSentEvent(
        event="explanation", data=await explain(rates, request.app.state.llm)
    )
