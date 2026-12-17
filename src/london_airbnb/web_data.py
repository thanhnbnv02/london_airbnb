"""Write the data the website shares with the Python code, so the two cannot drift apart.

Run ``python -m london_airbnb.web_data`` (``make web-data``) whenever the form, the
amenities or their wording change. A test fails while the saved file is out of date.
"""

import json
from pathlib import Path
from typing import Any

from london_airbnb.drivers import AMENITY_PHRASES, PROPERTY_NAMES
from london_airbnb.features import OTHER_PROPERTY_GROUP
from london_airbnb.predict import AMENITY_NAMES, PROPERTY_GROUP_NAMES, ListingInput

WEB_DATA_DIR = Path("web/src/generated")
FORM_FILE = "form.json"
NUMBER_FIELDS = (
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "host_listings_count",
)
AMENITY_GROUPS = {
    "Kitchen": [
        "dishwasher",
        "microwave",
        "hot_water_kettle",
        "coffee_maker",
        "dishes_and_silverware",
        "wine_glasses",
        "dining_table",
    ],
    "Bathroom and laundry": [
        "bathtub",
        "hair_dryer",
        "conditioner",
        "body_soap",
        "dryer",
        "iron",
        "laundromat_nearby",
    ],
    "Comfort": [
        "tv",
        "dedicated_workspace",
        "air_conditioning",
        "portable_fans",
        "extra_pillows_and_blankets",
        "crib",
        "books_and_reading_material",
    ],
    "Outside and building": [
        "patio_or_balcony",
        "outdoor_furniture",
        "outdoor_dining_area",
        "elevator",
        "free_street_parking",
    ],
    "Safety and rules": [
        "lock_on_bedroom_door",
        "safe",
        "exterior_security_cameras_on_property",
        "pets_allowed",
    ],
}
# The explanation's phrase for these doesn't work as a label on its own.
_LABELS = {"pets_allowed": "Pets allowed", OTHER_PROPERTY_GROUP: "Something else"}


def build_form() -> dict[str, Any]:
    """Return the form's options, limits and labels, taken from what the API accepts."""
    grouped = [name for names in AMENITY_GROUPS.values() for name in names]
    if sorted(grouped) != sorted(AMENITY_NAMES):
        raise ValueError(
            "AMENITY_GROUPS must hold each Form Amenity once; "
            f"check {sorted(set(grouped) ^ set(AMENITY_NAMES)) or 'for repeats'}"
        )
    fields = ListingInput.model_json_schema()["properties"]
    return {
        "room_types": fields["room_type"]["enum"],
        "property_groups": [
            {"value": name, "label": _write_label(name, PROPERTY_NAMES[name])}
            for name in PROPERTY_GROUP_NAMES
        ],
        "limits": {
            name: {
                "min": fields[name]["minimum"],
                "max": fields[name].get("maximum"),
                "step": fields[name].get("multipleOf", 1),
            }
            for name in NUMBER_FIELDS
        },
        "postcode_max_length": fields["postcode"]["maxLength"],
        "amenity_groups": [
            {
                "label": label,
                "amenities": [
                    {"value": name, "label": _write_label(name, AMENITY_PHRASES[name])}
                    for name in names
                ],
            }
            for label, names in AMENITY_GROUPS.items()
        ],
    }


def _write_label(name: str, phrase: str) -> str:
    """Return the phrase as a form label: "a dishwasher" becomes "Dishwasher"."""
    if name in _LABELS:
        return _LABELS[name]
    label = phrase.removeprefix("a ").removeprefix("an ")
    return label[0].upper() + label[1:]


def main() -> None:
    """Write every data file of the website."""
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = WEB_DATA_DIR / FORM_FILE
    path.write_text(json.dumps(build_form(), indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
