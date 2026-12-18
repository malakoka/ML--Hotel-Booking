"""Booking input contract shared by the ADR and cancellation predictors.

The form is generated from `schema()`, so changing a field here changes both UI and validation.
"""

import calendar
from functools import lru_cache

from hotel_booking.data import MONTHS
from hotel_booking.preprocessing import RAW_INPUTS

from .data import canonical

NUMERIC = {
    # name: (label, min, max, default, group)
    "LeadTime": ("Lead time (days)", 0, 750, 45, "Stay"),
    "ArrivalDateYear": ("Arrival year", 2015, 2018, 2017, "Stay"),
    "ArrivalDateDayOfMonth": ("Arrival day", 1, 31, 20, "Stay"),
    "StaysInWeekendNights": ("Weekend nights", 0, 20, 1, "Stay"),
    "StaysInWeekNights": ("Week nights", 0, 50, 2, "Stay"),
    "Adults": ("Adults", 0, 10, 2, "Guests"),
    "Children": ("Children", 0, 10, 0, "Guests"),
    "Babies": ("Babies", 0, 10, 0, "Guests"),
    "PreviousCancellations": ("Previous cancellations", 0, 30, 0, "History"),
    "PreviousBookingsNotCanceled": ("Previous bookings kept", 0, 80, 0, "History"),
}

CATEGORICAL = {
    # name: (label, default, group, option limit)
    "Meal": ("Meal plan", "BB", "Booking", None),
    "MarketSegment": ("Market segment", "Online TA", "Booking", None),
    "DistributionChannel": ("Distribution channel", "TA/TO", "Booking", None),
    "ReservedRoomType": ("Reserved room type", "A", "Booking", None),
    "CustomerType": ("Customer type", "Transient", "Guests", None),
    "Agent": ("Travel agent", "9", "Booking", 40),
    "Company": ("Company", "NoCompany", "Booking", 25),
}

GROUPS = ["Stay", "Guests", "Booking", "History"]


@lru_cache(maxsize=1)
def _options() -> dict[str, list[str]]:
    data = canonical()
    result = {}
    for name, (_, _, _, limit) in CATEGORICAL.items():
        counts = data[name].astype(str).value_counts()
        values = list(counts.index[:limit]) if limit else list(counts.index)
        result[name] = values
    return result


def schema() -> dict:
    options = _options()
    fields = []
    for name in RAW_INPUTS:
        if name == "ArrivalDateMonth":
            fields.append({"name": name, "label": "Arrival month", "type": "select", "group": "Stay",
                           "default": "July", "options": list(MONTHS)})
        elif name == "IsRepeatedGuest":
            fields.append({"name": name, "label": "Repeated guest", "type": "boolean", "group": "History", "default": 0})
        elif name in NUMERIC:
            label, low, high, default, group = NUMERIC[name]
            fields.append({"name": name, "label": label, "type": "number", "group": group,
                           "min": low, "max": high, "default": default})
        else:
            label, default, group, _ = CATEGORICAL[name]
            fields.append({"name": name, "label": label, "type": "select", "group": group,
                           "default": default, "options": options[name]})
    return {"groups": GROUPS, "fields": fields}


def validate(booking: dict) -> dict:
    """Return a clean booking with exactly the model's raw inputs, or raise ValueError."""
    if not isinstance(booking, dict):
        raise ValueError("Booking must be an object.")

    unknown = set(booking) - set(RAW_INPUTS)
    missing = [name for name in RAW_INPUTS if name not in booking]
    if unknown or missing:
        raise ValueError(f"Missing fields: {missing}; unexpected fields: {sorted(unknown)}")

    clean, errors = {}, []
    for name in RAW_INPUTS:
        value = booking[name]
        if name in NUMERIC:
            _, low, high, _, _ = NUMERIC[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
                errors.append(f"{name} must be a whole number")
            elif not low <= value <= high:
                errors.append(f"{name} must be between {low} and {high}")
            else:
                clean[name] = int(value)
        elif name == "IsRepeatedGuest":
            if value not in (0, 1, True, False):
                errors.append("IsRepeatedGuest must be 0 or 1")
            else:
                clean[name] = int(value)
        elif name == "ArrivalDateMonth":
            if value not in MONTHS:
                errors.append("ArrivalDateMonth must be a month name")
            else:
                clean[name] = value
        else:
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{name} must be a non-empty text value")
            else:
                clean[name] = value.strip()

    if not errors:
        year, month, day = clean["ArrivalDateYear"], MONTHS[clean["ArrivalDateMonth"]], clean["ArrivalDateDayOfMonth"]
        if day > calendar.monthrange(year, month)[1]:
            errors.append("Arrival date does not exist")
        elif clean["StaysInWeekendNights"] + clean["StaysInWeekNights"] == 0:
            errors.append("The stay needs at least one night")
        elif clean["Adults"] + clean["Children"] + clean["Babies"] == 0:
            errors.append("The booking needs at least one guest")

    if errors:
        raise ValueError("; ".join(errors))

    return clean
