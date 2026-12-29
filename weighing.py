"""Enrich Cookidoo's ingredient links with explicit scale targets.

cookidoo-api 0.19 serializes the whole ingredient description as plain text.
TM7 needs the nested VOLUME annotation for automatic weighing. Contract:
https://vitaliemiron.github.io/cookidoo-mcp/docs/guided-cooking/

Only unambiguous amounts in grams are inferred. No conversion of cups, ml,
pieces, ranges or other units; no guess about partial ingredient quantities.
"""
import math
import re
from copy import deepcopy

_GRAMS = re.compile(
    r"^\s*(?P<amount>[0-9]+(?:[.,][0-9]{1,2})?)\s*"
    r"(?P<unit>grammi|grammo|grams|gram|gr|g)(?![\w.])",
    flags=re.IGNORECASE,
)
_AMBIGUOUS = re.compile(r"^\s*(?:[-–—+/]|(?:a|to|o|or)\s+\d)", re.IGNORECASE)


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _grams(text: str) -> tuple[int | float, str, dict[str, int]] | None:
    match = _GRAMS.match(text)
    if not match or _AMBIGUOUS.match(text[match.end():]):
        return None
    try:
        amount = float(match["amount"].replace(",", "."))
    except ValueError:
        return None
    if not math.isfinite(amount) or amount <= 0:
        return None
    value = int(amount) if amount.is_integer() else amount
    start, end = match.span("amount")[0], match.end("unit")
    position = {
        "offset": _utf16_length(text[:start]),
        "length": _utf16_length(text[start:end]),
    }
    return value, match["unit"], position


def _slot(text: str, position: object) -> str | None:
    """Read the selected phrase using Cookidoo's UTF-16 offsets."""
    if not isinstance(position, dict):
        return None
    offset, length = position.get("offset"), position.get("length")
    if type(offset) is not int or type(length) is not int or offset < 0 or length <= 0:
        return None
    raw = text.encode("utf-16-le")
    end = offset + length
    if end * 2 > len(raw):
        return None
    try:
        return raw[offset * 2:end * 2].decode("utf-16-le")
    except UnicodeDecodeError:
        return None


def add_weight_annotations(instructions: list) -> list:
    """Return a copy, adding only confirmed numeric gram targets to ingredient annotations."""
    output = deepcopy(instructions)
    for step in output:
        if not isinstance(step, dict) or not isinstance(step.get("text"), str):
            continue
        for annotation in step.get("annotations") or []:
            if not isinstance(annotation, dict) or annotation.get("type") != "INGREDIENT":
                continue
            data = annotation.get("data")
            if not isinstance(data, dict):
                continue
            original = data.get("description")
            if isinstance(original, str):
                desc = {"text": original, "annotations": []}
            elif isinstance(original, dict):
                desc = original
            else:
                continue
            text = desc.get("text")
            nested = desc.get("annotations", [])
            if not isinstance(text, str) or not isinstance(nested, list):
                continue
            if any(isinstance(a, dict) and a.get("type") == "VOLUME" for a in nested):
                continue
            weight = _grams(text)
            span = _slot(step["text"], annotation.get("position"))
            visible = _grams(span) if span is not None else None
            # The linked step must explicitly show the same weight. For partial
            # additions or ambiguous descriptions, keep the ingredient link
            # but do not program a potentially incorrect target.
            if weight is None or visible is None or weight[0] != visible[0]:
                continue
            amount, unit_text, pos = weight
            desc["annotations"] = [*nested, {
                "type": "VOLUME",
                "data": {"amount": amount, "unit": "gram", "unitText": unit_text},
                "position": pos,
            }]
            data["description"] = desc
    return output


def stored_weight_targets(instructions: list) -> list[tuple[int, int | float]]:
    """Read explicit gram targets actually stored by Cookidoo, never infer from text."""
    result = []
    for index, step in enumerate(instructions, 1):
        if not isinstance(step, dict):
            continue
        for annotation in step.get("annotations") or []:
            if not isinstance(annotation, dict) or annotation.get("type") != "INGREDIENT":
                continue
            data = annotation.get("data")
            desc = data.get("description") if isinstance(data, dict) else None
            if not isinstance(desc, dict):
                continue
            for volume in desc.get("annotations") or []:
                if not isinstance(volume, dict) or volume.get("type") != "VOLUME":
                    continue
                fields = volume.get("data")
                if not isinstance(fields, dict) or fields.get("unit") not in ("gram", "g"):
                    continue
                amount = fields.get("amount")
                if (type(amount) is int and amount > 0) or (
                    type(amount) is float and math.isfinite(amount) and amount > 0
                ):
                    result.append((index, amount))
    return result
