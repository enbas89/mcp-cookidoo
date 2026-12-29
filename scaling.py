"""Read-only proportional draft generation for Cookidoo created recipes.

Only explicit leading quantities are scaled. Linked step phrases and ingredient
references are updated together, so numeric scale targets are rebuilt on upload.
The calculation never changes heat, speed, time, accessory or baking instructions.
"""
import re
from decimal import ROUND_HALF_UP, Decimal

from schemas import CustomRecipe, Step

_NUMBER = re.compile(
    r"^\s*(?P<value>[0-9]{1,6}(?:[.,][0-9]{1,2})?)(?=\s|[^\W\d_])",
    flags=re.UNICODE,
)
_AMBIGUOUS = re.compile(
    r"^\s*(?:\d|[¼½¾⅐-⅞]|(?:[a-z]+\.?\s*)?(?:[-–—+/]|(?:a|to|o|or|x)\s+\d))",
    flags=re.IGNORECASE,
)
_MEASURE = re.compile(r"^\s*(?:g|grammi|grammo|gr|kg|ml|l|mg)\b", re.IGNORECASE)


def _scaled_text(text: str, ratio: Decimal, decimal_separator: str) -> tuple[str, str | None]:
    match = _NUMBER.match(text)
    if not match or _AMBIGUOUS.match(text[match.end():]):
        return text, "quantità non numerica o ambigua"
    value = Decimal(match["value"].replace(",", "."))
    if value <= 0:
        return text, "quantità non positiva"
    exact = value * ratio
    rounded = exact.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if rounded <= 0:
        return text, "quantità troppo piccola per un ricalcolo sicuro"
    formatted = format(rounded.normalize(), "f")
    if "." in match["value"]:
        sep = "."
    elif "," in match["value"]:
        sep = ","
    else:
        sep = decimal_separator
    formatted = formatted.replace(".", sep)
    start, end = match.span("value")
    result = text[:start] + formatted + text[end:]
    warning = None
    if rounded != exact:
        warning = "quantità arrotondata a due decimali"
    if rounded != rounded.to_integral_value() and not _MEASURE.match(text[end:]):
        warning = "quantità frazionaria: verificare come misurarla"
    return result, warning


def scale_recipe(
    recipe: CustomRecipe, servings: int, decimal_separator: str = ","
) -> tuple[CustomRecipe, list[str]]:
    """Create a draft. Never writes to Cookidoo and never guesses missing quantities."""
    if type(servings) is not int or not 1 <= servings <= 20:
        raise ValueError("Il numero di porzioni deve essere un intero da 1 a 20.")
    if servings == recipe.servings:
        return recipe.model_copy(deep=True), []
    ratio = Decimal(servings) / Decimal(recipe.servings)
    warnings = [
        "Controllare capacità del boccale e degli accessori, teglia e tempi di cottura.",
        "Tempi, temperatura e velocità restano invariati: adattarli se necessario.",
        "Verificare anche le quantità non collegate a un ingrediente nei passaggi e nei consigli.",
    ]
    mapping = {}
    ingredients = []
    for line in recipe.ingredients:
        new_line, warning = _scaled_text(line, ratio, decimal_separator)
        mapping[line] = new_line
        ingredients.append(new_line)
        if warning:
            warnings.append(f"Ingrediente '{line}': {warning}.")
    steps = []
    for index, step in enumerate(recipe.steps, 1):
        if isinstance(step, str):
            steps.append(step)
            continue
        data = step.model_dump()
        replacements = []
        new_links = []
        for link in step.ingredients:
            new_ingredient = mapping[link.ingredient]
            new_text, warning = _scaled_text(link.text, ratio, decimal_separator)
            if link.text == link.ingredient:
                new_text = new_ingredient
            elif new_text == link.text and new_ingredient != link.ingredient:
                warnings.append(
                    f"Passaggio {index}: verificare la quantità di '{link.text}' non "
                    "esplicitamente indicata nel collegamento."
                )
            elif warning:
                warnings.append(f"Passaggio {index}, '{link.text}': {warning}.")
            start = step.text.find(link.text)
            if start < 0:
                raise ValueError(f"Passaggio {index}: collegamento ingrediente non trovato.")
            end = start + len(link.text)
            if any(start < e and b < end for b, e, _ in replacements):
                raise ValueError(
                    f"Passaggio {index}: collegamenti sovrapposti, serve un adattamento manuale."
                )
            replacements.append((start, end, new_text))
            new_links.append({"text": new_text, "ingredient": new_ingredient})
        text = step.text
        for start, end, replacement in sorted(replacements, reverse=True):
            text = text[:start] + replacement + text[end:]
        data["text"], data["ingredients"] = text, new_links
        steps.append(Step.model_validate(data))
    result = CustomRecipe.model_validate({
        **recipe.model_dump(),
        "ingredients": ingredients,
        "steps": steps,
        "servings": servings,
    })
    return result, list(dict.fromkeys(warnings))
