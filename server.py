"""
Cookidoo MCP Server

Main server file containing MCP tool definitions for interacting with Cookidoo.
"""

import hashlib
import hmac
import json
import os
import re
import tomllib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import ValidationError

from cookidoo_service import CookidooService, load_cookidoo_settings
from guided import from_raw
from recipe_images import decode_cover
from scaling import scale_recipe
from schemas import CustomRecipe, Step
from weighing import _grams, stored_weight_targets

PROMPTS_DIR = Path(__file__).parent
VERSION = tomllib.loads((PROMPTS_DIR / "pyproject.toml").read_text())["project"]["version"]
READ_ONLY = {"readOnlyHint": True, "openWorldHint": True}
WRITE = {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True}

# Module-level authenticated session, created lazily on first use
_cookidoo_service: CookidooService | None = None


@asynccontextmanager
async def lifespan(server: FastMCP) -> AsyncIterator[None]:
    try:
        yield
    finally:
        if _cookidoo_service is not None:
            await _cookidoo_service.close()


mcp = FastMCP(
    "cookidoo-mcp-server",
    version=VERSION,
    instructions=(
        "Tools for the Thermomix Cookidoo platform: search recipes, read them, and create "
        "or edit the user's own custom recipes. Always show a recipe to the user and get "
        "explicit approval before creating or updating it. For the Italian TM7 workflow, "
        "use the configured device (TM7 by default) on new and updated recipes; "
        "verify the saved model with get_custom_recipe. For a model-only correction use "
        "update_custom_recipe with recipe_json containing only device, after explicit approval. "
        "Write recipes in Italian; use one separate guided step per ingredient weighing or "
        "ingredient addition, and a separate guided step for every machine operation. "
        "Never combine ingredient weighing with a cooking preset in the same step by default. "
        "For a machine-only operation use text exactly {settings}, no verb or trailing "
        "punctuation, with one settings entry. Put substantive instructions in a separate "
        "preceding step; this allows TM7 to render a dedicated action card. "
        "Link the full visible ingredient quantity and name to its exact ingredient-list entry. "
        "Write weighed ingredients as unambiguous quantities in grams (e.g. 124 g). "
        "The server encodes matching numeric gram weights as nested scale targets. "
        "For every weighed ingredient intended for use outside the mixing bowl, use a dedicated "
        "linked weighing step: place an empty suitable container on the Bimby lid and weigh "
        "the exact gram quantity there, then use a separate plain-text step for cutting, "
        "adding to an external bowl, topping or other manual preparation. Never send the "
        "ingredient into the mixing bowl merely to weigh it. Do not combine external use "
        "and weighing in a single linked step or re-link the already weighed ingredient. "
        "Example: 'Posizionare un recipiente sul coperchio del Bimby e pesare 150 g di "
        "pomodorini.' (linked); next, 'Tagliare i pomodorini a metà e aggiungerli alla pasta "
        "nella ciotola.' (plain text). "
        "Every quantified ingredient must have its own exact linked weighing or addition step. "
        "For ingredients used in several additions, list the separate quantities explicitly. "
        "Do not invent gram conversions or targets for pieces or q.b.; use exact grams when appropriate. "
        "The server rejects incomplete guided structures before any recipe write, even if a client "
        "has cached older tool instructions. It also reads the saved recipe and checks the exact "
        "scale targets, linked ingredients, presets, portions and configured machine model. "
        "Do not report success unless the server confirms the verification. Never repeat a creation "
        "after an ID has been returned, even if verification fails. Physical TM7 operation is not "
        "verified remotely; explain this limitation. A stored scale target or activated scale "
        "does not establish automatic ingredient check-off. Do not promise automatic check-off.  If the required tools, model or credits are "
        "unavailable, stop and tell the user rather than improvising an incomplete recipe. "
        "When the user requests different portions of an existing recipe, use "
        "scale_custom_recipe for a read-only proportional draft. Review warnings, "
        "machine/oven times and capacity, show the revised recipe and obtain explicit "
        "approval before saving. Keep the original portion count unless asked to overwrite. "
        "For every new recipe, generate a realistic dish-specific original cover with the "
        "available image-generation tool (or use a user-supplied authorized photo). Show the "
        "recipe and cover to the user for approval; then upload both together. Pass the "
        "actual JPEG/PNG base64 bytes in cover_image_base64 inside recipe_json. Never invent "
        "base64 or a photo URL. A cover is mandatory through the ChatGPT connector. "
        "The authenticated Claude family connector alone may save without a cover when unavailable; "
        "show the recipe and obtain explicit approval before upload, optionally using without_image: true. "
        "In all other cases stop if no valid cover is available. For existing recipes preserve the cover unless the user "
        "requests a change; use set_custom_recipe_image for photo-only updates."
    ),
    lifespan=lifespan,
)


def _get_service() -> CookidooService:
    global _cookidoo_service
    if _cookidoo_service is None:
        try:
            _cookidoo_service = CookidooService(load_cookidoo_settings())
        except ValueError as e:
            raise ToolError(f"Configuration error: {e}") from e
    return _cookidoo_service


def _steps(value: list[str | Step] | str) -> list[str | Step]:
    """Accept a list of plain or structured steps, or a string with one step per line."""
    if isinstance(value, str):
        return _lines(value, strip_numbering=True)
    steps: list[str | Step] = []
    for step in value:
        steps += [step] if isinstance(step, Step) else _lines([step], strip_numbering=True)
    return steps


def _lines(value: list[str] | str, strip_numbering: bool = False) -> list[str]:
    """Accept a list, or a string with one item per line (commas are kept)."""
    items = value.split("\n") if isinstance(value, str) else value
    if strip_numbering:
        items = [re.sub(r"^\s*(\d+[.)-]|[-•*])\s*", "", item) for item in items]
    return [item.strip() for item in items if item.strip()]


def _split_list(text: str) -> list[str]:
    """Split on newlines if present, otherwise on commas."""
    parts = text.split("\n") if "\n" in text else text.split(",")
    return [part.strip() for part in parts if part.strip()]


def _parse_recipe_json(recipe_json: str) -> CustomRecipe:
    try:
        return CustomRecipe.model_validate_json(recipe_json)
    except ValidationError as e:
        raise ToolError(f"Invalid recipe data: {e}") from e


def _minutes(seconds: int | None) -> str:
    return f"{round(seconds / 60)} min" if seconds else "?"


def _strip_markup(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()


@mcp.tool(annotations=READ_ONLY)
async def connect_to_cookidoo() -> str:
    """
    Authenticate with Cookidoo using the credentials from the environment / .env file.

    Optional: every other tool connects automatically on first use. Call this to
    check the configuration or to force a fresh login.
    """
    service = _get_service()
    try:
        await service.login()
    except Exception as e:
        raise ToolError(f"Connection failed: {e}") from e
    return f"Connected to {service.localization_url} as {service.settings.email}"


@mcp.tool(annotations=READ_ONLY)
async def search_recipes(
    query: str = "",
    ingredients: str = "",
    max_total_time: int | None = None,
    max_results: int = 10,
) -> str:
    """
    Search the Cookidoo recipe catalogue.

    Use this to find inspiration or recipes based on what is in the fridge, then pass
    the returned IDs to get_recipe_details.

    Args:
        query: Free-text query (e.g. "risotto", "quick soup")
        ingredients: Ingredients that must be used, comma- or newline-separated
        max_total_time: Maximum total time in minutes
        max_results: Maximum number of recipes to return (default: 10)
    """
    if not (query or ingredients):
        raise ToolError("Provide a query and/or a list of ingredients.")
    try:
        result = await _get_service().search_recipes(
            query=query,
            ingredients=_split_list(ingredients),
            max_total_time=max_total_time,
            max_results=max_results,
        )
    except Exception as e:
        raise ToolError(f"Search failed: {e}") from e

    if not result.recipes:
        return "No recipes found. Try fewer or more common ingredients."
    lines = [f"Found {len(result.recipes)} recipes:", ""]
    for i, hit in enumerate(result.recipes, 1):
        lines.append(f"{i}. {hit.name}\n   ID: {hit.id} | {hit.url}")
    return "\n".join(lines)



async def _weighing_diagnostics(recipe_id: str, *, custom: bool) -> str:
    """Read only recipe payloads from the existing authenticated Cookidoo API.

    Restrict identifiers and returned fields; never return credentials, HTTP
    headers, cookies, account identifiers or hypermedia URLs.
    """
    from cookidoo_api.const import CUSTOM_RECIPES_PATH_ACCEPT

    pattern = r"[0-9A-HJKMNP-TV-Z]{26}" if custom else r"r[0-9]+"
    if not re.fullmatch(pattern, recipe_id):
        raise ToolError("Invalid diagnostic recipe ID.")
    api = await _get_service().client()
    await api._ensure_endpoints()
    rel = "customer-recipes:recipe-details" if custom else "recipe:details"
    url = api.api_endpoint / api._path(rel).format(
        **api.localization.__dict__, id=recipe_id
    )
    kwargs = {"headers": {"ACCEPT": CUSTOM_RECIPES_PATH_ACCEPT}} if custom else {}
    raw = await api._request_json("get", url, "read-only weighing diagnostics", **kwargs)
    if not isinstance(raw, dict):
        raise ToolError("Unexpected diagnostic recipe payload.")
    result = {"source": rel, "recipe_id": recipe_id, "root_keys": sorted(raw)}
    if custom:
        content = raw.get("recipeContent") or {}
        result["content_keys"] = sorted(content)
        result["workStatus"] = raw.get("workStatus")
        for key in ("tools", "tool", "recipeMetadata", "ingredients", "recipeIngredient", "instructions", "recipeInstructions"):
            if key in content:
                result[key] = content[key]
    else:
        for key in ("id", "title", "recipeIngredientGroups", "recipeStepGroups", "thermomixVersions", "recipeMetadata", "recipeType"):
            if key in raw:
                result[key] = raw[key]
    def safe(value):
        if isinstance(value, dict):
            return {k: safe(v) for k, v in value.items()
                    if not re.search(r"password|token|cookie|authorization|email|profile|owner|userId|_links|href|url", k, re.I)}
        if isinstance(value, list):
            return [safe(v) for v in value]
        return value
    return "WEIGHING DIAGNOSTICS (read-only; not device execution JSON)\n" + json.dumps(
        safe(result), indent=2, ensure_ascii=False
    )


@mcp.tool(annotations=READ_ONLY)
async def get_recipe_details(recipe_id: str) -> str:
    """
    Get the full details of a Cookidoo catalogue recipe: ingredients, steps, times.

    Args:
        recipe_id: The Cookidoo recipe ID (e.g. "r59322", "r907015"). Prefix diagnostic: for read-only raw weighing metadata.
    """
    if recipe_id.startswith("diagnostic:official:"):
        return await _official_execution_diagnostic(recipe_id.removeprefix("diagnostic:official:"))
    if recipe_id == "diagnostic:tm7-discovery":
        return await _tm7_public_discovery()
    if recipe_id == "diagnostic:mobile":
        return await _mobile_weighing_diagnostics()
    if recipe_id.startswith("diagnostic:device:"):
        return await _device_payload_diagnostic(recipe_id.removeprefix("diagnostic:device:"))
    if recipe_id.startswith("diagnostic:"):
        return await _weighing_diagnostics(recipe_id.removeprefix("diagnostic:"), custom=False)
    try:
        recipe = await _get_service().get_recipe_details(recipe_id)
    except Exception as e:
        raise ToolError(f"Failed to get recipe details: {e}") from e

    lines = [
        f"Name: {recipe.name}",
        f"ID: {recipe.id}",
        f"Servings: {recipe.serving_size}",
        f"Active time: {_minutes(recipe.active_time)}",
        f"Total time: {_minutes(recipe.total_time)}",
        f"Difficulty: {recipe.difficulty}",
    ]
    if recipe.utensils:
        lines.append(f"Utensils: {', '.join(recipe.utensils)}")

    lines += ["", "Ingredients:"]
    for ingredient in recipe.ingredients:
        line = "  - " + " ".join(p for p in (ingredient.description, ingredient.name) if p)
        if ingredient.preparation:
            line += f", {ingredient.preparation}"
        lines.append(line)

    step_number = 0
    for group in recipe.step_groups:
        lines += ["", f"{group.title}:" if group.title else "Steps:"]
        for step in group.recipe_steps:
            step_number += 1
            lines.append(f"{step_number}. {_strip_markup(step.formatted_text)}")

    if recipe.notes:
        lines += ["", "Notes:", *(f"  - {_strip_markup(note)}" for note in recipe.notes)]
    lines += ["", f"URL: {recipe.url}"]
    return "\n".join(lines)


@mcp.tool(annotations=READ_ONLY)
async def list_custom_recipes() -> str:
    """List the custom recipes created on the user's Cookidoo account."""
    try:
        recipes = await _get_service().list_custom_recipes()
    except Exception as e:
        raise ToolError(f"Failed to list custom recipes: {e}") from e

    if not recipes:
        return "No custom recipes on this account yet."
    return "\n".join(
        f"- {r.name} ({r.serving_size} servings, {_minutes(r.total_time)})\n  ID: {r.id} | {r.url}"
        for r in recipes
    )


@mcp.tool(annotations=READ_ONLY)
async def get_custom_recipe(recipe_id: str) -> str:
    """
    Get one of the user's custom recipes as JSON, in the format expected by
    update_custom_recipe. Use it as the starting point before editing. Steps with
    machine settings or ingredient links come back as structured steps.

    Args:
        recipe_id: The custom recipe ID returned by list_custom_recipes. Prefix diagnostic: for read-only raw weighing metadata.
    """
    if recipe_id.startswith("diagnostic:"):
        return await _weighing_diagnostics(recipe_id.removeprefix("diagnostic:"), custom=True)
    try:
        r, instructions = await _get_service().get_custom_recipe(recipe_id)
    except Exception as e:
        raise ToolError(f"Failed to get custom recipe: {e}") from e

    recipe = _custom_recipe_data(r, instructions)
    weights = stored_weight_targets(instructions)
    targets = "; ".join(f"step {step}: {amount:g} g" for step, amount in weights) or "none"
    models = ", ".join(str(getattr(tool, "value", tool)) for tool in getattr(r, "tools", [])) or "none"
    configured = _get_service().settings.device.value
    return (f"URL: {r.url}\nCover: {getattr(r, 'image', None) or 'none'}\n"
            f"Stored devices: {models}\nConfigured device: {configured}\n"
            f"Stored scale targets: {targets}\n\n"
            f"{json.dumps(recipe, indent=2, ensure_ascii=False)}")


def _custom_recipe_data(r, instructions: list) -> dict:
    return {
        "name": r.name,
        "ingredients": r.ingredients,
        "steps": [s if isinstance(s, str) else s.model_dump() for s in map(from_raw, instructions)],
        "servings": r.serving_size,
        "prep_time": max(1, round(r.active_time / 60)),
        "total_time": max(1, round(r.total_time / 60)),
        "hints": r.hints or None,
    }


@mcp.tool(annotations=READ_ONLY)
async def scale_custom_recipe(recipe_id: str, servings: int) -> str:
    """
    Prepare a proportional draft of an existing custom recipe for a different number
    of portions. Reread the source recipe; scale explicit ingredient amounts and
    their linked step text, without writing or creating any recipe.

    Review all warnings, cooking times, oven dish size and capacity, then show
    the draft to the user. Get explicit approval before upload or update.
    By default do not overwrite the original; follow the user's decision.

    Args:
        recipe_id: The custom recipe ID returned by list_custom_recipes
        servings: Desired number of portions, an integer from 1 to 20
    """
    if not 1 <= servings <= 20:
        raise ToolError("Il numero di porzioni deve essere da 1 a 20.")
    try:
        service = _get_service()
        r, instructions = await service.get_custom_recipe(recipe_id)
        source = CustomRecipe.model_validate(_custom_recipe_data(r, instructions))
        sep = "," if service.settings.language.split("-")[0] in ("it", "fr") else "."
        draft, warnings = scale_recipe(source, servings, sep)
    except Exception as e:
        raise ToolError(f"Impossibile adattare le porzioni: {e}") from e
    notes = "\n".join(f"- {warning}" for warning in warnings) or "- Nessuna variazione."
    return (
        f"Bozza non inviata | ID: {recipe_id} | {source.servings} → {servings} porzioni\n"
        f"URL: {r.url}\nAvvertenze:\n{notes}\n\n"
        f"{draft.model_dump_json(indent=2)}"
    )


@mcp.tool(annotations=READ_ONLY)
async def generate_recipe_structure(
    name: str,
    ingredients: list[str] | str,
    steps: list[str | Step] | str,
    servings: int = 4,
    prep_time: int = 30,
    total_time: int = 60,
    hints: list[str] | str = "",
) -> str:
    """
    Generate and validate a recipe structure ready for upload to Cookidoo.

    Returns a JSON structure to show to the user and then pass to
    upload_custom_recipe or update_custom_recipe. Rejects missing or mixed guided
    steps: every quantified ingredient must have a separate exact ingredient link,
    and each machine operation must have its own {settings} step.

    Args:
        name: Recipe name (required)
        ingredients: Ingredients with quantities, as a list (or one per line)
        steps: Cooking steps, as a list (or one per line). A step without machine settings
            or ingredient links is plain text. Otherwise it is an object whose text holds one
            {settings} placeholder per entry of settings; the server writes each setting into
            the text and presets it on the Thermomix. A setting's "mode" picks its fields
            (allowed values are in the schema): "manual" (default: time, temperature, speed,
            reverse), "dough", "browning", "steaming", "turbo", "rice_cooker", "warm_up",
            "blend". "ingredients" links words of the text to an ingredient line.
            For Italian TM7 recipes, create separate steps by default: one linked ingredient
            per weighing or addition, and one machine setting per cooking step. For a machine-only
            step, use text exactly {settings} (no prose or punctuation). Put any substantive
            instructions in the previous step. Include the
            requested quantity in each ingredient's highlighted text. For an ingredient used
            outside the mixing bowl, weigh it in a suitable container on the Bimby lid in
            its own linked step, then add or cut it in a separate plain-text step without
            linking it again. Example, two steps:
            {"text": "Mettere nel boccale 100 g di cipolla.", "ingredients": [
            {"text": "100 g di cipolla", "ingredient": "100 g di cipolla"}]} and
            {"text": "{settings}", "settings": [{"time": 180,
            "temperature": "120", "speed": "1"}]}
        servings: Number of servings (default: 4, range: 1-20)
        prep_time: Active preparation time in minutes (default: 30)
        total_time: Total time in minutes, at least prep_time (default: 60)
        hints: Optional cooking tips, as a list (or one per line)
    """
    try:
        recipe = CustomRecipe(
            name=name,
            ingredients=_lines(ingredients),
            steps=_steps(steps),
            servings=servings,
            prep_time=prep_time,
            total_time=total_time,
            hints=_lines(hints) or None,
        )
    except ValidationError as e:
        raise ToolError(f"Validation failed: {e}") from e
    _guided_targets(recipe)
    return recipe.model_dump_json(indent=2)


# The rule applies to the shared Italian recipe workflow, independent of client.
_EXTERNAL_DESTINATION = re.compile(
    r"\b(?:in|nella|nelle|nel|nei|sulla|sul|sulle|sui|all[aoe]|al|a)\s+"
    r"(?:(?:una?|la|le|il|lo|i|gli|propria|apposita|altra)\s+)*"
    r"(?:ciotol[ae]|terrina|insalatiera|piatt[oi]|tegli[ae]|padell[ae]|"
    r"pentol[ae]|casseruol[ae]|recipient[ei]|contenitor[ei]|vassoio|stampo|"
    r"pasta|insalata|impasto|composto|superficie|pirofila|coppett[ae]|bicchier[ei])\b|"
    r"\b(?:a parte|fuori dal boccale|all['’]esterno del boccale)\b",
    re.IGNORECASE,
)
_PLACE_ON_LID = re.compile(
    r"\b(?:posizionare|appoggiare|mettere|collocare|porre)\b.*?"
    r"\b(?:recipient[ei]|contenitor[ei]|ciotol[ae]|terrina|piatt[oi])\b.*?"
    r"\b(?:sul|sopra il|sopra al)\s+coperchio\b", re.IGNORECASE,
)
_WEIGH = re.compile(r"\bpesare\b", re.IGNORECASE)
_MANUAL_ACTION = re.compile(
    r"\b(?:(?:aggiung|un|vers|trasfer|distribu|guarn|decor|tagli|affett|"
    r"trit|mescol|amalgam|cond|sbucci|incorpor|cosparg|serv|mett|appoggi|"
    r"cuoc)(?:are|ere|ire|ar(?:lo|la|li|le)|er(?:lo|la|li|le)|ir(?:lo|la|li|le))|"
    r"tenere da parte)\b", re.IGNORECASE,
)


def _external_weighing_error(text: str, ingredient_text: str) -> str | None:
    """Reject explicit external-destination weighing instructions that mix operations.

    Natural-language detection is deliberately conservative; the server's client
    instructions also require the canonical two-step pattern for all external uses.
    """
    before, _, after = text.partition(ingredient_text)
    context = before + " " + after
    lid = _PLACE_ON_LID.search(context)
    weigh = _WEIGH.search(context)
    external = _EXTERNAL_DESTINATION.search(context)
    # A standard direct addition to the mixing bowl needs no separate container.
    if not external and not lid:
        return None
    if not lid or not weigh or weigh.start() < lid.end():
        return ("per ingredienti destinati fuori dal boccale, posizionare un recipiente "
                "sul coperchio del Bimby e pesare in un passaggio collegato dedicato; "
                "eseguire l'aggiunta o la preparazione in un passaggio separato.")
    # Only the container placement and weighing belong to this linked step.
    actions = [m for m in _MANUAL_ACTION.finditer(context)
               if m.start() < lid.start() or m.start() >= weigh.end()]
    if actions:
        return ("non combinare la pesatura nel recipiente sul coperchio con "
                "l'aggiunta o la preparazione; usare un passaggio di testo separato.")
    return None


def _guided_targets(recipe: CustomRecipe) -> list[tuple[int, int | float]]:
    """Require the guided TM7 format before writes and derive expected scale targets."""
    errors: list[str] = []
    linked: dict[str, list[int]] = {}
    targets: list[tuple[int, int | float]] = []
    for number, step in enumerate(recipe.steps, 1):
        if isinstance(step, str):
            continue
        if step.settings and (step.text != "{settings}" or len(step.settings) != 1):
            errors.append(f"Passaggio {number}: usare un passaggio separato con solo {{settings}} e una impostazione.")
        if step.ingredients and (step.settings or len(step.ingredients) != 1):
            errors.append(f"Passaggio {number}: separare ciascun ingrediente dalla lavorazione e dagli altri ingredienti.")
        for link in step.ingredients:
            linked.setdefault(link.ingredient, []).append(number)
            if link.text != link.ingredient:
                errors.append(f"Passaggio {number}: evidenziare quantità e nome completi: {link.ingredient!r}.")
            expected = _grams(link.ingredient)
            visible = _grams(link.text)
            if expected is not None:
                if visible is None or visible[0] != expected[0]:
                    errors.append(f"Passaggio {number}: peso visibile non coerente con {link.ingredient!r}.")
                else:
                    targets.append((number, expected[0]))
                    external_error = _external_weighing_error(step.text, link.text)
                    if external_error:
                        errors.append(f"Passaggio {number}: {external_error}")
    for ingredient in recipe.ingredients:
        # Counted items also need a dedicated linked step; q.b. and optional
        # unquantified accompaniments do not have a numerical scale target.
        if not re.match(r"^\s*\d", ingredient):
            if re.search(r"\b\d+(?:[.,]\d+)?\s*(?:grammi|grammo|grams|gram|gr|g)\b", ingredient, re.IGNORECASE):
                errors.append(f"{ingredient!r}: indicare la quantità in grammi all\'inizio della riga.")
            continue
        appearances = linked.get(ingredient, [])
        if len(appearances) != 1:
            errors.append(f"{ingredient!r}: richiesto esattamente un passaggio dedicato e collegato; trovati {len(appearances)}.")
        if _grams(ingredient) is None and re.search(r"^\s*[\d.,\s/–—+\-]+(?:grammi|grammo|grams|gram|gr|g)\b", ingredient, re.IGNORECASE):
            errors.append(f"{ingredient!r}: specificare una quantità univoca in grammi.")
    if errors:
        raise ToolError("Ricetta guidata non valida; nessun salvataggio eseguito.\n- " + "\n- ".join(errors))
    return targets


async def _verify_saved_recipe(service, recipe_id: str, expected: CustomRecipe,
                               targets: list[tuple[int, int | float]]) -> str:
    """Read back persisted data; a write alone is not proof of correct saving."""
    try:
        stored, instructions = await service.get_custom_recipe(recipe_id)
        actual = CustomRecipe.model_validate(_custom_recipe_data(stored, instructions))
        actual_targets = stored_weight_targets(instructions)
        devices = [str(getattr(tool, "value", tool)) for tool in getattr(stored, "tools", [])]
        expected_device = service.settings.device.value
        issues = []
        if actual_targets != targets:
            issues.append(f"obiettivi di pesatura attesi {targets}, salvati {actual_targets}")
        if devices != [expected_device]:
            issues.append(f"modello atteso {expected_device}, salvato {devices}")
        if actual.name != expected.name or actual.servings != expected.servings or actual.ingredients != expected.ingredients:
            issues.append("titolo, porzioni o lista ingredienti non coincidono")
        if len(actual.steps) != len(expected.steps):
            issues.append("numero di passaggi non coincidente")
        else:
            for index, (wanted, read) in enumerate(zip(expected.steps, actual.steps), 1):
                wanted_links = [] if isinstance(wanted, str) else wanted.ingredients
                read_links = [] if isinstance(read, str) else read.ingredients
                wanted_settings = [] if isinstance(wanted, str) else wanted.settings
                read_settings = [] if isinstance(read, str) else read.settings
                if wanted_links != read_links or wanted_settings != read_settings:
                    issues.append(f"passaggio {index}: collegamenti o impostazioni macchina non coincidenti")
        if issues:
            return ("VERIFICA FALLITA dopo il salvataggio — non dichiarare completata la ricetta "
                    "e non crearne una nuova. ID: " + recipe_id + "\n- " + "\n- ".join(issues))
        details = "; ".join(f"passaggio {step}: {amount:g} g" for step, amount in actual_targets) or "nessuno previsto"
        return (f"VERIFICA SERVER OK: {len(actual_targets)}/{len(targets)} obiettivi di pesatura, "
                f"modello {expected_device}, ingredienti, porzioni e impostazioni verificati.\n"
                f"Obiettivi registrati: {details}.\n"
                "La prova fisica sul Bimby non è eseguita da remoto.")
    except Exception as exc:
        return (f"VERIFICA NON COMPLETATA dopo il salvataggio. ID: {recipe_id}. "
                f"Non creare duplicati; rileggere la ricetta. Errore: {exc}")


def _cover_bytes(value: str) -> bytes:
    try:
        return decode_cover(value)
    except ValueError as exc:
        raise ToolError(str(exc)) from None


def _recipe_object(value: str) -> dict:
    try:
        obj = json.loads(value)
    except (TypeError, ValueError):
        raise ToolError("Invalid recipe data: expected JSON object.") from None
    if not isinstance(obj, dict):
        raise ToolError("Invalid recipe data: expected JSON object.")
    return obj


def _verified_claude_cover_permission(data: dict) -> bool:
    """Only the authenticated ingress may authorize a coverless creation."""
    signature = data.pop("_claude_cover_permission", None)
    secret = os.environ.get("COOKIDOO_CLAUDE_INTERNAL_KEY", "")
    if not secret or not isinstance(signature, str) or not re.fullmatch(r"[a-f0-9]{64}", signature):
        return False
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    expected = hmac.new(secret.encode(), canonical.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)


@mcp.tool(annotations=WRITE)
async def upload_custom_recipe(recipe_json: str) -> str:
    """
    Create a brand new custom recipe on the user's Cookidoo account.

    Only call this after the user explicitly approved the recipe and any cover.
    ChatGPT requires an original generated or authorized user-provided photo.
    Add cover_image_base64 (actual JPEG/PNG bytes, max 10 MB) to the validated recipe JSON.
    Only the authenticated Claude family connector may omit the cover or use without_image: true.
    Do not invent image data. The server independently checks the connector permission.
    Any supplied image and all guided steps are validated before the write.
    After saving, the server reads back the model, ingredients, presets and explicit
    scale targets; only VERIFICA SERVER OK confirms success. Do not retry creation
    if an ID was already returned, including after a verification error.

    Args:
        recipe_json: Validated recipe JSON with cover_image_base64, except the authenticated Claude connector.
    """
    data = _recipe_object(recipe_json)
    claude_permission = _verified_claude_cover_permission(data)
    opt_out_present = "without_image" in data
    opt_out = data.pop("without_image", False)
    image = data.pop("cover_image_base64", None)
    if opt_out_present and (not claude_permission or opt_out is not True or image is not None):
        raise ToolError("without_image: true is available only through the authenticated Claude connector without a cover.")
    if image is None and not claude_permission:
        raise ToolError("A valid cover_image_base64 is mandatory for every new recipe on this connector.")
    cover = _cover_bytes(image) if image is not None else None
    recipe = _parse_recipe_json(json.dumps(data))
    targets = _guided_targets(recipe)
    try:
        service = _get_service()
        created = await service.create_custom_recipe(recipe, cover=cover)
    except Exception as e:
        raise ToolError(f"Upload failed: {e}") from e
    verification = await _verify_saved_recipe(service, str(created.id), recipe, targets)
    return (f"Recipe '{created.name}' saved.\nRecipe ID: {created.id}\nURL: {created.url}\n"
            f"Cover: {getattr(created, 'image', None) or 'none'}\n{verification}")



# Narrow experimental path for the user's designated recipe only.
# Keep the original Cookidoo-native recipe content for byte-structure restoration.
_WEIGHING_TEST_ID = "01MB1NJ341SD97AA7RCX91WF2D"
_WEIGHING_TEST_BASELINE = json.loads("{\"ingredients\":[{\"type\":\"INGREDIENT\",\"text\":\"100 g di acqua\"},{\"type\":\"INGREDIENT\",\"text\":\"50 g di farina 00\"}],\"instructions\":[{\"type\":\"STEP\",\"text\":\"Pesare 100 g di acqua e 50 g di farina 00\",\"annotations\":[{\"type\":\"INGREDIENT\",\"position\":{\"offset\":7,\"length\":14},\"data\":{\"description\":{\"text\":\"100 g di acqua\",\"annotations\":[]}}},{\"type\":\"INGREDIENT\",\"position\":{\"offset\":24,\"length\":17},\"data\":{\"description\":{\"text\":\"50 g di farina 00\",\"annotations\":[]}}}],\"missedUsages\":[]},{\"type\":\"STEP\",\"text\":\"Mescolare 1 min/velocità 5\",\"annotations\":[{\"type\":\"TTS\",\"position\":{\"offset\":10,\"length\":16},\"data\":{\"speed\":\"5\",\"time\":60}}],\"missedUsages\":[]}]}")


def _weighing_test_payload(variant: str) -> dict:
    if variant == "restore":
        return json.loads(json.dumps(_WEIGHING_TEST_BASELINE))
    if variant not in ("compare-units", "compare-catalog"):
        raise ToolError("Invalid weighing test variant.")
    entries = [("100 g di acqua", 100, "gram" if variant == "compare-units" else "g"), ("100 g di acqua", 100, "g")]
    steps = []
    for description, amount, unit in entries:
        prefix = "Aggiungere "
        qty = f"{amount} g"
        steps.append({
            "type": "STEP", "text": prefix + description + ".",
            "annotations": [{
                "type": "INGREDIENT", "position": {"offset": len(prefix), "length": len(description)},
                "data": {"description": {"text": description, "annotations": [{
                    "type": "VOLUME", "position": {"offset": 0, "length": len(qty)},
                    "data": {"amount": amount, "unit": unit, "unitText": "g"}
                }]}}
            }], "missedUsages": []
        })
    ingredients = [{"type": "INGREDIENT", "text": d} for d, _, _ in entries]
    if variant == "compare-catalog":
        # These fields were read from the official bread recipe r459885.
        # This is an experiment on a private recipe, not a change of origin or type.
        ref = "com.vorwerk.ingredients.Ingredient-rpf-54"
        catalog = {
            "localId": ref, "ingredient_ref": ref,
            "unit_ref": "11-unit-rdpf3", "quantity": {"value": 100},
            "unitNotation": "g", "ingredientNotation": "di acqua",
            "preparation": "", "optional": False,
            "icon": "https://assets.tmecosys.com/image/upload/{transformation}/icons/ingredient_icons/54",
        }
        ingredients[1].update(catalog)
        steps[1]["annotations"][0]["data"].update(catalog)
    return {"ingredients": ingredients, "instructions": steps}


async def _run_weighing_test(recipe_id: str, variant: str) -> str:
    """Only the specifically approved scratch recipe can be modified. No cooking is started."""
    if recipe_id != _WEIGHING_TEST_ID:
        raise ToolError("Experimental weighing update is restricted to Prova.")
    api = await _get_service().client()
    await api._ensure_endpoints()
    from cookidoo_api.const import CUSTOM_RECIPES_PATH_ACCEPT
    url = api.api_endpoint / api._path("customer-recipes:recipe-details").format(
        **api.localization.__dict__, id=recipe_id
    )
    async def read():
        obj = await api._request_json("get", url, "read weighing test", headers={"ACCEPT": CUSTOM_RECIPES_PATH_ACCEPT})
        content = obj.get("recipeContent", {})
        if content.get("name") != "Prova" or content.get("tools") != ["TM7"]:
            raise ToolError("Test recipe title or device changed; stop.")
        return {key: content.get(key) for key in ("ingredients", "instructions")}
    before = await read()
    known = [_weighing_test_payload(v) for v in ("restore", "compare-units", "compare-catalog")]
    if before not in known and not (variant == "restore" and all(
        any(before[key] == k[key] for k in known) for key in ("ingredients", "instructions")
    )):
        raise ToolError("Prova has changed since the saved baseline; do not overwrite.")
    wanted = _weighing_test_payload(variant)
    if before != wanted:
        try:
            # Patch only these two content sections on the existing recipe.
            await api._patch_custom_recipe(recipe_id, wanted, "weighing experiment")
        except Exception as exc:
            raise ToolError("Test write did not complete; reload Prova before any retry.") from exc
    actual = await read()
    if actual != wanted:
        return "TEST READ-BACK DIFFERS; inspect diagnostic before testing physically.\n" + json.dumps(actual, ensure_ascii=False)
    return "TEST DATA VERIFIED; physical auto-check not verified.\n" + json.dumps(actual, ensure_ascii=False)





async def _official_execution_diagnostic(recipe_id: str) -> str:
    """Discover first-party catalogue/official recipe links; read only."""
    from cookidoo_api.const import MOBILE_HOME_PATH, HAL_ACCEPT
    from yarl import URL
    from urllib.parse import urlsplit
    if not re.fullmatch(r"r[0-9]+", recipe_id):
        raise ToolError("Invalid catalogue diagnostic ID")
    api = await _get_service().client()
    base = URL("https://it.tmmobile.vorwerk-digital.com")
    def allowed(url):
        return url.scheme == "https" and not url.user and not url.password and (
            url.host == "cookidoo.it" or (url.host or "").endswith(".vorwerk-digital.com"))
    def links(doc):
        if not isinstance(doc, dict): return {}
        return {k: v.get("href") if isinstance(v, dict) else v
                for k,v in (doc.get("_links") or {}).items()
                if isinstance(v, str) or isinstance(v, dict) and isinstance(v.get("href"), str)}
    def display(href):
        u = urlsplit(href)
        return (u.netloc + u.path)[:350]
    async def get(url, accept=HAL_ACCEPT):
        if not allowed(url): raise ValueError("Not a first-party recipe endpoint")
        return await api._request_json("get", url, "official execution diagnostic", headers={"ACCEPT": accept})
    def error(exc):
        return {"error": type(exc).__name__, "status": getattr(exc.__cause__, "status", None)}
    def expand(target, values):
        target = target.replace("{/lang}", "/{lang}")
        target = re.sub(r"\{\?[^}]+\}", "", target)
        return target.format(**values)
    report = {"recipe": recipe_id, "services": {}, "catalogue": {}, "variants": {}, "execution_candidates": {}}
    root = links(await get(base / MOBILE_HOME_PATH))
    values = {"lang":"it-IT","language":"it-IT","locale":"it","country":"it","id":recipe_id,
              "recipeId": recipe_id, "recipe_id": recipe_id, "device":"TM7","model":"TM7","tmVersion":"TM7"}
    docs = {}
    for rel in ("tmde2:recipe-details","tmde2:north-fork","tmde2:mg","tmde2:customer-recipes",
                "tmde2:customer-devices","tmde2:foundation","tmde2:recipe-feed-v2",
                "tmde2:recipe-orchestrator","tmde2:rmi-config","tmde2:organize",
                "tmde2:collections","tmde2:collection-feed-v2","tmde2:ownership"):
        href = root.get(rel)
        if not href or "{" in href: continue
        try:
            url = base.join(URL(href))
            doc = links(await get(url))
            docs[rel] = (url, doc)
            report["services"][rel] = {k:display(v) for k,v in doc.items() if not re.search(r"token|auth|sign|key",k,re.I)}
        except Exception as exc:
            report["services"][rel] = error(exc)
    if "tmde2:recipe-details" in docs:
        url, doc = docs["tmde2:recipe-details"]
        try:
            target = url.join(URL(expand(doc["recipe:details"], values)))
            raw = await get(target, "application/vnd.vorwerk.recipe.embedded.hal+json")
            report["catalogue"] = {"keys": sorted(raw), "cluster":raw.get("cluster"), "variantCluster":raw.get("variantCluster"),
               "thermomixVersions":raw.get("thermomixVersions"), "links":{k:display(v) for k,v in links(raw).items()},
               "step_keys":[sorted(s) for group in raw.get("recipeStepGroups",[]) for s in group.get("recipeSteps",[])][:2]}
            cluster = raw.get("variantCluster") or raw.get("cluster")
            if isinstance(cluster, list): cluster = next((x for x in cluster if isinstance(x,dict) and x.get("uid")), None)
            if isinstance(cluster, dict): cluster = cluster.get("uid") or cluster.get("id") or cluster.get("clusterId")
            if isinstance(cluster, str):
                values["clusterId"] = cluster
                for key in ("recipe-variants-v3","recipe-variants-v2","recipe-variants"):
                    if key not in doc: continue
                    try:
                        variant_data = await get(url.join(URL(expand(doc[key],values))), "application/vnd.vorwerk.recipe.embedded.hal+json, application/hal+json, application/json")
                        def safe(v,depth=0):
                            if depth>5:return type(v).__name__
                            if isinstance(v,dict):return {k:safe(x,depth+1) for k,x in v.items() if not re.search(r"token|url|href|author|description|image|asset", k,re.I)}
                            if isinstance(v,list):return [safe(x,depth+1) for x in v[:8]]
                            return v
                        report["variants"][key] = safe(variant_data)
                        # Keep inspecting published versions; do not infer device execution access from metadata.
                    except Exception as exc: report["variants"][key] = error(exc)
        except Exception as exc: report["catalogue"] = error(exc)
    # Read the advertised official-device sync indexes, with the regular account session.
    # No device identifiers, authentication changes or mutations.
    report["sync_indexes"] = {}
    if "tmde2:ownership" in docs:
        url, doc = docs["tmde2:ownership"]
        for key in ("recipe-sync:device-offline-recipes", "recipe-sync:device-account-recipes"):
            if key not in doc: continue
            try:
                entry = url.join(URL(expand(doc[key], values)))
                raw = await get(entry, "application/hal+json, application/json")
                def schema(obj, depth=0):
                    if depth>4:return type(obj).__name__
                    if isinstance(obj,dict):return {k:schema(v,depth+1) for k,v in obj.items() if not re.search(r"token|password|email|secret|signature|key",k,re.I)}
                    if isinstance(obj,list):return [schema(x,depth+1) for x in obj[:1]]
                    return type(obj).__name__
                found=[]
                def scan(obj, depth=0):
                    if depth>12 or len(found)>=5: return
                    if isinstance(obj,dict):
                        if any(v==recipe_id for v in obj.values() if isinstance(v,str)):
                            found.append({k:v for k,v in obj.items() if k in ("id","recipeId","recipe_id","type","version","locale","languageTag","recipeType")})
                        for v in obj.values():scan(v,depth+1)
                    elif isinstance(obj,list):
                        for v in obj:scan(v,depth+1)
                scan(raw)
                report["sync_indexes"][key]={"endpoint":display(str(entry)), "shape":schema(raw), "official_recipe_matches":found,
                    "count":len(raw) if isinstance(raw,(list,dict)) else None,
                    "links":{k:display(v) for k,v in links(raw).items() if not re.search(r"token|auth|sign|key",k,re.I)}}
            except Exception as exc:report["sync_indexes"][key]=error(exc)
    # Follow only explicitly advertised recipe-specific device/execution relations.
    # Do not use the customer endpoint for official IDs or attempt device impersonation.
    for rel,(url,doc) in docs.items():
        if rel == "tmde2:customer-recipes": continue
        for key,href in doc.items():
            if key.startswith("fint:") or not re.search(r"recipe",key,re.I) or not re.search(r"device|execution|guided|prompt|manifest|download|bundle",key,re.I): continue
            if not re.search(r"\{(?:id|recipeId|recipe_id)\}",href): continue
            if re.search(r"report|submit|delete|update|create|edit|token|key|sign",key,re.I):continue
            try:
                entry=url.join(URL(expand(href,values)))
                raw=await get(entry)
                if isinstance(raw,dict):
                    detail=raw.get("PromptDetails") or {}
                    flow=raw.get("PromptFlow") or {}
                    prompt_summary=[]
                    for p in (detail.get("Prompts") or [])[:5]:
                        prompt_summary.append({k:p[k] for k in ("Type","PreparationStepIndex","Annotations","Parameters") if k in p})
                    report["execution_candidates"][key]={"endpoint":display(str(entry)),"keys":sorted(raw),"recipeType":raw.get("RecipeType"),"prompts":prompt_summary,"flowTypes":[p.get("Type") for p in (flow.get("Prompts") or [])[:10]]}
                else: report["execution_candidates"][key]={"response_type":type(raw).__name__}
            except Exception as exc:report["execution_candidates"][key]=error(exc)
    return json.dumps(report,indent=2,ensure_ascii=False)


async def _tm7_public_discovery() -> str:
    """Anonymous HTTPS discovery of hosts observed in the user's own TM7 network capture.
    No credentials, device identity, signed URL guessing, redirects or protected content access.
    """
    import aiohttp
    import ssl
    from urllib.parse import urlsplit
    hosts = {
        "it.tm7.production-eu.cookidoo.vorwerk-digital.com": ["/", "/.well-known/home"],
        "it.tm7.vorwerk-digital.com": ["/", "/.well-known/home"],
        "recipepublic-device.prod.external.eu-tm-prod.vorwerk-digital.com": ["/"],
        "tm6-ra.production-eu.cookidoo.vorwerk-digital.com": ["/.well-known/est/cacerts"],
        "it.tmmobile.vorwerk-digital.com": ["/.well-known/home"],
    }
    out = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6), trust_env=False) as session:
        for host, paths in hosts.items():
            for path in paths:
                key = "https://" + host + path
                try:
                    async with session.get(key, allow_redirects=False, headers={"Accept":"application/hal+json, application/json"}) as response:
                        row = {"status":response.status, "content_type":response.headers.get("Content-Type","")}
                        loc = response.headers.get("Location")
                        if loc:
                            u = urlsplit(loc)
                            row["redirect"] = {"host":u.hostname,"path":u.path[:180]}
                        if response.status == 200 and "json" in row["content_type"]:
                            raw = await response.content.read(262144)
                            try:
                                doc = json.loads(raw)
                                if isinstance(doc,dict):
                                    row["keys"] = sorted(doc)
                                    row["links"] = {k: {"host":urlsplit(v["href"]).hostname, "path":urlsplit(v["href"]).path[:200]} for k,v in (doc.get("_links") or {}).items() if isinstance(v,dict) and isinstance(v.get("href"),str) and not re.search(r"auth|token|key|sign|enroll",k,re.I)}
                            except (ValueError,TypeError):row["json_parseable"] = False
                        out[key] = row
                        # Stop on access denial for a host, not another path.
                        if response.status in (401,403):break
                except Exception as exc:
                    details={"error":type(exc).__name__}
                    cert=getattr(exc,"certificate_error",None)
                    if isinstance(cert,ssl.SSLCertVerificationError):
                        details.update(verify_code=cert.verify_code,verify_message=cert.verify_message)
                    underlying=getattr(exc,"os_error",None)
                    if underlying is not None:
                        details["os_error_type"]=type(underlying).__name__
                        details["errno"]=getattr(underlying,"errno",None)
                        details["reason"]=str(underlying)[:180]
                    out[key]=details
                    break
    # A network-unreachable error can arise from an unavailable IPv6 route.
    # Retry only the public host using normal IPv4 transport and full TLS verification.
    import socket
    public_url = "https://recipepublic-device.prod.external.eu-tm-prod.vorwerk-digital.com/"
    if out.get(public_url,{}).get("errno")==101:
        try:
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(family=socket.AF_INET),
                    timeout=aiohttp.ClientTimeout(total=8),trust_env=False) as session:
                async with session.get(public_url,allow_redirects=False) as response:
                    out["public_cdn_ipv4"]={"status":response.status,"content_type":response.headers.get("Content-Type","")}
        except Exception as exc:
            underlying=getattr(exc,"os_error",None)
            out["public_cdn_ipv4"]={"error":type(exc).__name__,"errno":getattr(underlying,"errno",None),"reason":str(underlying)[:180] if underlying is not None else None}
    # Inspect the explicitly advertised personalized-recipe contract with the normal account session.
    # Return structural metadata only, never raw account or credential data.
    try:
        from cookidoo_api.const import MOBILE_HOME_PATH, HAL_ACCEPT
        from yarl import URL
        api = await _get_service().client()
        base = URL("https://it.tmmobile.vorwerk-digital.com")
        async def doc_get(url):
            if url.scheme != "https" or url.host != base.host or url.user or url.password:
                raise ValueError("unexpected discovery host")
            return await api._request_json("get",url,"recipe schema discovery",headers={"ACCEPT":"application/json, application/hal+json"})
        root = await doc_get(base / MOBILE_HOME_PATH)
        home = await doc_get(base.join(URL(root["_links"]["tmde2:customer-recipes"]["href"])))
        spec = await doc_get(base.join(URL(home["_links"]["specs"]["href"])))
        result={"keys":sorted(spec) if isinstance(spec,dict) else [], "paths":[],"weighing_fields":[]}
        if isinstance(spec,dict):
            result["paths"]=[k for k in (spec.get("paths") or {}) if re.search(r"recipe|ingredient|annotation",k,re.I)][:50]
            found=set()
            def walk(obj,path="",depth=0):
                if depth>20 or len(found)>=120:return
                if isinstance(obj,dict):
                    for k,v in obj.items():
                        if k.lower() not in ("example","examples","default","description","security","securityschemes"):
                            nextpath=path+"/"+str(k)
                            if re.search(r"weigh|scale|annotation|ingredient|quantity|volume|amount|unit",str(k),re.I) and not re.search(r"token|password|secret|auth|credential|key",nextpath,re.I):
                                found.add(nextpath[:250])
                            walk(v,nextpath,depth+1)
                elif isinstance(obj,list):
                    for v in obj[:40]:walk(v,path,depth+1)
            walk(spec)
            result["weighing_fields"]=sorted(found)
        out["created_recipe_specs"]=result
    except Exception as exc:
        out["created_recipe_specs"]={"error":type(exc).__name__,"status":getattr(exc.__cause__,"status",None)}
    return json.dumps(out,ensure_ascii=False,indent=2)


async def _device_payload_diagnostic(recipe_id: str) -> str:
    """GET only an existing private recipe's device representation."""
    from cookidoo_api.const import HAL_ACCEPT
    from yarl import URL
    if not re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", recipe_id):
        raise ToolError("Invalid device diagnostic recipe ID")
    api = await _get_service().client()
    # Endpoint explicitly advertised by the authenticated mobile discovery document.
    url = URL("https://it.tmmobile.vorwerk-digital.com") / "created-recipes" / "it-IT" / "device" / "recipes" / recipe_id
    raw = await api._request_json("get", url, "read-only device recipe representation", headers={"ACCEPT": HAL_ACCEPT})
    if not isinstance(raw, dict):
        raise ToolError("Unexpected device recipe representation")
    details = raw.get("Details") or {}
    result = {k: raw.get(k) for k in ("SchemaVersion", "Id", "Name", "RecipeType", "TMVersions", "Intents", "PromptFlow", "PromptDetails")}
    result["Details"] = {k: details.get(k) for k in ("SchemaVersion", "IngredientGroups", "PreparationGroups", "RecipeInfo")}
    return json.dumps(result, indent=2, ensure_ascii=False)


async def _mobile_weighing_diagnostics() -> str:
    """Discover first-party mobile recipe endpoints using only GET requests."""
    from cookidoo_api.const import MOBILE_HOME_PATH, HAL_ACCEPT, CUSTOM_RECIPES_PATH_ACCEPT
    from yarl import URL
    api = await _get_service().client()
    gateway = URL("https://it.tmmobile.vorwerk-digital.com")
    headers = {"ACCEPT": HAL_ACCEPT}
    def allowed(url):
        return url.scheme == "https" and not url.user and not url.password and (
            url.host == "cookidoo.it" or (url.host or "").endswith(".vorwerk-digital.com")
        )
    def links(doc):
        return {k: v.get("href") if isinstance(v, dict) else v
                for k, v in (doc.get("_links") or {}).items()
                if isinstance(v, str) or isinstance(v, dict) and isinstance(v.get("href"), str)}
    def display(href):
        from urllib.parse import urlsplit
        u = urlsplit(href)
        return (u.netloc + u.path)[:300]
    async def get(url, accept=headers):
        if not allowed(url):
            raise ValueError("Non-first-party diagnostic endpoint")
        return await api._request_json("get", url, "mobile recipe diagnostic", headers=accept)
    summary = {"configured_host": api.api_endpoint.host, "roots": {}, "services": {}, "details": {}}
    visited = set()
    for base in (api.api_endpoint, gateway):
        try:
            doc = await get(base / MOBILE_HOME_PATH)
            root = links(doc)
            summary["roots"][base.host] = {k: display(h) for k,h in root.items()}
        except Exception as exc:
            summary["roots"][base.host] = {"error": type(exc).__name__, "status": getattr(exc.__cause__, "status", None)}
            continue
        for rel, href in root.items():
            if not re.search(r"recipe|search", rel, re.I) or "{" in href or rel in ("self",):
                continue
            url = base.join(URL(href))
            if not allowed(url) or str(url) in visited:
                continue
            visited.add(str(url))
            if len(visited) > 8:
                break
            try:
                sub = links(await get(url))
                summary["services"][rel + "@" + base.host] = {k: display(h) for k,h in sub.items()}
                for key, target in sub.items():
                    if key not in ("recipe:details", "customer-recipes:recipe-details", "customer-recipes:device-recipe-details"):
                        continue
                    custom = key.startswith("customer")
                    rid = _WEIGHING_TEST_ID if custom else "r54733"
                    vals = {"language": "it-IT", "lang": "it-IT", "locale": "it", "id": rid, "recipeId": rid, "recipe_id": rid, "country": "it"}
                    try:
                        path = target.replace("{/lang}", "/{lang}").format(**vals)
                        if "{" in path:
                            continue
                        entry = url.join(URL(path))
                        if not allowed(entry):
                            continue
                        data = await get(entry, {"ACCEPT": HAL_ACCEPT} if key == "customer-recipes:device-recipe-details" else ({"ACCEPT": CUSTOM_RECIPES_PATH_ACCEPT} if custom else {"ACCEPT": "application/vnd.vorwerk.recipe.embedded.hal+json"}))
                        content = data.get("recipeContent", data)
                        sample = content if key == "customer-recipes:device-recipe-details" else {k: content[k] for k in ("recipeMetadata", "ingredients", "instructions", "recipeIngredientGroups", "recipeStepGroups") if k in content}
                        # Return schema/annotation names, not account values or complete recipes.
                        def shape(obj, depth=0):
                            if depth > 7: return type(obj).__name__
                            if isinstance(obj, dict): return {k: shape(v, depth+1) for k,v in obj.items() if not re.search(r"token|password|email|author|href|url",k,re.I)}
                            if isinstance(obj, list): return [shape(v, depth+1) for v in obj[:2]]
                            return type(obj).__name__
                        summary["details"][key + "@" + base.host] = {"endpoint": display(path), "keys": sorted(content), "shape": shape(sample)}
                    except Exception as exc:
                        summary["details"][key + "@" + base.host] = {"error": type(exc).__name__, "status": getattr(exc.__cause__, "status", None)}
            except Exception as exc:
                summary["services"][rel + "@" + base.host] = {"error": type(exc).__name__, "status": getattr(exc.__cause__, "status", None)}
    return json.dumps(summary, ensure_ascii=False, indent=2)


async def _test_annotations_flag(recipe_id: str) -> str:
    """Test one documented metadata field on Prova; never rewrite recipe content."""
    if recipe_id != _WEIGHING_TEST_ID:
        raise ToolError("Experimental metadata update is restricted to Prova.")
    from cookidoo_api.const import CUSTOM_RECIPES_PATH_ACCEPT
    api = await _get_service().client()
    await api._ensure_endpoints()
    url = api.api_endpoint / api._path("customer-recipes:recipe-details").format(
        **api.localization.__dict__, id=recipe_id
    )
    async def read():
        obj = await api._request_json("get", url, "read annotation flag", headers={"ACCEPT": CUSTOM_RECIPES_PATH_ACCEPT})
        content = obj.get("recipeContent", {})
        if content.get("name") != "Prova" or content.get("tools") != ["TM7"]:
            raise ToolError("Test recipe title or device changed; stop.")
        return {"content": {k: content.get(k) for k in ("ingredients", "instructions", "tools", "name", "yield")},
                "root_metadata": obj.get("recipeMetadata"), "content_metadata": content.get("recipeMetadata")}
    before = await read()
    expected = _weighing_test_payload("compare-units")
    expected["instructions"][0]["annotations"][0]["data"]["description"]["annotations"][0]["data"]["unit"] = "g"
    if any(before["content"][k] != expected[k] for k in ("ingredients", "instructions")):
        raise ToolError("Prova changed since the approved experiment; stop.")
    result = {"before": {k: before[k] for k in ("root_metadata", "content_metadata")}}
    try:
        await api._patch_custom_recipe(recipe_id, {"recipeMetadata": {"requiresAnnotationsCheck": True}}, "metadata experiment")
        result["patch_accepted"] = True
    except Exception as exc:
        result["patch_accepted"] = False
        result["error"] = type(exc).__name__
    after = await read()
    result["after"] = {k: after[k] for k in ("root_metadata", "content_metadata")}
    result["content_unchanged"] = before["content"] == after["content"]
    # If the flag isn't observable, do not claim it was retained. Reset the
    # documented default (false) to avoid leaving an unobservable experiment on.
    if result["patch_accepted"] and not any(isinstance(v, dict) and v.get("requiresAnnotationsCheck") is True
                                      for v in result["after"].values()):
        try:
            await api._patch_custom_recipe(recipe_id, {"recipeMetadata": {"requiresAnnotationsCheck": False}}, "reset metadata experiment")
            reset = await read()
            result["reset_accepted"] = True
            result["reset_metadata"] = {k: reset[k] for k in ("root_metadata", "content_metadata")}
            result["content_unchanged"] = result["content_unchanged"] and before["content"] == reset["content"]
        except Exception as exc:
            result["reset_accepted"] = False
            result["reset_error"] = type(exc).__name__
    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp.tool(annotations={**WRITE, "destructiveHint": True, "idempotentHint": False})
async def update_custom_recipe(recipe_id: str, recipe_json: str) -> str:
    """
    Replace the content of an existing custom recipe on Cookidoo.

    Get the current version with get_custom_recipe, edit it, show the result to the
    user and only call this after their explicit approval. Full recipe updates must
    pass guided-step validation and post-save read-back verification. A photo-only
    or device-only change preserves recipe instructions.

    Args:
        recipe_id: The custom recipe ID returned by list_custom_recipes
        recipe_json: The full, validated recipe JSON without image bytes. For photo-only changes,
            use set_custom_recipe_image or JSON containing only cover_image_base64.
            For a model-only change, use JSON containing only device (e.g. "TM7").
    """
    data = _recipe_object(recipe_json)
    if data == {"weighing_experiment": "annotations-flag"}:
        return await _test_annotations_flag(recipe_id)
    if set(data) == {"weighing_experiment"}:
        return await _run_weighing_test(recipe_id, data["weighing_experiment"])
    # Also support a photo-only JSON object for clients caching the old MCP tool schema.
    if set(data) == {"cover_image_base64"}:
        return await _apply_recipe_cover(recipe_id, _cover_bytes(data["cover_image_base64"]))
    if set(data) == {"device"}:
        device = data["device"]
        if not isinstance(device, str) or device.upper() not in ("TM5", "TM6", "TM7"):
            raise ToolError("Invalid device: use TM5, TM6 or TM7.")
        try:
            updated = await _get_service().set_custom_recipe_device(recipe_id, device)
        except Exception as e:
            raise ToolError(f"Device update failed: {e}") from e
        return (f"Device updated for '{updated.name}'.\nRecipe ID: {updated.id}\n"
                f"URL: {updated.url}\nStored devices: {device.upper()}")
    recipe = _parse_recipe_json(recipe_json)
    targets = _guided_targets(recipe)
    try:
        service = _get_service()
        updated = await service.update_custom_recipe(recipe_id, recipe)
    except Exception as e:
        raise ToolError(f"Update failed: {e}") from e
    verification = await _verify_saved_recipe(service, str(updated.id), recipe, targets)
    return f"Recipe '{updated.name}' saved.\nRecipe ID: {updated.id}\nURL: {updated.url}\n{verification}"


async def _apply_recipe_cover(recipe_id: str, cover: bytes) -> str:
    try:
        updated = await _get_service().set_custom_recipe_image(recipe_id, cover)
    except Exception as e:
        raise ToolError(f"Cover update failed: {e}") from e
    return (f"Cover updated for '{updated.name}'.\nRecipe ID: {updated.id}\n"
            f"URL: {updated.url}\nCover: {updated.image}")


@mcp.tool(annotations={**WRITE, "destructiveHint": True})
async def set_custom_recipe_image(recipe_id: str, image_base64: str) -> str:
    """Set only the photo of an existing recipe, preserving all other content.

    Only call after user approval. Use real JPEG/PNG base64 from an original
    generated photo or an authorized user-provided image, at most 10 MB.
    """
    return await _apply_recipe_cover(recipe_id, _cover_bytes(image_base64))


@mcp.prompt
def create_thermomix_recipe(dish: str, language: str = "en") -> str:
    """
    Guided workflow to write a Thermomix recipe for a dish and upload it to Cookidoo.

    Args:
        dish: The dish to create, e.g. "Creamy mushroom and parmesan risotto"
        language: "en" or "fr"
    """
    filename = "prompt_FR.md" if language.lower().startswith("fr") else "prompt.md"
    template = (PROMPTS_DIR / filename).read_text(encoding="utf-8")
    return re.sub(r"\[[^\]]*\]", f'"{dish}"', template, count=1)


if __name__ == "__main__":
    mcp.run()
