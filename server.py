"""
Cookidoo MCP Server

Main server file containing MCP tool definitions for interacting with Cookidoo.
"""

import json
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
from weighing import stored_weight_targets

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
        "After saving, read get_custom_recipe and verify the stored weight targets. "
        "When the user requests different portions of an existing recipe, use "
        "scale_custom_recipe for a read-only proportional draft. Review warnings, "
        "machine/oven times and capacity, show the revised recipe and obtain explicit "
        "approval before saving. Keep the original portion count unless asked to overwrite. "
        "For every new recipe, generate a realistic dish-specific original cover with the "
        "available image-generation tool (or use a user-supplied authorized photo). Show the "
        "recipe and cover to the user for approval; then upload both together. Pass the "
        "actual JPEG/PNG base64 bytes in cover_image_base64 inside recipe_json. Never invent "
        "base64 or a photo URL. Only skip the photo when the user explicitly requests it, "
        "using without_image: true. For existing recipes preserve the cover unless the user "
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


@mcp.tool(annotations=READ_ONLY)
async def get_recipe_details(recipe_id: str) -> str:
    """
    Get the full details of a Cookidoo catalogue recipe: ingredients, steps, times.

    Args:
        recipe_id: The Cookidoo recipe ID (e.g. "r59322", "r907015")
    """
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
        recipe_id: The custom recipe ID returned by list_custom_recipes
    """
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
    upload_custom_recipe or update_custom_recipe.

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
            requested quantity in each ingredient's highlighted text. Example, two steps:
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
    return recipe.model_dump_json(indent=2)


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


@mcp.tool(annotations=WRITE)
async def upload_custom_recipe(recipe_json: str) -> str:
    """
    Create a brand new custom recipe on the user's Cookidoo account.

    Only call this after the user explicitly approved the recipe and cover.
    Every new recipe requires an original generated or user-provided photo by default.
    Add cover_image_base64 (actual JPEG/PNG bytes, max 10 MB) to the validated recipe JSON.
    Do not invent image data. If and only if the user requests no cover, add
    without_image: true instead. Do not retry creation if an ID was already returned.

    Args:
        recipe_json: Validated recipe JSON with cover_image_base64 (or explicit without_image).
    """
    data = _recipe_object(recipe_json)
    image = data.pop("cover_image_base64", None)
    opt_out = data.pop("without_image", False)
    if not isinstance(opt_out, bool) or (image is not None and opt_out):
        raise ToolError("Specify a cover or without_image: true, not both.")
    recipe = _parse_recipe_json(json.dumps(data))
    if image is None and not opt_out:
        raise ToolError("Generate a cover and include cover_image_base64 before upload.")
    cover = _cover_bytes(image) if image is not None else None
    try:
        created = await _get_service().create_custom_recipe(recipe, cover=cover)
    except Exception as e:
        raise ToolError(f"Upload failed: {e}") from e
    return (f"Recipe '{created.name}' created.\nRecipe ID: {created.id}\nURL: {created.url}\n"
            f"Cover: {getattr(created, 'image', None) or 'none'}")


@mcp.tool(annotations={**WRITE, "destructiveHint": True, "idempotentHint": False})
async def update_custom_recipe(recipe_id: str, recipe_json: str) -> str:
    """
    Replace the content of an existing custom recipe on Cookidoo.

    Get the current version with get_custom_recipe, edit it, show the result to the
    user and only call this after their explicit approval.

    Args:
        recipe_id: The custom recipe ID returned by list_custom_recipes
        recipe_json: The full, validated recipe JSON without image bytes. For photo-only changes,
            use set_custom_recipe_image or JSON containing only cover_image_base64.
            For a model-only change, use JSON containing only device (e.g. "TM7").
    """
    data = _recipe_object(recipe_json)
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
    try:
        updated = await _get_service().update_custom_recipe(recipe_id, recipe)
    except Exception as e:
        raise ToolError(f"Update failed: {e}") from e
    return f"Recipe '{updated.name}' updated.\nRecipe ID: {updated.id}\nURL: {updated.url}"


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
