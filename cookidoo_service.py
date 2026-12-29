"""
Cookidoo Service

Module to encapsulate all cookidoo-api logic for interacting with the Cookidoo platform.
"""

import asyncio
import os
from dataclasses import dataclass

from aiohttp import ClientSession
from cookidoo_api import (
    Cookidoo,
    CookidooConfig,
    CookidooCreateCustomRecipe,
    CookidooCustomRecipe,
    CookidooSearchResult,
    CookidooShoppingRecipeDetails,
    CookidooUpdateCustomRecipe,
    ThermomixMachineType,
)
from cookidoo_api.const import CUSTOM_RECIPES_PATH_ACCEPT
from cookidoo_api.exceptions import (
    CookidooException,
    CookidooParseException,
    CookidooRequestException,
)
from cookidoo_api.helpers import (
    cookidoo_custom_recipe_from_json,
    cookidoo_search_result_from_json,
    get_localization_options,
)
from dotenv import load_dotenv

from guided import to_instruction
from recipe_images import upload_cover
from schemas import CustomRecipe
from weighing import add_weight_annotations


# Cookidoo's editor now saves one recipe section per PATCH request. Keep
# related fields together (times and image ownership), and save ingredients
# before instructions so ingredient annotations can reference the saved list.
# Compatibility with cookidoo-api 0.19.0; see upstream issue #300.
_PATCH_SECTIONS = (
    ("name",),
    ("tools",),
    ("yield",),
    ("prepTime", "cookTime", "totalTime"),
    ("ingredients",),
    ("instructions",),
    ("hints",),
    ("image", "isImageOwnedByUser"),
    ("workStatus",),
    ("recipeMetadata",),
)


class SectionedCookidoo(Cookidoo):
    """Send Cookidoo custom-recipe changes in independently accepted sections."""

    @staticmethod
    def _http_status(exc: CookidooRequestException) -> int | None:
        status = getattr(exc.__cause__, "status", None)
        return status if isinstance(status, int) else None

    async def _wait_for_new_recipe(self, recipe_id: str) -> CookidooCustomRecipe:
        """Wait briefly for Cookidoo to expose the newly created recipe."""
        delays = (1.5, 2.0, 4.0)
        for index, delay in enumerate(delays):
            await asyncio.sleep(delay)
            try:
                return await self.get_custom_recipe(recipe_id)
            except CookidooRequestException as exc:
                # A freshly created resource can be temporarily unavailable.
                # Never retry authentication/authorization failures or rate limits.
                if self._http_status(exc) not in (400, 404) or index == len(delays) - 1:
                    raise
        raise AssertionError("Unreachable recipe readiness state")

    async def create_custom_recipe(
        self, recipe: CookidooCreateCustomRecipe
    ) -> CookidooCustomRecipe:
        """Create exactly one stub, then safely populate that same recipe ID."""
        self._validate_custom_recipe_image(recipe.image)
        # Build/validate before the POST, just as cookidoo-api 0.19 does.
        payload = self._build_custom_recipe_payload(
            name=recipe.name,
            ingredients=recipe.ingredients,
            steps=recipe.instructions,
            servings=recipe.serving_size,
            active_time=recipe.active_time,
            total_time=recipe.total_time,
            hints=recipe.hints,
            machine_types=recipe.tools or [ThermomixMachineType.TM7],
            unit_text=recipe.unit_text,
            image=recipe.image,
            image_owned_by_user=recipe.image is not None,
            work_status=recipe.work_status,
            requires_annotations_check=recipe.requires_annotations_check,
        )
        self._validate_patch_fields(payload)
        await self._ensure_endpoints()
        url = self.api_endpoint / self._path(
            "customer-recipes:recipe-create"
        ).format(**self._cfg.localization.__dict__)
        try:
            created = self._ensure_mapping(
                await self._request_json(
                    "post", url, "create custom recipe",
                    json={"recipeName": recipe.name},
                    headers={"CONTENT-TYPE": "application/json"},
                ),
                "create custom recipe",
            )
        except CookidooException as exc:
            # A POST with an ambiguous result must not be repeated blindly.
            raise CookidooRequestException(
                "Creation did not return a confirmed recipe ID. "
                "Check the recipe list before attempting to create it again."
            ) from exc
        recipe_id = created.get("recipeId")
        if not isinstance(recipe_id, str) or not recipe_id:
            raise CookidooParseException(
                "No recipe ID returned. Check the recipe list before creating it again."
            )

        try:
            existing = await self._wait_for_new_recipe(recipe_id)
            # The POST already saved the name. A redundant name PATCH is unnecessary.
            if existing.name == recipe.name:
                payload = {key: value for key, value in payload.items() if key != "name"}
            await self._patch_sections(
                recipe_id, payload, "update custom recipe", freshly_created=True
            )
            return await self.get_custom_recipe(recipe_id)
        except CookidooException as exc:
            raise CookidooRequestException(
                f"Recipe ID {recipe_id} was created, but saving or verification failed: "
                f"{exc} Use update_custom_recipe with this ID; do not create another recipe."
            ) from exc

    @staticmethod
    def _validate_patch_fields(payload) -> None:
        known_keys = {key for section in _PATCH_SECTIONS for key in section}
        if unknown_keys := set(payload) - known_keys:
            raise ValueError(f"Unrecognized Cookidoo recipe fields: {sorted(unknown_keys)}")

    async def _patch_custom_recipe(self, recipe_id, payload, operation):
        await self._patch_sections(recipe_id, payload, operation)

    async def _patch_sections(self, recipe_id, payload, operation, *, freshly_created=False):
        self._validate_patch_fields(payload)
        first_section = True
        for keys in _PATCH_SECTIONS:
            section = {key: payload[key] for key in keys if key in payload}
            if not section:
                continue
            if "instructions" in section:
                # Preserve the SDK's outer offsets/settings, enriching only the
                # explicitly linked gram amounts before writing the step section.
                section["instructions"] = add_weight_annotations(section["instructions"])
            try:
                try:
                    await super()._patch_custom_recipe(recipe_id, section, operation)
                except CookidooRequestException as exc:
                    # Only the first write to a newly created recipe can receive
                    # one bounded retry for the observed transient 400/404.
                    if (
                        not freshly_created
                        or not first_section
                        or self._http_status(exc) not in (400, 404)
                    ):
                        raise
                    await asyncio.sleep(2.0)
                    await self.get_custom_recipe(recipe_id)
                    await super()._patch_custom_recipe(recipe_id, section, operation)
            except CookidooRequestException as exc:
                status = self._http_status(exc)
                status_text = f" (HTTP {status})" if status is not None else ""
                fields = ", ".join(section)
                # Do not log request/response bodies or authentication data.
                raise CookidooRequestException(
                    f"{operation.capitalize()} failed in section {fields}{status_text}. "
                    "Earlier sections may have been saved; reload the recipe before retrying."
                ) from exc
            first_section = False


@dataclass(frozen=True)
class CookidooSettings:
    """Settings loaded from the environment / .env file."""

    email: str
    password: str
    country: str = "fr"
    language: str = "fr-FR"
    device: ThermomixMachineType = ThermomixMachineType.TM7


def load_cookidoo_settings() -> CookidooSettings:
    """
    Load Cookidoo settings from the environment (and .env file if present).

    Returns:
        CookidooSettings: Credentials, localization and default device

    Raises:
        ValueError: If credentials are missing or the device is unknown
    """
    load_dotenv()

    email = os.getenv("COOKIDOO_EMAIL")
    password = os.getenv("COOKIDOO_PASSWORD")
    if not email or not password:
        raise ValueError(
            "Missing Cookidoo credentials. Please set COOKIDOO_EMAIL and "
            "COOKIDOO_PASSWORD in your environment or .env file"
        )

    device = os.getenv("COOKIDOO_DEVICE", "TM7").upper()
    try:
        machine = ThermomixMachineType(device)
    except ValueError:
        valid = ", ".join(m.value for m in ThermomixMachineType)
        raise ValueError(f"Unknown COOKIDOO_DEVICE '{device}'. Use one of: {valid}") from None

    return CookidooSettings(
        email=email,
        password=password,
        country=os.getenv("COOKIDOO_COUNTRY", "fr").lower(),
        language=os.getenv("COOKIDOO_LANGUAGE", "fr-FR"),
        device=machine,
    )


class CookidooService:
    """Service class for managing Cookidoo API interactions."""

    def __init__(self, settings: CookidooSettings):
        self.settings = settings
        self._api_client: Cookidoo | None = None
        self._session: ClientSession | None = None
        self._lock = asyncio.Lock()

    async def login(self) -> Cookidoo:
        """
        Authenticate with Cookidoo and return the API client.

        Raises:
            ValueError: If the configured country/language is not supported
            CookidooException: If authentication fails
        """
        async with self._lock:
            await self._close_session()

            localizations = await get_localization_options(
                country=self.settings.country, language=self.settings.language
            )
            if not localizations:
                raise ValueError(
                    f"No Cookidoo site for country '{self.settings.country}' and "
                    f"language '{self.settings.language}'"
                )

            self._session = ClientSession()
            try:
                client = SectionedCookidoo(
                    session=self._session,
                    cfg=CookidooConfig(
                        email=self.settings.email,
                        password=self.settings.password,
                        localization=localizations[0],
                    ),
                )
                await client.login()
            except BaseException:
                await self._close_session()
                raise

            self._api_client = client
            return client

    async def client(self) -> Cookidoo:
        """Return the authenticated client, logging in on first use."""
        if self._api_client is None:
            return await self.login()
        return self._api_client

    async def _close_session(self) -> None:
        self._api_client = None
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def close(self) -> None:
        """Close the aiohttp session."""
        async with self._lock:
            await self._close_session()

    async def search_recipes(
        self,
        query: str | None = None,
        ingredients: list[str] | None = None,
        max_total_time: int | None = None,
        max_results: int = 10,
    ) -> CookidooSearchResult:
        """
        Search the Cookidoo catalogue. `max_total_time` is in minutes.

        Calls the search endpoint directly rather than Cookidoo.search_recipes: the
        API expects one `ingredients` parameter per ingredient (a comma-joined value
        returns nothing), `limit` rather than `pageSize`, and `languages` to keep
        results in the account's language.
        """
        api = await self.client()
        locale = api.localization.language.split("-")[0]
        params: list[tuple[str, str]] = [("languages", locale)]
        if query:
            params.append(("query", query))
        params += [("ingredients", ingredient) for ingredient in ingredients or []]
        if max_total_time:
            params.append(("totalTime", str(max_total_time * 60)))
        params.append(("limit", str(max_results)))

        await api._ensure_endpoints()
        url = api.api_endpoint / api._path("search:home").format(locale=locale)
        result = await api._request_json("get", url, "search recipes", params=params)
        if not result:
            return CookidooSearchResult(recipes=[], total=0)
        return cookidoo_search_result_from_json(result, api.localization)

    async def get_recipe_details(self, recipe_id: str) -> CookidooShoppingRecipeDetails:
        api = await self.client()
        return await api.get_recipe_details(recipe_id)

    async def list_custom_recipes(self) -> list[CookidooCustomRecipe]:
        api = await self.client()
        return await api.list_custom_recipes()

    async def get_custom_recipe(self, recipe_id: str) -> tuple[CookidooCustomRecipe, list]:
        """
        A custom recipe, with its steps as Cookidoo's raw JSON.

        cookidoo-api parses the recipe but drops annotation fields it does not model (turbo
        pulses, sub-second times), so the steps are read from the same response.
        """
        api = await self.client()
        await api._ensure_endpoints()
        url = api.api_endpoint / api._path("customer-recipes:recipe-details").format(
            **api.localization.__dict__, id=recipe_id
        )
        result = await api._request_json(
            "get", url, "loading custom recipe", headers={"ACCEPT": CUSTOM_RECIPES_PATH_ACCEPT}
        )
        recipe = cookidoo_custom_recipe_from_json(result, api.localization)
        steps = result["recipeContent"].get("instructions") or [
            step if isinstance(step, str) else step.text for step in recipe.instructions
        ]
        return recipe, list(steps)

    async def create_custom_recipe(
        self, recipe: CustomRecipe, *, cover: bytes | None = None
    ) -> CookidooCustomRecipe:
        """Create a new recipe, uploading the approved cover before creating the stub."""
        api = await self.client()
        image = await upload_cover(api, cover) if cover is not None else None
        created = await api.create_custom_recipe(
            CookidooCreateCustomRecipe(
                name=recipe.name,
                ingredients=recipe.ingredients,
                instructions=[
                    to_instruction(step, self.settings.language) for step in recipe.steps
                ],
                serving_size=recipe.servings,
                active_time=recipe.prep_time * 60,
                total_time=recipe.total_time * 60,
                tools=[self.settings.device],
                hints=recipe.hints or [],
                image=image,
            )
        )
        if image and api._custom_recipe_image_for_payload(created.image) != image:
            raise CookidooRequestException(
                f"Recipe ID {created.id} created, but cover verification failed. "
                "Do not create a duplicate; attach the cover to that recipe."
            )
        return created

    async def set_custom_recipe_image(
        self, recipe_id: str, cover: bytes
    ) -> CookidooCustomRecipe:
        """Attach only a cover; never reserialize ingredients or instructions."""
        api = await self.client()
        await api.get_custom_recipe(recipe_id)
        image = await upload_cover(api, cover)
        await api._patch_custom_recipe(
            recipe_id, {"image": image, "isImageOwnedByUser": True}, "update recipe cover"
        )
        updated = await api.get_custom_recipe(recipe_id)
        if api._custom_recipe_image_for_payload(updated.image) != image:
            raise CookidooRequestException(
                "Cover was sent, but verification failed; reload the recipe."
            )
        return updated

    async def set_custom_recipe_device(
        self, recipe_id: str, device: str
    ) -> CookidooCustomRecipe:
        """Change only the recipe's compatible model; leave every other section intact."""
        machine = ThermomixMachineType(device.upper())
        api = await self.client()
        await api.get_custom_recipe(recipe_id)
        await api._patch_custom_recipe(
            recipe_id, {"tools": [machine.value]}, "update recipe device"
        )
        updated = await api.get_custom_recipe(recipe_id)
        if [getattr(tool, "value", tool) for tool in updated.tools] != [machine.value]:
            raise CookidooRequestException(
                "Device was sent, but verification failed; reload the recipe."
            )
        return updated

    async def update_custom_recipe(
        self, recipe_id: str, recipe: CustomRecipe
    ) -> CookidooCustomRecipe:
        """Replace the content of an existing custom recipe."""
        api = await self.client()
        return await api.update_custom_recipe(
            recipe_id,
            CookidooUpdateCustomRecipe(
                name=recipe.name,
                ingredients=recipe.ingredients,
                instructions=[
                    to_instruction(step, self.settings.language) for step in recipe.steps
                ],
                serving_size=recipe.servings,
                active_time=recipe.prep_time * 60,
                total_time=recipe.total_time * 60,
                tools=[self.settings.device],
                hints=recipe.hints or [],
            ),
        )

    @property
    def localization_url(self) -> str | None:
        """Base URL of the Cookidoo site, once connected."""
        return self._api_client.localization.url if self._api_client else None
