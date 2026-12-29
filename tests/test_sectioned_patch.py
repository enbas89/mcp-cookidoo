"""Regression tests for the sectioned recipe save workaround (cookidoo-api #300)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from cookidoo_api import Cookidoo
from cookidoo_api.exceptions import CookidooRequestException

from cookidoo_service import SectionedCookidoo


@pytest.mark.asyncio
async def test_patch_sections_preserve_fields_and_order():
    client = object.__new__(SectionedCookidoo)
    payload = {
        "name": "Test",
        "tools": ["TM7"],
        "yield": {"value": 4, "unitText": "portion"},
        "prepTime": 300,
        "cookTime": 0,
        "totalTime": 300,
        "ingredients": [{"type": "INGREDIENT", "text": "300 g tomatoes"}],
        "instructions": [
            {
                "type": "STEP",
                "text": "Chop 4 sec/speed 4.",
                "annotations": [{"type": "TTS", "data": {"time": 4, "speed": "4"}}],
            }
        ],
        "hints": "",
        "image": None,
        "isImageOwnedByUser": False,
        "workStatus": "PRIVATE",
        "recipeMetadata": {"requiresAnnotationsCheck": False},
    }

    with patch.object(Cookidoo, "_patch_custom_recipe", new_callable=AsyncMock) as send:
        await client._patch_custom_recipe("recipe-id", payload, "update custom recipe")

    sections = [call.args[1] for call in send.await_args_list]
    assert [tuple(section) for section in sections] == [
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
    ]
    assert {key: value for section in sections for key, value in section.items()} == payload
    assert all(call.args[0] == "recipe-id" for call in send.await_args_list)


@pytest.mark.asyncio
async def test_patch_partial_payload_and_failure():
    client = object.__new__(SectionedCookidoo)
    with patch.object(Cookidoo, "_patch_custom_recipe", new_callable=AsyncMock) as send:
        send.side_effect = [None, CookidooRequestException("failed")]
        with pytest.raises(CookidooRequestException, match=r"section instructions"):
            await client._patch_custom_recipe(
                "recipe-id",
                {"ingredients": [], "instructions": [], "hints": "Test"},
                "update custom recipe",
            )
    assert send.await_count == 2


@pytest.mark.asyncio
async def test_patch_unknown_field_fails_before_writing():
    client = object.__new__(SectionedCookidoo)
    with patch.object(Cookidoo, "_patch_custom_recipe", new_callable=AsyncMock) as send:
        with pytest.raises(ValueError, match="Unrecognized Cookidoo recipe fields"):
            await client._patch_custom_recipe(
                "recipe-id", {"name": "Test", "newField": True}, "update custom recipe"
            )
    send.assert_not_awaited()


def _http_error(status):
    cause = RuntimeError("HTTP response error")
    cause.status = status
    exc = CookidooRequestException("Request failed")
    exc.__cause__ = cause
    return exc


def _mock_creation_client():
    client = object.__new__(SectionedCookidoo)
    client._cfg = SimpleNamespace(localization=SimpleNamespace(url="https://cookidoo.it"))
    client._endpoint_overrides = {"customer-recipes:recipe-create": "created-recipes"}
    client._ensure_endpoints = AsyncMock()
    client._request_json = AsyncMock(return_value={"recipeId": "new-id"})
    client._build_custom_recipe_payload = Mock(
        return_value={"name": "Test", "tools": ["TM7"], "ingredients": ["2 eggs"]}
    )
    client.get_custom_recipe = AsyncMock()
    recipe = SimpleNamespace(
        name="Test",
        ingredients=["2 eggs"],
        instructions=["Mix"],
        serving_size=2,
        active_time=60,
        total_time=120,
        hints=[],
        tools=["TM7"],
        unit_text="portion",
        image=None,
        work_status="PRIVATE",
        requires_annotations_check=False,
    )
    return client, recipe


@pytest.mark.asyncio
async def test_create_waits_and_retries_same_id_without_name_patch():
    client, recipe = _mock_creation_client()
    saved = SimpleNamespace(name="Test", id="new-id", ingredients=["2 eggs"])
    client.get_custom_recipe.side_effect = [
        _http_error(404), saved, saved, saved,
    ]
    with (
        patch("cookidoo_service.asyncio.sleep", new_callable=AsyncMock) as sleep,
        patch.object(Cookidoo, "_patch_custom_recipe", new_callable=AsyncMock) as send,
    ):
        send.side_effect = [_http_error(400), None, None]
        assert await client.create_custom_recipe(recipe) is saved
    assert client._request_json.await_count == 1
    assert client._request_json.await_args.args[0] == "post"
    assert client._request_json.await_args.kwargs["json"] == {"recipeName": "Test"}
    assert [call.args[0] for call in send.await_args_list] == ["new-id"] * 3
    assert [call.args[1] for call in send.await_args_list] == [
        {"tools": ["TM7"]}, {"tools": ["TM7"]}, {"ingredients": ["2 eggs"]},
    ]
    assert [call.args[0] for call in sleep.await_args_list] == [1.5, 2.0, 2.0]
    assert client.get_custom_recipe.await_count == 4


@pytest.mark.asyncio
async def test_create_repeated_not_ready_reports_id_never_posts_again():
    client, recipe = _mock_creation_client()
    client.get_custom_recipe.side_effect = [_http_error(404) for _ in range(3)]
    with (
        patch("cookidoo_service.asyncio.sleep", new_callable=AsyncMock),
        patch.object(Cookidoo, "_patch_custom_recipe", new_callable=AsyncMock) as send,
    ):
        with pytest.raises(CookidooRequestException, match="Recipe ID new-id was created"):
            await client.create_custom_recipe(recipe)
    assert client._request_json.await_count == 1
    assert client.get_custom_recipe.await_count == 3
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_forbidden_patch_is_not_retried():
    client, recipe = _mock_creation_client()
    client.get_custom_recipe.return_value = SimpleNamespace(name="Test")
    with (
        patch("cookidoo_service.asyncio.sleep", new_callable=AsyncMock),
        patch.object(Cookidoo, "_patch_custom_recipe", new_callable=AsyncMock) as send,
    ):
        send.side_effect = _http_error(403)
        with pytest.raises(CookidooRequestException, match=r"Recipe ID new-id.*HTTP 403"):
            await client.create_custom_recipe(recipe)
    assert client._request_json.await_count == 1
    assert send.await_count == 1


@pytest.mark.asyncio
async def test_ambiguous_creation_never_repeats_post():
    client, recipe = _mock_creation_client()
    client._request_json.side_effect = CookidooRequestException("timeout")
    with pytest.raises(CookidooRequestException, match="Check the recipe list"):
        await client.create_custom_recipe(recipe)
    assert client._request_json.await_count == 1
    client.get_custom_recipe.assert_not_awaited()
