"""Regression tests for the sectioned recipe save workaround (cookidoo-api #300)."""

from unittest.mock import AsyncMock, patch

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
