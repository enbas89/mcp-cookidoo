from copy import deepcopy
from unittest.mock import AsyncMock, patch

import pytest
from cookidoo_api import Cookidoo

from cookidoo_service import SectionedCookidoo
from weighing import add_weight_annotations, stored_weight_targets


def step_for(description, visible=None, prefix="Mettere nel boccale "):
    if visible is None:
        visible = description
    return {
        "type": "STEP",
        "text": prefix + visible + ".",
        "annotations": [{
            "type": "INGREDIENT",
            "data": {"description": description},
            "position": {
                "offset": len(prefix.encode("utf-16-le")) // 2,
                "length": len(visible.encode("utf-16-le")) // 2,
            },
        }],
    }


@pytest.mark.parametrize("text,amount,length", [
    ("124 g di zucchina", 124, 5),
    ("5 g di olio", 5, 3),
    ("10 g di parmigiano", 10, 4),
    ("15 g di latte", 15, 4),
    ("10 g di mollica", 10, 4),
    ("0,5 g di sale", 0.5, 5),
    ("12 grammi di farina", 12, 9),
])
def test_add_numeric_weights(text, amount, length):
    raw = [step_for(text, prefix="🍳 Aggiungere ")]
    original = deepcopy(raw)
    updated = add_weight_annotations(raw)
    assert raw == original
    assert updated[0]["text"] == raw[0]["text"]
    assert updated[0]["annotations"][0]["position"] == raw[0]["annotations"][0]["position"]
    description = updated[0]["annotations"][0]["data"]["description"]
    assert description["text"] == text
    volume = description["annotations"][0]
    assert volume["type"] == "VOLUME"
    assert volume["data"]["amount"] == amount
    assert volume["data"]["unit"] == "gram"
    assert volume["position"] == {"offset": 0, "length": length}
    assert stored_weight_targets(updated) == [(1, amount)]
    assert add_weight_annotations(updated) == updated


@pytest.mark.parametrize("text", [
    "2 uova", "sale q.b.", "15 ml di latte", "1 cucchiaio d'olio",
    "100-150 g di farina", "100 g - 150 g di farina", "100 g o 150 g di farina",
    "1.000 g di farina", "0 g di farina", "100 kg di farina",
])
def test_no_guessed_target(text):
    raw = [step_for(text)]
    assert add_weight_annotations(raw) == raw
    assert stored_weight_targets(raw) == []


def test_partial_quantity_and_name_only_links_are_not_programmed():
    for visible in ("50 g di farina", "farina"):
        raw = [step_for("100 g di farina", visible)]
        assert add_weight_annotations(raw) == raw


def test_existing_structured_description_preserved():
    raw = [step_for("100 g di farina")]
    description = {"text": "100 g di farina", "annotations": [{
        "type": "VOLUME",
        "data": {"amount": 100, "unit": "gram", "unitText": "g"},
        "position": {"offset": 0, "length": 5},
    }]}
    raw[0]["annotations"][0]["data"]["description"] = description
    assert add_weight_annotations(raw) == raw


@pytest.mark.asyncio
async def test_real_sectioned_payload_contains_weighing_targets_only_in_step_section():
    client = object.__new__(SectionedCookidoo)
    cooking = {
        "type": "STEP",
        "text": "Cuocere 5 min/120°C/antiorario/velocità cucchiaio.",
        "annotations": [{"type": "TTS", "data": {
            "time": 300, "temperature": {"value": "120", "unit": "C"},
            "speed": "soft", "direction": "CCW",
        }}],
    }
    ingredients = ["124 g di zucchina", "5 g di olio", "2 uova"]
    payload = {
        "ingredients": [{"type": "INGREDIENT", "text": x} for x in ingredients],
        "instructions": [
            step_for(ingredients[0]), step_for(ingredients[1]), cooking, step_for(ingredients[2]),
        ],
        "image": "prod/img/customer-recipe/example.jpg",
        "isImageOwnedByUser": True,
    }
    before = deepcopy(payload)
    with patch.object(Cookidoo, "_patch_custom_recipe", new_callable=AsyncMock) as send:
        await client._patch_custom_recipe("test-id", payload, "update custom recipe")
    sections = [call.args[1] for call in send.await_args_list]
    assert payload == before
    assert sections[0] == {"ingredients": payload["ingredients"]}
    assert stored_weight_targets(sections[1]["instructions"]) == [(1, 124), (2, 5)]
    assert sections[1]["instructions"][2] == cooking
    assert sections[1]["instructions"][3] == payload["instructions"][3]
    assert sections[2] == {
        "image": payload["image"], "isImageOwnedByUser": True,
    }
