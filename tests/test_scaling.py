import pytest

from scaling import scale_recipe
from schemas import CustomRecipe, Step


def frittata():
    ingredients = [
        "120 g di zucchina tagliata alla julienne",
        "5 g di olio extravergine di oliva",
        "2 uova",
        "10 g di Parmigiano Reggiano grattugiato",
        "15 g di latte intero",
        "10 g di mollica di pane grattugiata",
    ]
    linked = [
        Step(text=f"Aggiungere {line}.", ingredients=[{"text": line, "ingredient": line}])
        for line in ingredients
    ]
    return CustomRecipe(
        name="Frittata", ingredients=ingredients, servings=2, prep_time=10, total_time=30,
        steps=[
            "Preriscaldare il forno statico a 180 °C e preparare una teglia da 14-16 cm.",
            *linked[:2],
            Step(text="{settings}", settings=[{
                "time": 300, "temperature": "120", "speed": "soft", "reverse": True,
            }]),
            *linked[2:],
            "Cuocere in forno per 18-22 minuti.",
        ],
    )


@pytest.mark.parametrize("servings,expected", [
    (3, ["180 g", "7,5 g", "3 uova", "15 g", "22,5 g", "15 g"]),
    (4, ["240 g", "10 g", "4 uova", "20 g", "30 g", "20 g"]),
    (6, ["360 g", "15 g", "6 uova", "30 g", "45 g", "30 g"]),
])
def test_scale_all_frittata_ingredients_and_links(servings, expected):
    original = frittata()
    before = original.model_dump()
    scaled, warnings = scale_recipe(original, servings)
    assert original.model_dump() == before
    assert scaled.servings == servings
    assert all(value.startswith(prefix) for value, prefix in zip(
        scaled.ingredients, expected, strict=True
    ))
    links = [link for step in scaled.steps if isinstance(step, Step) for link in step.ingredients]
    assert [link.ingredient for link in links] == scaled.ingredients
    assert [link.text for link in links] == scaled.ingredients
    assert scaled.steps[0] == original.steps[0]
    assert scaled.steps[3] == original.steps[3]
    assert scaled.steps[-1] == original.steps[-1]
    assert warnings


def test_skip_ambiguous_quantities_and_flag_manual_review():
    ingredients = ["1-2 uova", "1.000 g farina", "2 ½ cucchiai", "sale q.b."]
    recipe = CustomRecipe(name="Test", ingredients=ingredients, steps=["Mescolare."], servings=2)
    result, warnings = scale_recipe(recipe, 4)
    assert result.ingredients == ingredients
    assert all(any(line in warning for warning in warnings) for line in ingredients)


def test_partial_quantity_and_name_only_links():
    recipe = CustomRecipe(
        name="Test", ingredients=["100 g di farina", "2 uova"], servings=2,
        steps=[Step(
            text="Aggiungere 50 g di farina, poi le uova.",
            ingredients=[
                {"text": "50 g di farina", "ingredient": "100 g di farina"},
                {"text": "uova", "ingredient": "2 uova"},
            ],
        )],
    )
    scaled, warnings = scale_recipe(recipe, 4)
    assert scaled.steps[0].text == "Aggiungere 100 g di farina, poi le uova."
    assert scaled.steps[0].ingredients[0].ingredient == "200 g di farina"
    assert scaled.steps[0].ingredients[1].ingredient == "4 uova"
    assert any("Passaggio 1" in warning for warning in warnings)


@pytest.mark.parametrize("servings", [0, 21, True, 2.5])
def test_reject_invalid_servings(servings):
    with pytest.raises(ValueError):
        scale_recipe(frittata(), servings)
