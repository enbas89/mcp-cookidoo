import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from yarl import URL

import recipe_images
from cookidoo_service import CookidooService, CookidooSettings
from recipe_images import decode_cover, upload_cover

PHOTO = b"\xff\xd8\xfftest\xff\xd9"
REFERENCE = "prod/img/customer-recipe/test.jpg"


def test_decode_cover():
    encoded = base64.b64encode(PHOTO).decode()
    assert decode_cover(encoded) == PHOTO
    assert decode_cover("data:image/jpeg;base64," + encoded) == PHOTO
    for value in ("https://example.com/image.jpg", "dGVzdA==", "", None):
        with pytest.raises(ValueError):
            decode_cover(value)


async def test_signed_upload_uses_fixed_host_and_no_redirects(monkeypatch):
    api = SimpleNamespace(
        api_endpoint=URL("https://cookidoo.example"),
        localization=SimpleNamespace(language="it-IT"),
        _ensure_endpoints=AsyncMock(),
        _request_json=AsyncMock(return_value={"signature": "test-signature"}),
    )
    response = SimpleNamespace(
        status=200, json=AsyncMock(return_value={
            "public_id": "prod/img/customer-recipe/test", "format": "jpg",
        }),
    )
    media_session = MagicMock()
    media_session.post.return_value.__aenter__.return_value = response
    session_factory = MagicMock()
    session_factory.return_value.__aenter__.return_value = media_session
    monkeypatch.setattr(recipe_images, "ClientSession", session_factory)
    assert await upload_cover(api, PHOTO) == REFERENCE
    assert str(api._request_json.await_args.args[1]).endswith(
        "/created-recipes/it-IT/image/signature"
    )
    assert api._request_json.await_args.kwargs["json"]["source"] == "uw"
    assert media_session.post.call_args.args[0] == recipe_images._UPLOAD_URL
    assert media_session.post.call_args.kwargs["allow_redirects"] is False
    assert "headers" not in media_session.post.call_args.kwargs


async def test_attach_changes_only_image_section(monkeypatch):
    import cookidoo_service

    initial = SimpleNamespace(image=None)
    updated = SimpleNamespace(image=REFERENCE, id="01ABC")
    api = SimpleNamespace(
        get_custom_recipe=AsyncMock(side_effect=[initial, updated]),
        _patch_custom_recipe=AsyncMock(),
        _custom_recipe_image_for_payload=lambda image: image,
    )
    svc = CookidooService(CookidooSettings(email="test@example.com", password="test"))
    monkeypatch.setattr(svc, "client", AsyncMock(return_value=api))
    monkeypatch.setattr(cookidoo_service, "upload_cover", AsyncMock(return_value=REFERENCE))
    assert await svc.set_custom_recipe_image("01ABC", PHOTO) is updated
    api._patch_custom_recipe.assert_awaited_once_with(
        "01ABC", {"image": REFERENCE, "isImageOwnedByUser": True}, "update recipe cover"
    )
    assert api.get_custom_recipe.await_count == 2
