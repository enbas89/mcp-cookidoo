"""Validate covers and upload them via Cookidoo's signed media flow.

Cookidoo API 0.19.0 supports image references but not uploading the bytes.
The signed flow follows upstream cookidoo-api's documented
upload_custom_recipe_image implementation (unreleased at the time of writing).
No network fetches of caller-supplied URLs are allowed.
"""
import base64
import binascii
import re
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, FormData
from cookidoo_api.exceptions import CookidooParseException, CookidooRequestException

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_BASE64_LENGTH = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
_IMAGE_PATH = re.compile(r"(?:prod|nonprod)/img/customer-recipe/[A-Za-z0-9_-]+\.(?:png|jpg|jpeg)")
_UPLOAD_URL = "https://api-eu.cloudinary.com/v1_1/vorwerk-users-gc/image/upload"
_UPLOAD_API_KEY = "993585863591145"  # Public Cloudinary client identifier, not a secret.
_UPLOAD_PRESET = "prod-customer-recipe-signed"


def decode_cover(value: str) -> bytes:
    """Accept JPEG/PNG bytes, optionally in a data URL; reject URLs and oversized input."""
    if not isinstance(value, str) or len(value) > MAX_BASE64_LENGTH + 32:
        raise ValueError("Cover must be JPEG or PNG base64, at most 10 MB.")
    for prefix in ("data:image/jpeg;base64,", "data:image/png;base64,"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    if not value or len(value) > MAX_BASE64_LENGTH:
        raise ValueError("Cover is missing or larger than 10 MB.")
    try:
        data = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("Cover must contain valid JPEG or PNG base64.") from None
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Cover is larger than 10 MB.")
    image_type(data)
    return data


def image_type(data: bytes) -> tuple[str, str]:
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Cover is larger than 10 MB.")
    if data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9"):
        return "cover.jpg", "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n") and data.endswith(b"IEND\xaeB\x60\x82"):
        return "cover.png", "image/png"
    raise ValueError("Cover must be a JPEG or PNG image.")


async def upload_cover(api, data: bytes) -> str:
    """Upload a verified-format image using a fresh signed request."""
    filename, mime = image_type(data)
    await api._ensure_endpoints()
    timestamp = int(time.time())
    # This route is present in upstream's newer endpoint map; 0.19 does not
    # discover it. The known Cookidoo path and the signed fixed media host are
    # used without following redirects or passing authenticated session cookies.
    url = api.api_endpoint / f"created-recipes/{api.localization.language}/image/signature"
    signature = await api._request_json(
        "post", url, "sign custom recipe image upload",
        json={"timestamp": timestamp, "source": "uw"},
        headers={"CONTENT-TYPE": "application/json"},
    )
    if not isinstance(signature, dict) or not isinstance(signature.get("signature"), str):
        raise CookidooParseException("Cookidoo did not return an image upload signature.")
    form = FormData()
    for key, value in {
        "api_key": _UPLOAD_API_KEY,
        "timestamp": str(timestamp),
        "source": "uw",
        "upload_preset": _UPLOAD_PRESET,
        "signature": signature["signature"],
    }.items():
        form.add_field(key, value)
    form.add_field("file", data, filename=filename, content_type=mime)
    try:
        async with ClientSession(timeout=ClientTimeout(total=60)) as media_session:
            async with media_session.post(_UPLOAD_URL, data=form, allow_redirects=False) as res:
                if not 200 <= res.status < 300:
                    raise CookidooRequestException(
                        f"Cover upload rejected (HTTP {res.status})."
                    )
                uploaded = await res.json(content_type=None)
    except (ClientError, TimeoutError, ValueError):
        raise CookidooRequestException("Cover upload failed or returned invalid data.") from None
    if not isinstance(uploaded, dict):
        raise CookidooParseException("Cover upload returned invalid data.")
    path = f"{uploaded.get('public_id', '')}.{uploaded.get('format', '')}"
    if not _IMAGE_PATH.fullmatch(path):
        raise CookidooParseException("Cover upload returned an invalid image reference.")
    return path
