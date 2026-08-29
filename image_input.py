"""Decode the image payload shapes the endpoint accepts."""

from __future__ import annotations

import base64
import binascii
import urllib.request

PDF_MAGIC = b"%PDF-"


def decode_base64(value: str) -> bytes:
    """Accept both a bare base64 string and a full data: URL."""
    payload = value.split(",", 1)[-1] if value.startswith("data:") else value
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 payload: {exc}") from exc


def fetch_url(url: str, max_bytes: int) -> bytes:
    if not url.startswith(("http://", "https://")):
        raise ValueError("Only http(s) URLs are supported")
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Input exceeds {max_bytes} bytes")
    return data


def is_pdf(data: bytes) -> bool:
    return data[:5] == PDF_MAGIC


def resolve_payload(job_input: dict, max_bytes: int) -> bytes:
    """Pull the document bytes out of a job input.

    Accepts image_url / image_base64 / file_url / file_base64 / a bare `image`
    that is either a URL or base64, plus the OpenAI-style `messages` shape the
    previous Flash handler took, so existing callers keep working.
    """
    url = job_input.get("image_url") or job_input.get("file_url") or job_input.get("url")
    b64 = job_input.get("image_base64") or job_input.get("file_base64") or job_input.get("base64")

    image = job_input.get("image") or job_input.get("file")
    if image:
        if image.startswith(("http://", "https://")):
            url = image
        else:
            b64 = image

    for message in job_input.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image_url":
                continue
            value = item.get("image_url")
            value = value.get("url") if isinstance(value, dict) else value
            if not isinstance(value, str):
                continue
            if value.startswith("data:"):
                b64 = value
            else:
                url = value

    if b64:
        data = decode_base64(b64)
        if len(data) > max_bytes:
            raise ValueError(f"Input exceeds {max_bytes} bytes")
        return data
    if url:
        return fetch_url(url, max_bytes)
    raise ValueError(
        "Provide one of: image_url, image_base64, file_url, file_base64, image, messages"
    )
