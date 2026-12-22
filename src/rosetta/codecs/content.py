"""Content parts every codec reads and writes the same way."""

from __future__ import annotations

import base64
import binascii
import mimetypes
from collections.abc import Sequence
from typing import assert_never
from urllib.parse import unquote_to_bytes

from rosetta.codecs.target import RenderTarget
from rosetta.ir.request import (
    Base64Source,
    ContentPart,
    DocumentPart,
    FileSource,
    MediaSource,
    OpaquePart,
    TextPart,
    TextSource,
    UrlSource,
)

_PDF = "application/pdf"


def url_source(url: str) -> Base64Source | UrlSource:
    """A media URL; a `data:` URL (RFC 2397) becomes the bytes it holds."""
    if url[:5].lower() != "data:":
        return UrlSource(url=url)
    header, _, data = url[5:].partition(",")
    media_type, *parameters = header.split(";")
    if "base64" not in (p.strip().lower() for p in parameters):
        data = base64.b64encode(unquote_to_bytes(data)).decode()
    return Base64Source(media_type=media_type.strip() or "text/plain", data=data)


def file_source(file_data: str, filename: str | None) -> Base64Source:
    """OpenAI `file_data`: a `data:` URL, or bare base64 typed by the file's name."""
    source = url_source(file_data)
    if isinstance(source, Base64Source):
        return source
    guessed = mimetypes.guess_type(filename)[0] if filename else None
    return Base64Source(media_type=guessed or _PDF, data=file_data)


def data_url(source: Base64Source) -> str:
    return f"data:{source.media_type};base64,{source.data}"


def media_url(source: MediaSource) -> str | None:
    """The URL OpenAI's image fields take, or None when the source has none."""
    match source:
        case Base64Source():
            return data_url(source)
        case UrlSource(url=url):
            return url
        case FileSource() | TextSource():
            return None
        case unreachable:
            assert_never(unreachable)


def document_filename(part: DocumentPart, media_type: str) -> str:
    """A name for APIs that require one; they tell the file type by its extension."""
    if part.filename:
        return part.filename
    extension = mimetypes.guess_extension(media_type) or ""
    return (part.title or "document").removesuffix(extension) + extension


def plain_text(part: DocumentPart) -> str | None:
    """The text of a text document, or None when it is not one."""
    match part.source:
        case TextSource(text=text):
            return text
        case Base64Source(media_type=media_type, data=data) if media_type.startswith("text/"):
            try:
                return base64.b64decode(data).decode()
            except (binascii.Error, UnicodeDecodeError):
                return None
        case _:
            return None


def titled_text(part: DocumentPart) -> str | None:
    """A text document as prose, under its title, for APIs without text documents."""
    text = plain_text(part)
    title = part.title or part.filename
    return f"{title}\n\n{text}" if text is not None and title else text


def omitted(part: ContentPart, target: RenderTarget) -> str:
    """The text that stands in for content `target` cannot receive, so the model knows of the gap."""
    kind = part.block_type if isinstance(part, OpaquePart) else part.type
    return f"[{kind} omitted: not supported by provider '{target.provider_key}']"


def result_text(parts: Sequence[ContentPart], target: RenderTarget) -> str:
    """Tool-result content for APIs that take text only."""
    chunks: list[str] = []
    for part in parts:
        if isinstance(part, TextPart):
            chunks.append(part.text)
        elif isinstance(part, DocumentPart) and (text := titled_text(part)) is not None:
            chunks.append(text)
        else:
            chunks.append(omitted(part, target))
    return "\n\n".join(chunk for chunk in chunks if chunk)
