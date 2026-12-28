import re
import struct
import unicodedata
import zlib
from functools import lru_cache
from urllib.parse import urlencode

from .blog_store import get_blog_post
from .classifier_config import CLASSIFIER_CONFIG
from .mapping_store import get_mapping_product

OG_IMAGE_WIDTH = 1200
OG_IMAGE_HEIGHT = 630
OG_IMAGE_PATH = "/og-image.png"
SITE_ORIGIN = "https://classifast.com"

_MAX_TITLE_LENGTH = 140
_MAX_KIND_LENGTH = 48
_WHITESPACE_RE = re.compile(r"\s+")

_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u2192": "->",
        "\u00a0": " ",
    }
)

# Palette indices for 8-bit indexed PNG (color type 3).
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (241, 245, 249),  # 0: slate-100 canvas background (#f1f5f9)
    (255, 255, 255),  # 1: white card surface (#ffffff)
    (203, 213, 225),  # 2: slate-300 card border (#cbd5e1)
    (226, 232, 240),  # 3: slate-200 divider (#e2e8f0)
    (2, 132, 199),  # 4: sky-600 brand accent (#0284c7)
    (3, 105, 161),  # 5: sky-700 badge text (#0369a1)
    (240, 249, 255),  # 6: sky-50 badge fill (#f0f9ff)
    (186, 230, 253),  # 7: sky-200 badge border (#bae6fd)
    (15, 23, 42),  # 8: slate-900 title & brand ink (#0f172a)
    (100, 116, 139),  # 9: slate-500 secondary ink (#64748b)
)

_C_BG = 0
_C_CARD = 1
_C_BORDER = 2
_C_DIVIDER = 3
_C_SKY_600 = 4
_C_SKY_700 = 5
_C_SKY_50 = 6
_C_SKY_200 = 7
_C_SLATE_900 = 8
_C_SLATE_500 = 9

# 5x7 bitmap font (each row is a 5-bit mask, bit 4 is leftmost pixel).
_FONT_5X7: dict[str, tuple[int, int, int, int, int, int, int]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "!": (0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100),
    '"': (0b01010, 0b01010, 0b01010, 0b00000, 0b00000, 0b00000, 0b00000),
    "#": (0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010),
    "$": (0b00100, 0b01111, 0b10100, 0b01110, 0b00101, 0b11110, 0b00100),
    "%": (0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000),
    "&": (0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101),
    "'": (0b00100, 0b00100, 0b00100, 0b00000, 0b00000, 0b00000, 0b00000),
    "(": (0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010),
    ")": (0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000),
    "*": (0b00000, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0b00000),
    "+": (0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000),
    ",": (0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100),
    "/": (0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000),
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    ":": (0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000),
    ";": (0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b01000),
    "<": (0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010),
    "=": (0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000),
    ">": (0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000),
    "?": (0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100),
    "@": (0b01110, 0b10001, 0b10111, 0b10101, 0b10110, 0b10000, 0b01110),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "J": (0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "Q": (0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
    "[": (0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110),
    "\\": (0b10000, 0b01000, 0b01000, 0b00100, 0b00010, 0b00010, 0b00001),
    "]": (0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110),
    "^": (0b00100, 0b01010, 0b10001, 0b00000, 0b00000, 0b00000, 0b00000),
    "_": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111),
    "`": (0b01000, 0b00100, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000),
    "a": (0b00000, 0b00000, 0b01110, 0b00001, 0b01111, 0b10001, 0b01111),
    "b": (0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b11110),
    "c": (0b00000, 0b00000, 0b01110, 0b10001, 0b10000, 0b10001, 0b01110),
    "d": (0b00001, 0b00001, 0b01111, 0b10001, 0b10001, 0b10001, 0b01111),
    "e": (0b00000, 0b00000, 0b01110, 0b10001, 0b11111, 0b10000, 0b01110),
    "f": (0b00110, 0b01001, 0b01000, 0b11100, 0b01000, 0b01000, 0b01000),
    "g": (0b01111, 0b10001, 0b10001, 0b10001, 0b01111, 0b00001, 0b01110),
    "h": (0b10000, 0b10000, 0b10110, 0b11001, 0b10001, 0b10001, 0b10001),
    "i": (0b00100, 0b00000, 0b01100, 0b00100, 0b00100, 0b00100, 0b01110),
    "j": (0b00010, 0b00000, 0b00110, 0b00010, 0b00010, 0b10010, 0b01100),
    "k": (0b10000, 0b10000, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010),
    "l": (0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "m": (0b00000, 0b00000, 0b11010, 0b10101, 0b10101, 0b10101, 0b10101),
    "n": (0b00000, 0b00000, 0b10110, 0b11001, 0b10001, 0b10001, 0b10001),
    "o": (0b00000, 0b00000, 0b01110, 0b10001, 0b10001, 0b10001, 0b01110),
    "p": (0b11110, 0b10001, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000),
    "q": (0b01111, 0b10001, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001),
    "r": (0b00000, 0b00000, 0b10110, 0b11001, 0b10000, 0b10000, 0b10000),
    "s": (0b00000, 0b00000, 0b01111, 0b10000, 0b01110, 0b00001, 0b11110),
    "t": (0b01000, 0b01000, 0b11100, 0b01000, 0b01000, 0b01001, 0b00110),
    "u": (0b00000, 0b00000, 0b10001, 0b10001, 0b10001, 0b10011, 0b01101),
    "v": (0b00000, 0b00000, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "w": (0b00000, 0b00000, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010),
    "x": (0b00000, 0b00000, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001),
    "y": (0b10001, 0b10001, 0b10001, 0b10001, 0b01111, 0b00001, 0b01110),
    "z": (0b00000, 0b00000, 0b11111, 0b00010, 0b00100, 0b01000, 0b11111),
    "{": (0b00010, 0b00100, 0b00100, 0b01000, 0b00100, 0b00100, 0b00010),
    "|": (0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "}": (0b01000, 0b00100, 0b00100, 0b00010, 0b00100, 0b00100, 0b01000),
    "~": (0b00000, 0b00000, 0b01001, 0b10110, 0b00000, 0b00000, 0b00000),
}


_DESCENDER_SHIFT: dict[str, int] = {
    ",": 1,
    ";": 1,
    "g": 2,
    "j": 1,
    "p": 2,
    "q": 2,
    "y": 2,
}


def _compute_glyph_bounds(
    rows: tuple[int, int, int, int, int, int, int],
) -> tuple[int, int]:
    """Return (min_col, width_cols) for proportional spacing of a 5x7 glyph."""
    combined = 0
    for row in rows:
        combined |= row
    if combined == 0:
        return (0, 3)
    min_col = 5
    max_col = -1
    for col in range(5):
        if combined & (1 << (4 - col)):
            if col < min_col:
                min_col = col
            if col > max_col:
                max_col = col
    return (min_col, max_col - min_col + 1)


_GLYPH_BOUNDS: dict[str, tuple[int, int]] = {
    ch: _compute_glyph_bounds(rows) for ch, rows in _FONT_5X7.items()
}


def normalize_og_text(value: object, *, max_length: int) -> str:
    """Collapse whitespace and clamp text for stable, redirect-free OG URLs."""
    text = _WHITESPACE_RE.sub(" ", str(value or "")).strip()
    if len(text) <= max_length:
        return text
    return text[: max_length - 3].rstrip() + "..."


def _to_renderable_ascii(text: str) -> str:
    """Convert Unicode text to printable ASCII supported by the bitmap font."""
    replaced = text.translate(_UNICODE_REPLACEMENTS)
    ascii_text = (
        unicodedata.normalize("NFKD", replaced)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    cleaned = "".join(ch if ch in _FONT_5X7 else " " for ch in ascii_text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def resolve_og_image_spec(page: str) -> tuple[str, str] | None:
    """Resolve an allowlisted page key to its canonical (title, badge) pair."""
    if page == "blog":
        return ("Classifast Blog", "Blog")

    if page.startswith("blog:"):
        slug = page.removeprefix("blog:")
        post = get_blog_post(slug)
        if post is None or post.slug != slug:
            return None
        return (post.h1, "Article")

    if page == "mapping":
        return ("Classification Mapping Files and Crosswalks", "Mappings")

    if page.startswith("mapping:"):
        slug = page.removeprefix("mapping:")
        product = get_mapping_product(slug)
        if product is None:
            return None
        return (product.title, "Mapping CSV")

    if page.startswith("classifier:"):
        classifier_type = page.removeprefix("classifier:")
        config = CLASSIFIER_CONFIG.get(classifier_type)
        if config is None:
            return None
        classifier_label = classifier_type.replace("-", " ")
        return (config["title"], f"{classifier_label} Classifier")

    return None


def build_og_image_path(page: str) -> str:
    """Build the canonical relative path for an allowlisted OG preview image."""
    if resolve_og_image_spec(page) is None:
        raise ValueError(f"Unknown OG image page key: {page!r}")
    return f"{OG_IMAGE_PATH}?{urlencode([('page', page)])}"


def build_og_image_url(page: str) -> str:
    """Build the absolute canonical URL for an allowlisted OG preview image."""
    return f"{SITE_ORIGIN}{build_og_image_path(page)}"


def _measure_text(text: str, scale: int, letter_gap: int) -> int:
    if not text:
        return 0
    total = 0
    for index, ch in enumerate(text):
        _, cols = _GLYPH_BOUNDS.get(ch, (0, 3))
        total += cols * scale
        if index + 1 < len(text):
            total += letter_gap
    return total


def _wrap_text(
    text: str,
    max_width: int,
    scale: int,
    letter_gap: int,
    max_lines: int,
) -> tuple[list[str], bool]:
    """Word-wrap text into up to max_lines, returning (lines, truncated)."""
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    truncated = False

    def fit_token(token: str) -> str:
        if _measure_text(token, scale, letter_gap) <= max_width:
            return token
        fitted = ""
        for ch in token:
            candidate = fitted + ch
            if _measure_text(candidate + "...", scale, letter_gap) > max_width:
                break
            fitted = candidate
        return (fitted or token[:1]) + "..."

    for word in words:
        if not word:
            continue
        candidate = f"{current} {word}" if current else word
        if _measure_text(candidate, scale, letter_gap) <= max_width:
            current = candidate
            continue

        if current:
            lines.append(current)
            if len(lines) >= max_lines:
                truncated = True
                current = ""
                break
            current = fit_token(word)
            if current.endswith("...") and current != word:
                truncated = True
        else:
            current = fit_token(word)
            if current.endswith("...") and current != word:
                truncated = True

    if current and len(lines) < max_lines:
        lines.append(current)
    elif current:
        truncated = True

    if truncated and lines:
        last = lines[-1]
        if not last.endswith("..."):
            while last and _measure_text(last + "...", scale, letter_gap) > max_width:
                last = last[:-1].rstrip()
            lines[-1] = f"{last}..." if last else "..."

    return lines, truncated


def _fill_rect(
    buf: bytearray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: int,
) -> None:
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(OG_IMAGE_WIDTH, x + w)
    y1 = min(OG_IMAGE_HEIGHT, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    span = bytes([color]) * (x1 - x0)
    for row in range(y0, y1):
        start = row * OG_IMAGE_WIDTH + x0
        buf[start : start + (x1 - x0)] = span


def _fill_rounded_rect(
    buf: bytearray,
    x: int,
    y: int,
    w: int,
    h: int,
    radius: int,
    color: int,
) -> None:
    r = max(0, min(radius, w // 2, h // 2))
    if r == 0:
        _fill_rect(buf, x, y, w, h, color)
        return

    # Center vertical band
    _fill_rect(buf, x, y + r, w, h - 2 * r, color)
    r_sq = r * r
    for dy in range(r):
        # Distance from corner circle center to current row center
        dist_y = r - dy - 0.5
        dx = 0
        while dx < r:
            dist_x = r - dx - 0.5
            if dist_x * dist_x + dist_y * dist_y <= r_sq:
                break
            dx += 1
        row_x = x + dx
        row_w = w - 2 * dx
        _fill_rect(buf, row_x, y + dy, row_w, 1, color)
        _fill_rect(buf, row_x, y + h - 1 - dy, row_w, 1, color)


def _draw_text(
    buf: bytearray,
    x: int,
    y: int,
    text: str,
    scale: int,
    letter_gap: int,
    color: int,
) -> int:
    cursor_x = x
    for ch in text:
        rows = _FONT_5X7.get(ch, _FONT_5X7[" "])
        min_col, cols = _GLYPH_BOUNDS.get(ch, (0, 3))
        if ch != " ":
            y_shift = _DESCENDER_SHIFT.get(ch, 0) * scale
            for row_idx, mask in enumerate(rows):
                if not mask:
                    continue
                py = y + y_shift + row_idx * scale
                for col in range(min_col, min_col + cols):
                    if mask & (1 << (4 - col)):
                        px = cursor_x + (col - min_col) * scale
                        _fill_rect(buf, px, py, scale, scale, color)
        cursor_x += cols * scale + letter_gap
    return cursor_x


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_indexed_png(buf: bytearray) -> bytes:
    ihdr = struct.pack(
        ">IIBBBBB",
        OG_IMAGE_WIDTH,
        OG_IMAGE_HEIGHT,
        8,  # bit depth
        3,  # indexed-color (PLTE)
        0,  # deflate compression
        0,  # adaptive filtering
        0,  # no interlace
    )
    plte = b"".join(bytes(rgb) for rgb in _PALETTE)

    stride = OG_IMAGE_WIDTH
    raw = bytearray((stride + 1) * OG_IMAGE_HEIGHT)
    dst = 0
    for row in range(OG_IMAGE_HEIGHT):
        raw[dst] = 0  # Filter type 0 (None)
        src = row * stride
        raw[dst + 1 : dst + 1 + stride] = buf[src : src + stride]
        dst += stride + 1

    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"PLTE", plte)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


@lru_cache(maxsize=256)
def _render_og_image_cached(clean_title: str, clean_kind: str) -> bytes:
    buf = bytearray(OG_IMAGE_WIDTH * OG_IMAGE_HEIGHT)
    # _C_BG is 0, so the canvas is already filled with slate-100.

    # Outer card border & white card surface
    card_x, card_y = 48, 48
    card_w, card_h = OG_IMAGE_WIDTH - 96, OG_IMAGE_HEIGHT - 96
    _fill_rounded_rect(buf, card_x, card_y, card_w, card_h, 24, _C_BORDER)
    _fill_rounded_rect(
        buf, card_x + 2, card_y + 2, card_w - 4, card_h - 4, 22, _C_CARD
    )

    # Top sky-600 accent strip clipped to the card's 22px rounded top corners
    accent_h = 10
    inner_r = 22
    inner_r_sq = inner_r * inner_r
    for dy in range(accent_h):
        dist_y = inner_r - dy - 0.5
        dx = 0
        while dx < inner_r:
            dist_x = inner_r - dx - 0.5
            if dist_x * dist_x + dist_y * dist_y <= inner_r_sq:
                break
            dx += 1
        _fill_rect(
            buf,
            card_x + 2 + dx,
            card_y + 2 + dy,
            card_w - 4 - 2 * dx,
            1,
            _C_SKY_600,
        )

    content_x = 108
    content_w = OG_IMAGE_WIDTH - 216

    # Page-kind pill badge
    badge_text = _to_renderable_ascii(clean_kind).upper() or "CLASSIFAST"
    badge_scale = 3
    badge_gap = 4
    badge_text_w = _measure_text(badge_text, badge_scale, badge_gap)
    badge_pad_x = 24
    badge_pad_y = 13
    badge_w = min(content_w, badge_text_w + badge_pad_x * 2)
    badge_h = 7 * badge_scale + badge_pad_y * 2
    badge_y = 104

    _fill_rounded_rect(
        buf, content_x, badge_y, badge_w, badge_h, badge_h // 2, _C_SKY_200
    )
    _fill_rounded_rect(
        buf,
        content_x + 2,
        badge_y + 2,
        badge_w - 4,
        badge_h - 4,
        (badge_h - 4) // 2,
        _C_SKY_50,
    )
    _draw_text(
        buf,
        content_x + badge_pad_x,
        badge_y + badge_pad_y,
        badge_text,
        badge_scale,
        badge_gap,
        _C_SKY_700,
    )

    # Main title with adaptive sizing
    render_title = _to_renderable_ascii(clean_title) or "Classifast"
    chosen_scale = 6
    chosen_gap = 6
    chosen_lines: list[str] = [render_title]
    for scale, gap, max_lines in ((8, 8, 2), (7, 7, 3), (6, 6, 3)):
        lines, truncated = _wrap_text(
            render_title, content_w, scale, gap, max_lines=max_lines
        )
        chosen_scale = scale
        chosen_gap = gap
        chosen_lines = lines
        if not truncated:
            break

    line_height = 7 * chosen_scale + chosen_scale * 3
    block_height = len(chosen_lines) * line_height - chosen_scale * 3
    title_band_top = 186
    title_band_bottom = 456
    title_offset = max(0, (title_band_bottom - title_band_top - block_height) // 2)
    title_y = title_band_top + title_offset

    for idx, line in enumerate(chosen_lines):
        _draw_text(
            buf,
            content_x,
            title_y + idx * line_height,
            line,
            chosen_scale,
            chosen_gap,
            _C_SLATE_900,
        )

    # Footer divider
    divider_y = 478
    _fill_rect(buf, content_x, divider_y, content_w, 2, _C_DIVIDER)

    # Brand lockup ("Classifast") on left, domain ("classifast.com") on right
    brand_scale = 4
    brand_gap = 4
    brand_y = 510
    next_x = _draw_text(
        buf, content_x, brand_y, "Classi", brand_scale, brand_gap, _C_SLATE_900
    )
    _draw_text(buf, next_x, brand_y, "fast", brand_scale, brand_gap, _C_SKY_600)

    domain_text = "classifast.com"
    domain_scale = 3
    domain_gap = 3
    domain_w = _measure_text(domain_text, domain_scale, domain_gap)
    domain_y = brand_y + (7 * brand_scale - 7 * domain_scale) // 2
    _draw_text(
        buf,
        content_x + content_w - domain_w,
        domain_y,
        domain_text,
        domain_scale,
        domain_gap,
        _C_SLATE_500,
    )

    return _encode_indexed_png(buf)


def render_og_image_png(title: object, kind: object = "") -> bytes:
    """Render a 1200x630 Classifast-branded PNG link preview for a page."""
    clean_title = normalize_og_text(title, max_length=_MAX_TITLE_LENGTH) or "Classifast"
    clean_kind = normalize_og_text(kind, max_length=_MAX_KIND_LENGTH)
    return _render_og_image_cached(clean_title, clean_kind)
