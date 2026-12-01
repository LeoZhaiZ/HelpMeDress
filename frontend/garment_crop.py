"""Show a garment selector and turn its bounds into an upload."""

import base64
import math
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


def open_photo(data: bytes) -> Image.Image:
    """Use the photo's display orientation when selecting a garment."""
    with Image.open(BytesIO(data)) as photo:
        return ImageOps.exif_transpose(photo).convert("RGB")


def crop_photo(photo: Image.Image, bounds: object) -> Image.Image | None:
    """Crop full-resolution pixels using normalized preview coordinates."""
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
        return None
    if not all(type(value) in (int, float) and 0 <= value <= 1 for value in bounds):
        return None

    left, top, right, bottom = bounds
    if left >= right or top >= bottom:
        return None

    return photo.crop((
        math.floor(left * photo.width),
        math.floor(top * photo.height),
        math.ceil(right * photo.width),
        math.ceil(bottom * photo.height),
    ))


def crop_attachment(photo: Image.Image, filename: str) -> tuple[str, bytes, str]:
    """Encode the selected crop for the existing multipart endpoints."""
    stream = BytesIO()
    photo.save(stream, format="PNG")
    return f"{Path(filename).stem}-crop.png", stream.getvalue(), "image/png"


def select_garment(photo: Image.Image, key: str) -> Image.Image | None:
    import streamlit as st

    preview = photo.copy()
    preview.thumbnail((720, 720))
    stream = BytesIO()
    preview.save(stream, format="JPEG", quality=85)

    selector = st.components.v2.component(
        "garment_crop",
        html="""
            <div id="crop-surface" tabindex="0" role="group" aria-label="Garment crop area">
                <img id="crop-photo" alt="Uploaded photo" draggable="false">
                <div id="crop-box" hidden></div>
            </div>
        """,
        css="""
            #crop-surface {
                position: relative;
                display: inline-block;
                max-width: 100%;
                overflow: hidden;
                line-height: 0;
                touch-action: none;
                user-select: none;
                cursor: crosshair;
            }
            #crop-photo {
                display: block;
                width: auto;
                height: auto;
                max-width: 100%;
                max-height: min(60vh, 620px);
                pointer-events: none;
            }
            #crop-box {
                position: absolute;
                box-sizing: border-box;
                border: 2px solid var(--st-primary-color);
                box-shadow: 0 0 0 100vmax rgb(0 0 0 / 45%);
                pointer-events: none;
            }
        """,
        js=Path(__file__).with_name("crop_selector.js").read_text(encoding="utf-8"),
    )
    current = st.session_state.get(key)
    result = selector(
        key=key,
        data={
            "photo": "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii"),
            "width": preview.width,
            "height": preview.height,
            "bounds": current.bounds if current is not None else None,
        },
        default={"bounds": None},
        on_bounds_change=lambda: None,
    )
    return crop_photo(photo, result.bounds)
