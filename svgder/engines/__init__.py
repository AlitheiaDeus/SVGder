"""Vectorization engines."""

from svgder.engines.blobs import vectorize_blobs
from svgder.engines.canny import vectorize_canny
from svgder.engines.floodfill import vectorize_floodfill
from svgder.engines.gremlin import vectorize_gremlin
from svgder.engines.lowpoly import vectorize_lowpoly
from svgder.engines.stringart import vectorize_stringart
from svgder.engines.tesselisk import vectorize_tesselisk
from svgder.engines.unlimited_svg import vectorize_unlimited_svg

__all__ = [
    "vectorize_gremlin",
    "vectorize_canny",
    "vectorize_blobs",
    "vectorize_lowpoly",
    "vectorize_floodfill",
    "vectorize_stringart",
    "vectorize_tesselisk",
    "vectorize_unlimited_svg",
]
