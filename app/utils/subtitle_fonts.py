DEFAULT_RENDER_FONT_FAMILY = "DejaVu Sans"

# The bundled fonts' Windows ascent + descent and units per em. ASS sizes
# use the first metric, while CSS sizes use the em.
ASS_FONT_METRICS = {"anton": (3550, 2048), "dejavu sans": (2384, 2048)}

# These families are used by older projects or the browser form, but are not
# installed in the Python worker image. Falling back here keeps the ASS output
# bold and predictable instead of letting libass choose a thin substitute.
UNAVAILABLE_RENDER_FONT_FAMILIES = frozenset(
    {
        "arial",
        "arial black",
        "bebas neue",
        "impact",
        "inter",
        "montserrat",
        "montserrat extrabold",
    }
)


def resolve_render_font_family(font_family: str | None) -> str:
    requested = (font_family or "").strip()
    if not requested or requested.casefold() in UNAVAILABLE_RENDER_FONT_FAMILIES:
        return DEFAULT_RENDER_FONT_FAMILY
    return requested


def resolve_ass_font_size(size: int, family: str) -> int:
    preview_size = max(int(size * 0.72), 17)
    height, units_per_em = ASS_FONT_METRICS.get(family.casefold(), (1, 1))
    return round(preview_size * height / units_per_em)
