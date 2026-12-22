"""Style levels for "der nächste Schritt", after the eight stages Nicolas Kroeger (Wagemut)
describes for drinking rum neat. Levels 1-7 are worked out from the data; level 8 (calm,
harmonious complexity) is where people arrive, not a step up, so no rum is put there.

1 liqueurs, spiced and flavoured      2 sweetened (Zacapa, Diplomático, Plantation XO)
3 less sweet, molasses (Doorly's)     4 new styles: Guyana, agricole, Jamaica, pot still
5 more alcohol, "dirty" (Caroni)      6 high ester (Hampden, Grand Arôme, marks)
7 cask strength and long aged

Rules give the level, the first that applies. The community refines it: where the data does
not say whether a rum is sweetened, a rum that beginners like clearly more than experts is
taken as sweet (level 2). Within a level, how much more experts like a rum than beginners
(expertness) tells how far along it is."""
import re

from sqlalchemy import text

from . import config

# Jamaican distilleries known for high-ester marks, and the marks themselves
ESTER_DISTILLERIES = ("worthy park", "long pond", "clarendon", "monymusk", "new yarmouth")
ESTER_MARKS = ("dok", "c<>h", "<>h", "hlcf", "lrok", "teca", "tecc", "hgml", "mmw", "owh",
               "lrk", "hqk")
# community: reviews needed on each side, and the gap (points of 10) that counts
MIN_REVIEWS, SWEET_GAP = 3, 0.8


def _num(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def level(m: dict, profile: str) -> int:
    """The level of one rum from its metadata and the start of its profile text."""
    name, abv, age = m.get("name", "").lower(), _num(m.get("abv")), _num(m.get("age"))
    first = profile.split("\n", 1)[0].lower()
    style = re.search(r"Style: (.*)", profile)
    occasion = re.search(r"Style & occasion: (.*)", profile)
    distillation = re.search(r"Distillation Method: (.*)", profile)
    country = (m.get("country") or "").lower()
    sweet = m.get("sugar") == "sweetened" or bool(style and "Sweetened" in style.group(1))
    if (str(m.get("spiced")) == "1" or (0 < abv < 37.5)
            or re.search(r"liqueur|likör|spiced|elixir de|cream|flavou?r", name)):
        return 1
    if (str(m.get("spirit_drink")) == "1" or sweet
            or (m.get("sugar") != "unsweetened" and abv <= 43 and occasion
                and "Sweet & dessert" in occasion.group(1))):
        return 2
    words = set(re.findall(r"[a-z<>]+", name))
    if ("hampden" in first + name or re.search(r"grand ar[oô]me|high ester", name)
            or ("jamaica" in country and any(d in first + name for d in ESTER_DISTILLERIES)
                and (words & set(ESTER_MARKS) or abv >= 57))):
        return 6
    if abv >= 55 and age >= 15:
        return 7
    if abv >= 50 or "caroni" in first + name:
        return 5
    if ("guyana" in country or "jamaica" in country or m.get("material") == "cane juice"
            or (distillation and distillation.group(1).startswith("Pot Still"))):
        return 4
    return 3


def expertness(m: dict) -> float:
    """How much more experienced reviewers like the rum than beginners, -1..1 (0 if too few
    reviews on either side)."""
    if min(_num(m.get("experts_n")), _num(m.get("beginners_n"))) < MIN_REVIEWS:
        return 0.0
    return max(-1.0, min(1.0, (_num(m.get("experts")) - _num(m.get("beginners"))) / 2))


def from_rows(rows: list[tuple[str, dict, str]]) -> tuple[dict[str, int], dict[str, float]]:
    """Level and expertness of every rum from shared profile rows (ref, metadata_, text),
    using the longest chunk per rum just like load()."""
    longest: dict[str, tuple[dict, str]] = {}
    for ref, meta, body in rows:
        if not ref or not isinstance(meta, dict):
            continue
        text_ = body or ""
        if ref not in longest or len(text_) > len(longest[ref][1]):
            longest[ref] = (meta, text_)
    levels, expert = {}, {}
    for m, profile in longest.values():
        lvl, e = level(m, profile[:1500]), expertness(m)
        if lvl == 3 and m.get("sugar") != "unsweetened" and e <= -SWEET_GAP / 2:
            lvl = 2  # sugar not stated, but beginners like it clearly more: sweet
        levels[m["ref"]], expert[m["ref"]] = lvl, e
    return levels, expert


def load(engine) -> tuple[dict[str, int], dict[str, float]]:
    """Level and expertness of every rum, from the database (read once at start)."""
    sql = text(f"""
        SELECT DISTINCT ON (metadata_->>'ref') metadata_, substring(text, 1, 1500)
        FROM data_{config.TABLE}
        WHERE metadata_->>'kind' = 'rum' AND metadata_->>'part' = 'profile'
        ORDER BY metadata_->>'ref', length(text) DESC""")
    with engine.connect() as conn:
        rows = conn.execute(sql).all()
    levels, expert = {}, {}
    for m, profile in rows:
        lvl, e = level(m, profile or ""), expertness(m)
        if lvl == 3 and m.get("sugar") != "unsweetened" and e <= -SWEET_GAP / 2:
            lvl = 2  # sugar not stated, but beginners like it clearly more: sweet
        levels[m["ref"]], expert[m["ref"]] = lvl, e
    return levels, expert
