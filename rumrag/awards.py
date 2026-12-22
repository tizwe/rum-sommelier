"""RumX Community Awards: which rums won what, so a question about awards ("welcher Rum hat
bei den Awards unter 30 € am besten abgeschnitten?") is answered from the award lists
themselves. In the texts the awards are one line of each profile, so a search finds them
only by chance: a member's remark about some medal rather than the actual winners, or a
list without its place 3 because that rum was not among the search hits.

The profile line reads "Awards: RumX Community Award 2026 - For Every Budget: up to €30
(Top 3); RumX Community Award 2026 - Best White Rum (Gold)". Each category has places 1-10,
the first three often as Gold (or Winner), Silver, Bronze.
"""
import re
from dataclasses import dataclass

from sqlalchemy import text

from . import config

AWARD = re.compile(r"RumX Community Award (\d{4}) - (.+?) \((Top \d+|Gold|Winner|Silver|Bronze)\)")
MEDALS = {"Gold": 1, "Winner": 1, "Silver": 2, "Bronze": 3}  # places 1-3 are named so
# words that do not tell the categories apart ("Best Rum from Jamaica" is about "jamaica")
GENERIC = {"rumx", "community", "award", "awards", "the", "a", "of", "rum", "rums", "best",
           "for", "every", "budget", "to", "from", "and", "eur",
           # "Best Spirit Drinks" (2025) was renamed "Best Rum-Based Spirit" (2026)
           "drink", "drinks", "based"}
# The award wish for "which rum won the most" ("abgeräumt"): all lists, counted (see tally)
WINNERS = "winners"
PLACES = 10  # each category lists places 1 to 10


@dataclass(frozen=True)
class Award:
    year: int
    category: str
    place: int
    ref: str


def _words(s: str) -> set[str]:
    """Distinctive words, singular: "Best Classic Rums" and "Best Classics" both -> classic."""
    return {re.sub(r"(?<=[a-z]{3})s$", "", w) for w in re.findall(r"\w+", s.lower())
            if w not in GENERIC}


class Awards:
    def __init__(self, awards: list[Award]) -> None:
        self.awards = awards

    @classmethod
    def from_rows(cls, rows: list[tuple[str, dict, str]]) -> "Awards":
        """Build from shared profile rows (ref, metadata_, text), matching from_db()."""
        seen: set[str] = set()
        found: list[Award] = []
        for ref, _, body in rows:
            if not ref or ref in seen or not body or "Awards: RumX Community Award" not in body:
                continue
            seen.add(ref)
            m = re.search(r"Awards: [^\n]*", body)
            for y, c, p in AWARD.findall(m.group(0) if m else ""):
                found.append(Award(int(y), c.strip(), MEDALS.get(p) or int(p.split()[-1]), ref))
        return cls(found)

    @classmethod
    def from_db(cls) -> "Awards":
        from .setup import engine as make_engine
        engine = make_engine()
        sql = text(f"""
            SELECT DISTINCT ON (metadata_->>'ref') metadata_->>'ref',
                   substring(text from 'Awards: [^\n]*')
            FROM data_{config.TABLE}
            WHERE metadata_->>'kind' = 'rum' AND metadata_->>'part' = 'profile'
              AND text LIKE '%Awards: RumX Community Award%'""")
        with engine.connect() as conn:
            rows = conn.execute(sql).all()
        engine.dispose()
        return cls([Award(int(y), c.strip(), MEDALS.get(p) or int(p.split()[-1]), ref)
                    for ref, line in rows for y, c, p in AWARD.findall(line or "")])

    def find(self, wish: str) -> tuple[dict[str, int], bool]:
        """The rums a wish like "For Every Budget: up to €30" or "any" refers to, with their
        best place (1 = winner), and whether it named a category."""
        awards, named = self._match(wish)
        places: dict[str, int] = {}
        for a in awards:
            places[a.ref] = min(places.get(a.ref, PLACES), a.place)
        return places, named

    def tally(self, wish: str) -> dict[str, float]:
        """For "which rum won the most": every place a rum got on the lists the wish refers
        to, added up (a win counts 1, 10th place 0.1). With the best place alone, a rum with
        one win and three lower places would look like one with four wins."""
        score: dict[str, float] = {}
        for a in self._match(wish)[0]:
            score[a.ref] = score.get(a.ref, 0.0) + (PLACES + 1 - a.place) / PLACES
        return score

    def price_limit(self, wish: str) -> float | None:
        """The price in the name of the category a wish names ("Best Rum up to €50" -> 50),
        if it names one. That price belongs to the category: the winners were judged at the
        prices of the award year, and today the gold winner costs 58 €."""
        awards, named = self._match(wish)
        limits = {float(m) for a in awards for m in re.findall(r"€\s?(\d+)", a.category)}
        return limits.pop() if named and len(limits) == 1 else None

    def names_category(self, wish: str) -> bool:
        """Whether a wish names a category ("Best Rum up to €50"), not just "any" award."""
        return self._match(wish)[1]

    def missing(self, wish: str) -> bool:
        """A category was meant, but there is none by that name (that year): "Rum of the
        Year 2025" (the category started in 2026)."""
        words = _words(re.sub(r"\b20\d\d\b", " ", wish)) - {"any", "winner"}
        return bool(words) and not self._match(wish)[1]

    def category_for(self, price: float) -> str | None:
        """The category for rums up to this price ("Best Rum up to €50" for 50), if exactly
        one is."""
        names = {a.category for a in self.awards
                 if any(float(m) == price for m in re.findall(r"up to €\s?(\d+)", a.category))}
        return names.pop() if len(names) == 1 else None

    def _match(self, wish: str) -> tuple[list[Award], bool]:
        """The award entries a wish refers to, and whether it named a category. A named year
        counts, otherwise each category's latest year. Words decide: "up to €30" fits "For
        Every Budget: up to €30" (up, 30) better than "Best Rum up to €50" (up)."""
        wish = wish.strip()
        if not wish or not self.awards:
            return [], False
        years = {int(y) for y in re.findall(r"\b(20\d\d)\b", wish)}
        awards = [a for a in self.awards if not years or a.year in years] or self.awards
        wanted = _words(re.sub(r"\b20\d\d\b", " ", wish)) - {"any", "winner"}
        if wanted:
            score = {c: len(wanted & _words(c)) / len(wanted) for c in {a.category for a in awards}}
            best = max(score.values())
            if best >= 0.5:  # at least half of its words: a category was named
                awards = [a for a in awards if score[a.category] == best]
            else:
                wanted = set()
        if not years:  # each category's latest year ("Best Classics" of 2026, not 2025)
            # by its words: "Best Blended Rums" (2025) is "Best Blended Rum" (2026), and both
            # winners came up as number one
            latest: dict[frozenset[str], int] = {}
            for a in awards:
                key = frozenset(_words(a.category))
                latest[key] = max(latest.get(key, 0), a.year)
            awards = [a for a in awards if a.year == latest[frozenset(_words(a.category))]]
        return awards, bool(wanted)
