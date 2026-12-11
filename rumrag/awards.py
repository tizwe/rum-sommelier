"""RumX Community Awards: which rums won what, so a question about awards ("welcher Rum hat
bei den Awards unter 30 € am besten abgeschnitten?") is answered from the award lists
themselves. In the texts the awards are one line of each profile, and a search found them
only by chance: a member's remark about a packaging medal instead of the actual winners,
and "nothing reliable" about place 3 of a list whose place 3 simply was not among the
search hits.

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
           "for", "every", "budget", "to", "from", "and", "eur"}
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
        best place (1 = winner), and whether it named a category. A named year counts,
        otherwise each category's latest year. Words decide: "up to €30" fits "For Every
        Budget: up to €30" (up, 30) better than "Best Rum up to €50" (up)."""
        wish = wish.strip()
        if not wish or not self.awards:
            return {}, False
        years = {int(y) for y in re.findall(r"\b(20\d\d)\b", wish)}
        awards = [a for a in self.awards if not years or a.year in years] or self.awards
        wanted = _words(re.sub(r"\b20\d\d\b", " ", wish)) - {"any"}
        if wanted:
            score = {c: len(wanted & _words(c)) / len(wanted) for c in {a.category for a in awards}}
            best = max(score.values())
            if best >= 0.5:  # at least half of its words: a category was named
                awards = [a for a in awards if score[a.category] == best]
            else:
                wanted = set()
        if not years:  # each category's latest year ("Best Classics" of 2026, not 2025)
            latest: dict[str, int] = {}
            for a in awards:
                latest[a.category] = max(latest.get(a.category, 0), a.year)
            awards = [a for a in awards if a.year == latest[a.category]]
        places: dict[str, int] = {}
        for a in awards:
            places[a.ref] = min(places.get(a.ref, PLACES), a.place)
        return places, bool(wanted)
