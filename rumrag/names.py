"""Finding rums by name: "Smith & Cross", "Hampden 8", "Chairman's Reserve 2009".

The search finds rums by the meaning and the words of their texts, which is what a wish like
"funky rum for a Mai Tai" needs. A name is different: "Smith & Cross or Wray & Nephew?" finds
Jamaican overproofs in general but not necessarily Smith & Cross itself, and a named rum that
is sold out would be filtered away. So rums that the user names are looked up by the words of
their names.

Every word counts by how rare it is among all ~10,000 names (IDF): "Smith" or "Xaymaca" say a
lot, "Rum", "Old" or "12" little. Many bottlings share a name (there are 67 "Don Papa"), and
people usually mean the well-known one, so the number of ratings decides between them.
"""
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import text

from . import config

# the same word in other languages, so that "Hampden 8 Jahre" finds "8 Years Old"
SAME = {"jahre": "years", "jahr": "years", "year": "years", "yo": "years", "ans": "years",
        "anos": "years",
        "planteray": "plantation"}  # renamed in 2024: older bottles carry the old name
MISSING = 0.5  # penalty for a word that was asked for but is not in the name
EXTRA = 0.1    # penalty for a word of the name that was not asked for ("Traditional ...")
MARGIN = 0.6   # rums this close to the best count as equally meant (4 Chairman's from 2009)


def words(name: str) -> list[str]:
    """Lower case, no accents, "&" and possessive "'s" dropped: "Diplomático" = "diplomatico",
    "Doorly's" = "doorly". Dotted abbreviations become one word, as people type them:
    "T.D.L" = "tdl", "O.F.T.D." = "oftd"."""
    name = unicodedata.normalize("NFKD", name.lower().replace("&", " "))
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = re.sub(r"['’`´]s\b", "", name)
    name = re.sub(r"(?<![a-z0-9])(?:[a-z]\.)+[a-z](?![a-z0-9])",
                  lambda m: m.group(0).replace(".", ""), name)
    return [SAME.get(w, w) for w in re.findall(r"[a-z0-9]+", name)]


@dataclass
class _Rum:
    ref: str
    words: set[str]  # all words of the name
    core: set[str]   # without the parts in brackets: "(Rumclub Private Selection)", "<>H"
    ratings: int


class NameIndex:
    def __init__(self, rums: list[tuple[str, str, int]]) -> None:
        """rums: (ref, name, number of ratings)"""
        self.name_of = {ref: name for ref, name, _ in rums}
        self.rums = [_Rum(ref, set(words(name)),
                          set(words(re.sub(r"\([^)]*\)|<[^>]*>", " ", name))), ratings or 0)
                     for ref, name, ratings in rums]
        df = Counter(w for r in self.rums for w in r.words)
        n = max(len(self.rums), 1)
        self.idf = {w: math.log(n / d) for w, d in df.items()}
        self.unknown = math.log(n)  # a word in no name at all ("Glenfiddich") says the most

    @classmethod
    def from_rows(cls, rows: list[tuple[str, dict, str]]) -> "NameIndex":
        """Build from shared profile rows (ref, metadata_, text), matching from_db()."""
        by_rum: dict[tuple[str, str], int | None] = {}
        for ref, meta, body in rows:
            if not ref or not isinstance(meta, dict):
                continue
            key = (ref, meta.get("name"))
            m = re.search(r"from (\d+) ratings", body or "")
            cnt = int(m.group(1)) if m else None
            prev = by_rum.get(key)
            if key not in by_rum or (cnt is not None and (prev is None or cnt > prev)):
                by_rum[key] = cnt
        return cls([(ref, name, cnt) for (ref, name), cnt in by_rum.items()])

    @classmethod
    def from_db(cls) -> "NameIndex":
        """All rum names from the database. The number of ratings is only in the profile text
        ("... from 505 ratings"), so it is read from there."""
        from .setup import engine as make_engine
        engine = make_engine()
        sql = text(f"""
            SELECT metadata_->>'ref', metadata_->>'name',
                   max(substring(text from 'from ([0-9]+) ratings')::int)
            FROM data_{config.TABLE}
            WHERE metadata_->>'kind' = 'rum' AND metadata_->>'part' = 'profile'
            GROUP BY 1, 2""")
        with engine.connect() as conn:
            rows = conn.execute(sql).all()
        engine.dispose()
        return cls([tuple(row) for row in rows])

    def find(self, name: str, k: int = 3) -> list[str]:
        """The rums most likely meant by this name, best first: one, or up to k if several
        fit about equally well. Empty if most of the name matches no rum ("Glenfiddich 18")."""
        asked = set(words(name))
        if not asked:  # "..." or only punctuation: nothing to look for
            return []
        idf = {w: self.idf.get(w, self.unknown) for w in asked}
        total = sum(idf.values())
        scored = []
        for rum in self.rums:
            # A word only in brackets counts half: "Chelo (Ex-Caroni Casks)" is no Caroni.
            hit = sum(idf[w] * (1 if w in rum.core else 0.5) for w in asked & rum.words)
            if hit < 0.5 * total:  # most of the name must be there
                continue
            extra = sum(self.idf.get(w, 0) for w in rum.core - asked)
            score = hit - MISSING * (total - hit) - EXTRA * extra + math.log1p(rum.ratings)
            scored.append((score, rum.ref))
        scored.sort(reverse=True)
        return [ref for score, ref in scored[:k] if score >= scored[0][0] - MARGIN]

    def every(self, name: str) -> set[str]:
        """All rums whose name contains every word of this one: for "Don Papa" all 67
        bottlings, not only the best-known. For "I don't like Don Papa", where find() would
        leave out all but the closest few."""
        asked = set(words(name))
        return {rum.ref for rum in self.rums if asked and asked <= rum.words}

    def find_all(self, names: list[str], n: int) -> list[str]:
        """Rums for several names, at most n. With several names ("A or B?") only the best
        match of each; with one name, also bottlings that fit equally well."""
        if len(names) == 1:
            return self.find(names[0], n)
        found = [refs[0] for refs in (self.find(name, 1) for name in names) if refs]
        return list(dict.fromkeys(found))[:n]
