"""How many reviews mention a taste ("nicht holzig", "mit Banane")?

The search shows the LLM the two review chunks that fit the wish best. For "dry rum" those are
the reviews that call a rum dry, even if every second member finds it sweet. So the code
counts over ALL reviews of a candidate, compares with what is usual, and looks up the voices
that contradict the wish.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

HEAD = re.compile(r"^(?:Review by @[^\n]{1,60}? |Anonymous review )\((\d+(?:\.\d+)?)/10[^)\n]*\)"
                  r"(?P<more> \(continued\))?: ", re.M)
# "not sweet", "without any oak", "less sweet than": up to two words in between, same sentence
NEGATED = re.compile(r"\b(?:not|no|non|never|without|less|hardly|barely|lacks?|lacking|little|"
                     r"isn't|doesn't|don't|wasn't|free of|nicht|kein\w*|ohne|kaum|wenig\w*)\s+"
                     r"(?:[\w'-]+\s+){0,2}$", re.I)
NEGATED_AFTER = re.compile(r"^[- ]?(?:free|less)\b", re.I)  # "smoke-free"
SETTLE = 5      # as if every rum had this many usual reviews more: 2 of 2 proves little
FULL = 0.2      # this far above the usual share counts as a full wish; rums whose RumX profile
                # names a note lie 17 to 24 points above the others (sweet, woody, smoky, banana)
FEW = 5         # fewer reviews than this say nothing about how many taste it
PROFILE = (("Taste Profile", 1.0), ("Aroma Profile", 0.5), ("Finish Profile", 0.5))


def reviews_of(text: str) -> list[tuple[str, str, float]]:
    """The single reviews in a stored chunk: (head, text, rating)."""
    heads = list(HEAD.finditer(text))
    ends = [h.start() for h in heads[1:]] + [len(text)]
    return [(h.group(0).replace(" (continued)", ""), text[h.end():end].strip(), float(h.group(1)))
            for h, end in zip(heads, ends)]


def pattern(words: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")(?:s|es)?\b", re.I)


def mentions(text: str, words: re.Pattern) -> tuple[int, int]:
    """How often a review names the taste, and how often it denies it ("not sweet")."""
    yes = no = 0
    for m in words.finditer(text):
        if NEGATED.search(text[max(0, m.start() - 40):m.start()]) \
                or NEGATED_AFTER.match(text[m.end():m.end() + 6]):
            no += 1
        else:
            yes += 1
    return yes, no


@dataclass
class Count:
    """One taste in the reviews of one rum."""
    hits: int = 0     # reviews that name it
    denied: int = 0   # reviews that only deny it
    n: int = 0
    usual: float = 0.0  # share of all reviews that name it
    profile: float = 0.0  # RumX's counted notes name it: 1 on the palate, 0.5 nose or finish
    voices: list = field(default_factory=list, repr=False)  # (head, text, yes, no)

    def level(self) -> float:
        """0..1: how much more than usual the rum tastes of it; 0 = as usual, less or unknown.
        Less than usual earns nothing: only rums with many reviews could prove it, and those
        without any are not to lose for that."""
        share = (self.hits + SETTLE * self.usual) / (self.n + SETTLE)
        return min(1.0, max((share - self.usual) / FULL, self.profile))

    def describe(self, word: str) -> str:
        """The line for the notes. How it compares is said in words: given percentages, the
        model recited them rum by rum, even "0 %" of two reviews."""
        if self.n < FEW:
            return f"Only {self.n} reviews, too few to say how many members taste \"{word}\""
        share = (self.hits + SETTLE * self.usual) / (self.n + SETTLE)
        than = ("clearly more than usual" if share > self.usual + FULL / 2 else
                "clearly less than usual" if share < self.usual / 2 else "about as usual for a rum")
        return (f"{self.hits} of all {self.n} reviews mention \"{word}\""
                + (f" and {self.denied} say it is not" if self.denied else "") + f": {than}")


def count(chunks: list[str], words: re.Pattern, usual: float, profile: str = "") -> Count:
    c, seen = Count(usual=usual), {}
    for head, text, _ in (r for chunk in chunks for r in reviews_of(chunk)):
        seen[head] = (seen[head] + " " + text) if head in seen and "@" in head else text
        if "@" not in head:  # anonymous ones can share a head
            seen[head + str(len(seen))] = seen.pop(head)
    for head, text in seen.items():
        yes, no = mentions(text, words)
        c.n += 1
        c.hits += yes > 0
        c.denied += no > 0 and not yes
        if yes or no:
            c.voices.append((head, text, yes, no))
    for name, weight in PROFILE:
        line = re.search(rf"^{name}: (.*)$", profile, re.M)
        if line and any(words.fullmatch(note.strip()) for note in line.group(1).split(",")):
            c.profile = max(c.profile, weight)
    return c


def counter_voice(c: Count, wish: str) -> tuple[str, str] | None:
    """The review that contradicts the wish most: for "not sweet" the one that calls it sweet
    most often, for "smoky" one that finds no smoke."""
    against = [(yes - no, -len(text), head, text) for head, text, yes, no in c.voices if yes > no] \
        if wish == "avoid" else \
        [(no - yes, -len(text), head, text) for head, text, yes, no in c.voices if no > yes]
    return max(against)[2:] if against else None
