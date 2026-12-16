"""How varied are the recommendations? Asks many different recommendation questions and
counts how often each rum is picked: if a few rums come up for everything, the ranking
favours them too much (popular, well rated, often reviewed) and the answers feel the same.

    python -m rumrag variety                      # the questions below
    python -m rumrag variety --questions FILE     # your own list of plain questions

Only the first step (message -> wishes) calls a model; the search and the ranking run as in
the app, the answer is not written (it costs the most and does not change which rums are
picked). Results go to data/probe/variety-*.md.
"""
import ast
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import config
from . import sommelier as sommelier_module
from .probe import _retry
from .setup import make_llm
from .sommelier import Sommelier

# Different tastes, budgets, uses, origins and occasions: a varied set of real questions
# should get a varied set of rums.
QUESTIONS = [
    "Süß und weich für Einsteiger, um die 30 €",
    "Funky Jamaika-Rum zum Pur-Trinken",
    "Rum für einen Mai Tai, nicht zu teuer",
    "Was passt gut zu Cola?",
    "Ein Rum für Rumkugeln",
    "Etwas Rauchiges wie Islay-Whisky",
    "Geschenk für meinen Vater, er trinkt gern Whisky, bis 80 €",
    "Fruchtiger Rum mit Bananennoten",
    "Ein trockener Rum ohne Zuckerzusatz unter 40 €",
    "Agricole für Ti Punch",
    "Etwas richtig Starkes, Fassstärke",
    "Leichter Rum für den Sommer, für Longdrinks",
    "Rum aus Barbados für Einsteiger",
    "Guter Rum aus Guyana",
    "Rum aus Martinique, gereift",
    "Ein alter, komplexer Rum für einen besonderen Anlass",
    "Rum mit Vanille und Karamell, nicht zu süß",
    "Etwas mit Kaffee- und Schokoladennoten",
    "Rum für einen Daiquiri",
    "Weißer Rum für Cocktails",
    "Rum, der nach Sherryfass schmeckt",
    "Würziger Rum mit Pfeffernoten",
    "Ein Rum für Cognac-Trinker",
    "Was Grasiges, Frisches",
    "Rum mit Noten von tropischen Früchten unter 50 €",
    "Etwas Ungewöhnliches, das nicht jeder kennt",
    "Ein guter Alltagsrum unter 25 €",
    "Rum für eine Feuerzangenbowle",
    "Kräftiger Navy Rum",
    "Rum mit Holz und Leder, eher trocken",
    "Rum aus Panama oder Venezuela, schön rund",
    "Rum aus Australien oder Asien",
    "Rum für jemanden, der Bourbon mag",
    "Etwas Blumiges und Elegantes",
    "Rum mit Kokosnoten",
    "Single Cask, gerne etwas Besonderes, bis 120 €",
    "Rum zum Kochen und Flambieren",
    "Was Mildes für meine Mutter, die sonst Likör trinkt",
    "Rum mit Salz- und Meeresnoten",
    "Ein Rum, den Kenner lieben, Anfänger aber nicht",
]


def _questions(path: str) -> list[str]:
    """A plain list of questions from a file ("QUESTIONS = [...]" or just the list), read as
    a value, never run as code."""
    source = Path(path).read_text()
    questions = ast.literal_eval(source[source.index("["):])
    if not all(isinstance(q, str) for q in questions):
        raise ValueError("expected a list of questions (strings)")
    return questions


def variety(questions_file: str | None = None, understand: str | None = None,
            pause: float = 1.0) -> Path:
    questions = _questions(questions_file) if questions_file else QUESTIONS
    pair = (tuple(understand.split(":", 1)) if understand and ":" in understand
            else config.UNDERSTAND_LLM or (config.LLM_PROVIDER, None))
    llm = make_llm(*pair)
    sommelier = Sommelier()
    picks: dict[int, list[str]] = {}
    current: list[str] = []
    pick = sommelier._pick

    def record(*args, **kwargs):  # the rums the ranking chose for this question
        result = pick(*args, **kwargs)
        current[:] = result[0]
        return result

    sommelier._pick = record
    complete = sommelier_module._complete
    sommelier_module._complete = lambda *args, **kwargs: "-"  # no answer is written
    names: dict[str, tuple[str, float]] = {}
    intents: dict[int, str] = {}
    try:
        for i, question in enumerate(questions, 1):
            if i > 1 and pause:
                time.sleep(pause)
            print(f"[{i}/{len(questions)}] {question}")
            current.clear()
            _, sources = _retry(lambda: sommelier.ask(question, llm=llm, understand_llm=llm))
            intents[i] = sommelier.last_wishes.intent
            picks[i] = list(current)
            for s in sources:
                if s.kind == "rum":
                    names[s.ref] = (s.name, s.price_eur or 0)
    finally:
        sommelier._pick = pick
        sommelier_module._complete = complete

    counts = Counter(ref for refs in picks.values() for ref in refs)
    total = sum(counts.values())
    asked = sum(1 for refs in picks.values() if refs)
    popular = set(sommelier.population.most_rated[:50])
    out = Path("data/probe") / f"variety-{datetime.now():%Y%m%d-%H%M}.md"
    out.parent.mkdir(parents=True, exist_ok=True)

    def label(ref: str) -> str:
        name, price = names.get(ref, (ref, 0))
        return f"{name} [{ref}]" + (f", {price:.2f} €".replace(".", ",") if price else "")

    top10 = sum(n for _, n in counts.most_common(10))
    lines = [
        f"# Abwechslung {datetime.now():%Y-%m-%d %H:%M} (Verstehen: {getattr(llm, 'model', '?')})",
        "",
        f"- {len(questions)} Fragen, davon {asked} mit Empfehlungen",
        f"- {total} empfohlene Rums, davon **{len(counts)} verschiedene** "
        f"({len(counts) / total:.0%} der Nennungen)" if total else "- keine Empfehlungen",
        f"- die 10 häufigsten Rums machen **{top10 / total:.0%}** aller Nennungen aus"
        if total else "",
        f"- {sum(n for ref, n in counts.items() if ref in popular) / total:.0%} der Nennungen "
        f"sind Rums aus den 50 meistbewerteten" if total else "",
        "",
        "## Am häufigsten empfohlen",
        "",
        "| Rum | Fragen | Anteil der Fragen |",
        "|---|---|---|",
        *[f"| {label(ref)} | {n} | {n / asked:.0%} |" for ref, n in counts.most_common(20)
          if n > 1],
        "",
        "## Pro Frage",
        "",
    ]
    for i, question in enumerate(questions, 1):
        refs = picks.get(i, [])
        lines.append(f"**{i}. {question}** ({intents.get(i, '?')})  ")
        lines.append(" · ".join(label(r) + (f" (**{counts[r]}×**)" if counts[r] > 2 else "")
                                for r in refs) or "keine Empfehlung")
        lines.append("")
    out.write_text("\n".join(lines))
    print(f"\n{len(counts)} verschiedene Rums in {total} Empfehlungen; "
          f"Top 10 = {top10 / max(total, 1):.0%}. Details: {out}")
    return out
