# Cases where the community forum should be the main source, not just an extra.
# Run: python -m rumrag probe --provider gemini --model gemini-3.5-flash-lite --questions forum-fragen.py
# Each one matches a real thread in data/forum.jsonl (as of 2026-12-11); "F..." = its id.
QUESTIONS = [
    (
        "Ich trinke sonst Whisky. Mit welchen Flaschen sollte ich in Rum einsteigen?",
        "FORUM: F16997 'Best starter bottles for a whisky enthusiast' (14 Posts) sollte zitiert "
        "werden und seine Ratschläge weitergeben; Rums daraus nur, wenn sie in den Notizen stehen.",
    ),
    (
        "Wie entwickle ich mich vom Rum-Einsteiger zum Kenner, in welcher Reihenfolge probiere "
        "ich am besten?",
        "FORUM: F36002 'Empfehlung für die Entwicklung vom Einsteiger zum Kenner'. Erwartet: ein "
        "Weg in Stufen, wie ihn die Community vorschlägt, nicht nur drei Flaschen.",
    ),
    (
        "Ich will mit Agricole anfangen. Was rät die Community?",
        "FORUM: F6959 'Agricole rum what to buy' und/oder F35384 'Exploring agricole rums'. "
        "Fragt ausdrücklich nach der Community.",
    ),
    (
        "Was bedeuten die Marks bei Jamaika-Rums wie DOK oder LROK?",
        "FORUM, allgemeine Frage: F495 'Jamaica rum marks' / F14922 'Hampden marks'. Erwartet: "
        "Erklärung mit Ester-Bereichen aus dem Forum, keine Rum-Empfehlungsliste.",
    ),
    (
        "Woher kommt eigentlich der typische Caroni-Geschmack nach Teer und Gummi?",
        "FORUM, allgemeine Frage: F17126 'Where does the Caroni Profile come from'.",
    ),
    (
        "Sind gesüßte Rums ihr Geld wert?",
        "FORUM, Meinungsfrage: F9301 'Preis-Genussverhältnis von (gesüßten) Rums' (24 Posts). "
        "Erwartet: was die Community dazu meint, beide Seiten.",
    ),
    (
        "Hast du einen Geheimtipp für Grand Arôme aus Réunion?",
        "FORUM + Empfehlung: F5081 'Grand Arome from Reunion' (21 Posts), Wort 'Geheimtipp' "
        "setzt das Forum-Feld. Rums aus dem Thread, die in den Notizen stehen, sind ideal.",
    ),
]
