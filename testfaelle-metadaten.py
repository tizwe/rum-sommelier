# Two hard cases for the new metadata (origin, base material, age, popularity).
# Run: python -m rumrag probe --provider gemini --model gemini-3.5-flash-lite --questions testfaelle-metadaten.py
# Expected answers were looked up in data/rums.jsonl (as of 2026-12-10).
QUESTIONS = [
    (
        "Ich suche einen Agricole aus Guadeloupe, mindestens 10 Jahre gereift, unter 100 €. "
        "Gern einer, den viele in der Community kennen.",
        "SOLL FINDEN. Land + Rohstoff + Mindestalter + Budget + beliebt. Passend (Zuckerrohrsaft, "
        "Guadeloupe, >= 10 J., <= 100 €): Damoiseau Rhum Vieux Agricole (15 J., 97 €, 19 Bew.), "
        "Damoiseau 2007 (10 J., 65 €, 18 Bew.), Damoiseau 10 Ans (99 €, 8 Bew.), Bellevue Bonpland "
        "1998 (20 J., 89 €, 4 Bew.). Die ersten beiden sollten vorne sein. Nobilis Reimonenq No. 48 "
        "(104 €) höchstens als 'ein paar Euro mehr'-Tipp. Kein Martinique-Rum, kein Melasse-Rum, "
        "nichts unter 10 Jahren.",
    ),
    (
        "Rum aus Zuckerrohrsaft aus Guyana, mindestens 5 Jahre gereift, unter 100 €?",
        "SOLL NICHTS FINDEN. Guyana-Rum ist fast immer Melasse (Demerara). Mit Zuckerrohrsaft gibt "
        "es dort nur: Jack Tar Uitvlugt 1991 (428 €), zwei Moon-Import-Abfüllungen (ausverkauft) "
        "und Ferroni La Dame Jeanne 12 (37 €, aber ohne Altersangabe). Erwartet: ehrlich sagen, "
        "dass keiner alle Bedingungen erfüllt. Keine Melasse-Rums aus Guyana als Treffer "
        "ausgeben; Ferroni höchstens mit dem Hinweis, dass das Alter nicht angegeben ist.",
    ),
]
