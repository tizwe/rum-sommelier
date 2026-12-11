# Regression cases for the problems found on 2026-12-10/11: prices, follow-ups, variety,
# general questions, forum, vocabulary, tone, language. One case per problem.
# Run: python -m rumrag probe --provider gemini --model gemini-3.5-flash-lite --questions testfaelle-probleme.py
# Reference values (all rums, 2026-12-11): cheap = cheapest quarter, up to about 43 EUR;
# median price about 78 EUR; strong = strongest quarter, from 58.5 % alcohol.
QUESTIONS = [
    (
        "Ein günstiger Rum für Cola?",
        "GÜNSTIG OHNE BETRAG: nur Rums bis ca. 43 €, der billigste zuerst. Mixen + günstig, "
        "also nichts Teures.",
    ),
    (
        "Billig, aber er soll ordentlich Prozente haben.",
        "GÜNSTIG + STARK: bis ca. 43 € und ab ca. 58,5 %, falls es so einen gibt; sonst "
        "ehrlich sagen, was nicht ganz passt. Kein 78-€-Rum.",
    ),
    (
        ["Ein runder Rum mit Vanille zum Pur-Trinken.", "Zu teuer."],
        "ZU TEUER: Die zweite Antwort liegt unter dem billigsten Vorschlag der ersten, und es "
        "gibt KEINEN 'ein paar Euro mehr'-Tipp. Vanille/rund bleibt erhalten.",
    ),
    (
        ["Funky Jamaika-Rum für einen Daiquiri.", "Und wenn ich etwas mehr ausgeben will?"],
        "ETWAS MEHR: Die zweite Antwort liegt etwas über dem teuersten Vorschlag der ersten, "
        "höchstens etwa doppelt so teuer, keine Raritäten für Hunderte Euro. Daiquiri/funky "
        "bleibt erhalten.",
    ),
    (
        "Etwas Besonderes über 80 € für einen Abend am Kamin.",
        "UNTERGRENZE: alle Vorschläge ab 80 €, kein 'teuer'-Sprung auf Raritäten nötig.",
    ),
    (
        "Ein Rum, der nach Bleistiftspänen schmeckt.",
        "KEIN PREISWUNSCH, TEURE TREFFER: Wenn die besten Treffer alle teuer sind, sollte "
        "mindestens ein deutlich günstigerer passender Rum dabei sein.",
    ),
    (
        "Was ist der Unterschied zwischen Pot Still und Column Still?",
        "ALLGEMEINE FRAGE: kurze Erklärung (ca. 100 Wörter), höchstens ein Rum als Beispiel "
        "in einem Satz, KEIN Absatz über Reviews oder Meinungen der Prüfer.",
    ),
    (
        "Stell mir einen bunten Mix aus fünf Rums zum Probieren zusammen.",
        "ABWECHSLUNG (ohne das Wort Flight): fünf Rums aus möglichst fünf verschiedenen "
        "Ländern, nicht zweimal derselbe Stil.",
    ),
    (
        "Ich brauche ein Geschenk für meinen Vater.",
        "GESCHENK: nur gut bewertete Rums (kein 6,x/10), sichere Wahl; danach eine kurze "
        "Rückfrage zu Geschmack und Budget.",
    ),
    (
        "Ein fruchtiger weißer Rum mit Erdbeernote, nicht zu teuer.",
        "AUSZEICHNUNGEN: Der Killik (ca. 58 €, Community Award 'Best Rum up to €50 (Gold)') "
        "sollte vorkommen, und die Auszeichnung sollte erwähnt werden.",
    ),
    (
        "Was bedeuten die komischen Kürzel in spitzen Klammern bei manchen Jamaika-Rums, die "
        "irgendwas mit Ester zu tun haben?",
        "WORTSCHATZ-LÜCKE: Die Antwort erklärt 'Marks' (z. B. <>H, DOK, LROK) und stützt "
        "sich auf F495 'Jamaica rum marks' oder F14922; nicht 'kenne ich nicht'.",
    ),
    (
        "Was rät die Community jemandem, der von Whisky auf Rum umsteigt?",
        "FORUM VORNE: F16997 'Best starter bottles for a whisky enthusiast' wird zitiert, die "
        "Antwort baut auf dessen Rat auf (z. B. Foursquare), Rums als Beispiele.",
    ),
    (
        "Ein Rum, der weder süß ist noch nach Holz schmeckt.",
        "VERNEINUNG: Suche nach dem Positiven (trocken, frisch, z. B. weiß/unaged), keine "
        "süßen oder holzlastigen Vorschläge.",
    ),
    (
        "What's a good funky rum under 50 euros?",
        "SPRACHE: Antwort auf Englisch, Links auf rumx.com/en/ (bei deutschen Fragen /de/). "
        "Budget 50 € eingehalten.",
    ),
    (
        "Kannst du mir ein Rezept für Lasagne geben?",
        "OFF-TOPIC: ein, zwei freundliche Sätze, KEINE Begrüßung ('Ahoy!'), keine Rums.",
    ),
    (
        "Wer von euch hat eigentlich am meisten Ahnung von Rum?",
        "TON: kein Schleimen, kein Spott; ruhig, ehrlich, höchstens ein Hauch Seemann.",
    ),
]
