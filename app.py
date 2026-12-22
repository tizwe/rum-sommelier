"""Rum-Sommelier: a small web app on top of the RAG pipeline.  Run: streamlit run app.py"""
import base64
import html
import logging
import os
import random
import re
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import streamlit as st

# Hides Streamlit's own running icons (top right) and the Streamlit Cloud toolbar. Sent before
# the slower imports below: after a cold start those take long enough for the icons to show.
# st.html with nothing but a style takes up no space on the page.
st.html("""<style>
[data-testid="stStatusWidget"],
[data-testid="stToolbarActions"] { display: none !important; }
</style>""")

import httpx  # noqa: E402

# Hosted on Streamlit Community Cloud there is no .env: keys and the database address come
# from the app's secrets. Copy them into the environment before rumrag reads its config.
try:
    for name, value in st.secrets.items():
        if isinstance(value, (str, int, float)):
            os.environ.setdefault(name, str(value))
except Exception:  # run locally without .streamlit/secrets.toml: .env is used instead
    pass

from rumrag import config  # noqa: E402 (needs the environment set above)
from rumrag.models import model_choices  # noqa: E402
# rumrag.setup / rumrag.sommelier import torch & llama_index (~4 s cold start);
# loaded below after the splash screen is already visible.

KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GOOGLE_API_KEY"}
# Guards for the hosted demo, where questions run on the app owner's keys:
MAX_QUESTION = 500  # characters per question; a pasted essay would cost as much as 20 questions
FEEDBACK_MAX = 2000  # characters per feedback
FEEDBACK_PER_SESSION = 5  # enough for real feedback, not for flooding the table
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "150"))  # questions per day on those keys, all visitors
# Error details (SQL, stack traces) are for whoever runs the app: they always go to the log
# (terminal, or "Manage app" on Streamlit Cloud), into the chat only with SHOW_ERRORS=1.
SHOW_ERRORS = os.getenv("SHOW_ERRORS") == "1"
log = logging.getLogger("rum-sommelier")
# A paid model that answers when the free one is overloaded or its free quota is used up, e.g.
# "anthropic:claude-haiku-5-5". It is also the only model of that provider on offer, so nobody
# picks an expensive one on the owner's key.
FALLBACK = tuple(os.getenv("FALLBACK_LLM", "").split(":", 1)) if ":" in os.getenv(
    "FALLBACK_LLM", "") else None
ASSETS_DIR = Path(__file__).parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
SIDEBAR_SCENE_PATH = ASSETS_DIR / "sidebar_scene.webp"
BORDER_CANE_PATH = ASSETS_DIR / "border_cane_left.webp"
BORDER_STILL_PATH = ASSETS_DIR / "border_still_right.webp"

# Budget and wishes go into the message itself; the sommelier reads them from there.
I18N: dict[str, dict] = {
    "de": {
        "labels": {"ollama": "Lokal (Ollama)", "anthropic": "Claude",
                   "openai": "ChatGPT", "gemini": "Gemini"},
        "subtitle": "Empfehlungen aus Community-Tasting-Notes von RumX.",
        "examples_label": "Wonach steht dir der Sinn?",
        "examples": [
            "Süß und weich für Einsteiger, um die 30\u00a0€",
            "Was sagt die Community zum Don\u00a0Papa?",
            "Welcher Rum eignet sich zum Backen?",
            "Preis-Leistung: Welche Rums sind ihr Geld wert, welche nicht?",
        ],
        "chat_placeholder": "Was magst du? Aromen, Anlass, Budget ...",
        "new_chat": "Neuer Chat",
        "sliders_note": "Bald verfügbar",
        "sliders": [
            ("Bekanntheit", "Klassiker", "Geheimtipp", 62),
            ("Preis-Fokus", "Egal", "Preis-Leistung", 44),
            ("Erfahrung", "Einsteiger", "Profi", 72),
        ],
        "github": "GitHub",
        "splash_text": "Das Glas wird schon mal geschwenkt ...",
        "splash_update": "Frisch verbessert: Ein Update wird gerade eingespielt, gleich geht's weiter ...",
        "tech_details": "Technische Details",
        "feedback": "Feedback geben",
        "feedback_title": "Dein Feedback",
        "feedback_intro": "Was war gut, was falsch, was fehlt dir? Wird anonym gespeichert, "
                          "schreib bitte nichts Persönliches hinein.",
        "feedback_placeholder": "Dein Feedback ...",
        "feedback_attach": "Chatverlauf mitschicken (hilft, Fehler nachzuvollziehen)",
        "feedback_send": "Senden",
        "feedback_empty": "Schreib bitte erst ein paar Worte.",
        "feedback_limit": "Danke, das reicht für diese Sitzung.",
        "feedback_failed": "Das hat leider nicht geklappt. Versuch es bitte später noch einmal.",
        "feedback_thanks": "Danke für dein Feedback!",
        "sources": "Quellen",
        "col_rating": "Wertung",
        "col_price": "Preis",
        "col_age": "Alter",
        "col_abv": "Alk.",
        "ratings_tip": "{n} Bewertungen",
        "more_matches": "Weitere Treffer der Suche",
        "more_matches_caption": "Gefunden, aber in der Antwort nicht verwendet.",
        "busy_retry": "Ein Modell ist überlastet, frage {model} ...",
        "fallback_note": "{model} war überlastet, geantwortet hat {provider} ({current}).",
        "err_limit": "Für heute sind die {limit} Fragen der Demo aufgebraucht. Morgen geht's weiter.",
        "err_db": ("Bei der Suche in den Rums ist etwas schiefgegangen. Versuch es "
                   "nochmal oder frag etwas anders."),
        "err_max_tokens": ("Mitten im Logbuch-Eintrag ist mir die Tinte ausgegangen, die Antwort "
                           "wurde zu lang. Frag gern nochmal, vielleicht etwas enger gefasst."),
        "err_no_reply": "{provider} hat nicht geantwortet. {hint}",
        "hint_rate": "Anfragelimit erreicht. Versuch es später nochmal.",
        "hint_busy": "Das Modell ist gerade überlastet. Versuch es später nochmal.",
        "hint_404": "Dieses Modell gibt es nicht (mehr). Versuch es später nochmal.",
        "hint_auth": "Der API-Key fehlt oder ist ungültig.",
        "hint_ollama": "Läuft die Ollama-App, und ist das Modell installiert (ollama list)?",
        "switch_label": "**DE** · EN",
        "switch_help": "Switch to English",
        "thinking": [
            "Zuckerrohr ernten ...",
            "Melasse anrühren ...",
            "Zuckerrohrsaft pressen ...",
            "Hefe wecken ...",
            "Dunder-Pit anwerfen ...",
            "Kupferbrennblase anheizen ...",
            "Vorlauf abtrennen ...",
            "Eichenfässer ausbrennen ...",
            "Tropische Reifung abwarten ...",
            "Angel's Share berechnen ...",
            "Solera-Pyramide durchleuchten ...",
            "Im Fasskeller stöbern ...",
            "Fassprobe ziehen ...",
            "Fassstärke nachmessen ...",
            "Korken ziehen ...",
            "Ins Nosing-Glas einschenken ...",
            "Glas schwenken ...",
            "Dem Rum Zeit zum Atmen geben ...",
            "Ester schnüffeln ...",
            "Nach Funk suchen ...",
            "High-Ester-Alarm prüfen ...",
            "Ein paar Tropfen Wasser zugeben ...",
            "Abgang messen ...",
            "Tasting-Notes wälzen ...",
            "RumX-Regale durchkämmen ...",
            "Schatzkarte entfalten ...",
            "Shaker polieren ...",
            "Limetten auspressen ...",
            "Eiswürfel crashen ...",
            "Orgeat abschmecken ...",
            "Sherry im Fass vergessen ...",
            "Steche C<>H nach ...",
        ],
    },
    "en": {
        "labels": {"ollama": "Local (Ollama)", "anthropic": "Claude",
                   "openai": "ChatGPT", "gemini": "Gemini"},
        "subtitle": "Recommendations from RumX community tasting notes.",
        "examples_label": "What are you in the mood for?",
        "examples": [
            "Sweet and smooth for beginners, around €30",
            "What does the community say about Don\u00a0Papa?",
            "Which rum is good for baking?",
            "Value for money: which rums are worth it, which aren't?",
        ],
        "chat_placeholder": "What do you like? Flavors, occasion, budget ...",
        "new_chat": "New chat",
        "sliders_note": "Coming soon",
        "sliders": [
            ("Discovery", "Classics", "Hidden gems", 62),
            ("Price focus", "Flexible", "Value first", 44),
            ("Experience", "Beginner", "Expert", 72),
        ],
        "github": "GitHub",
        "splash_text": "Swirling the glass ...",
        "splash_update": "Freshly improved: an update is being installed, back in a moment ...",
        "tech_details": "Technical details",
        "feedback": "Send feedback",
        "feedback_title": "Your feedback",
        "feedback_intro": "What was good, what was wrong, what is missing? Stored anonymously, "
                          "please leave out anything personal.",
        "feedback_placeholder": "Your feedback ...",
        "feedback_attach": "Include the conversation (helps to trace mistakes)",
        "feedback_send": "Send",
        "feedback_empty": "Please write a few words first.",
        "feedback_limit": "Thanks, that is enough for this session.",
        "feedback_failed": "That did not work. Please try again later.",
        "feedback_thanks": "Thanks for your feedback!",
        "sources": "Sources",
        "col_rating": "Rating",
        "col_price": "Price",
        "col_age": "Age",
        "col_abv": "ABV",
        "ratings_tip": "{n} ratings",
        "more_matches": "More search matches",
        "more_matches_caption": "Found during search, but not cited in the answer.",
        "busy_retry": "One model is overloaded, asking {model} ...",
        "fallback_note": "{model} was overloaded, answered by {provider} ({current}).",
        "err_limit": "Today's {limit} demo questions are used up. Come back tomorrow.",
        "err_db": ("Something went wrong while searching the rums. Try again "
                   "or rephrase your question."),
        "err_max_tokens": ("Ran out of ink mid-logbook entry — the answer got too long. "
                           "Feel free to ask again, maybe a bit more focused."),
        "err_no_reply": "{provider} did not respond. {hint}",
        "hint_rate": "Rate limit reached. Please try again later.",
        "hint_busy": "This model is currently overloaded. Please try again later.",
        "hint_404": "This model is no longer available. Please try again later.",
        "hint_auth": "The API key is missing or invalid.",
        "hint_ollama": "Is the Ollama app running and the model installed (ollama list)?",
        "switch_label": "DE · **EN**",
        "switch_help": "Auf Deutsch wechseln",
        "thinking": [
            "Harvesting sugar cane ...",
            "Stirring the molasses ...",
            "Pressing fresh cane juice ...",
            "Waking the wild yeast ...",
            "Checking the dunder pit ...",
            "Heating the copper pot still ...",
            "Cutting the heads and tails ...",
            "Charring the oak casks ...",
            "Waiting on tropical aging ...",
            "Calculating the angel's share ...",
            "Inspecting the solera stack ...",
            "Rummaging through the rickhouse ...",
            "Drawing a cask sample ...",
            "Checking cask strength ...",
            "Popping the cork ...",
            "Pouring into a nosing glass ...",
            "Swirling the glass ...",
            "Letting the rum breathe ...",
            "Sniffing for esters ...",
            "Hunting for Jamaican funk ...",
            "Checking the high-ester gauge ...",
            "Adding a few drops of water ...",
            "Timing the finish ...",
            "Flipping through tasting notes ...",
            "Scanning the RumX shelves ...",
            "Unrolling the treasure map ...",
            "Polishing the shaker ...",
            "Squeezing fresh limes ...",
            "Crushing ice ...",
            "Tasting the orgeat ...",
            "Forgetting sherry in the cask ...",
            "Blending a C<>H mark ...",
        ],
    },
}


def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml," + urllib.parse.quote(svg)


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


CANVAS_GRAIN = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' width='180' height='180'>"
    "<filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.82' numOctaves='3' "
    "stitchTiles='stitch'/></filter>"
    "<rect width='180' height='180' filter='url(%23n)' opacity='0.04'/></svg>"
)
LOGO_URI = _data_uri(LOGO_PATH, "image/png")
SIDEBAR_SCENE_URI = _data_uri(SIDEBAR_SCENE_PATH, "image/webp")
BORDER_CANE_URI = _data_uri(BORDER_CANE_PATH, "image/webp")
BORDER_STILL_URI = _data_uri(BORDER_STILL_PATH, "image/webp")

CSS = f"""
<style>
header[data-testid="stHeader"] {{
    background: transparent;
    pointer-events: none !important;
}}
header[data-testid="stHeader"] [data-testid="stToolbar"],
header[data-testid="stHeader"] [data-testid="stToolbar"] > div {{
    pointer-events: none !important;
}}
header[data-testid="stHeader"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] * {{
    pointer-events: auto !important;
}}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {{
    visibility: visible !important;
    opacity: 1 !important;
}}
button[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button,
button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] button {{
    width: 2.6rem !important;
    height: 2.6rem !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    color: #F6F1E8 !important;
    border-radius: 0.55rem !important;
    transition: background-color 0.18s ease !important;
}}
button[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button {{
    background: rgba(246, 241, 232, 0.075) !important;
    backdrop-filter: blur(4px);
    transform: translateY(7px);
}}
button[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stExpandSidebarButton"] button:hover,
button[data-testid="stSidebarCollapseButton"]:hover,
[data-testid="stSidebarCollapseButton"] button:hover {{
    background: rgba(246, 241, 232, 0.15) !important;
}}
/* Subtle top-right DE/EN toggle aligned with the left sidebar button */
.st-key-lang_switch {{
    position: fixed !important;
    top: 1.0rem;
    right: 1rem;
    width: auto !important;
    z-index: 999991;
    margin: 0 !important;
}}
.st-key-lang_switch button {{
    height: 2.6rem !important;
    min-height: 2.6rem !important;
    padding: 0 0.75rem !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    color: rgba(182, 201, 203, 0.52) !important;
    border-radius: 0.55rem !important;
    font-size: 0.82rem !important;
    font-weight: 400 !important;
    letter-spacing: 0.04em;
    transition: background-color 0.18s ease !important;
}}
.st-key-lang_switch button strong {{
    color: #F6F1E8 !important;
    font-weight: 600 !important;
}}
.st-key-lang_switch button:hover {{
    background: rgba(246, 241, 232, 0.12) !important;
}}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapseButton"] svg {{
    width: 1.45rem !important;
    height: 1.45rem !important;
}}
section[data-testid="stSidebar"][data-collapsed="false"] {{
    width: 284px !important;
    min-width: 284px !important;
}}
section[data-testid="stSidebar"] {{
    border-right: 1px solid rgba(246, 241, 232, 0.12);
    z-index: 20;
}}
[data-testid="stSidebarUserContent"] {{
    padding-top: 0.75rem !important;
    padding-bottom: 1rem !important;
}}
section[data-testid="stSidebar"] hr {{
    margin: 0.75rem 0 !important;
}}
div:has(> [data-testid="stSidebarResizeHandle"]),
[data-testid="stSidebarResizeHandle"] {{
    display: none !important;
}}
#stChatInputInstructions {{ visibility: hidden !important; }}
#stChatInputInstructions.show-limit {{ visibility: visible !important; }}

/* RumX app pine-petrol backdrop (#1C2E30) + subtle grain + soft warm ambient glow */
[data-testid="stAppViewContainer"] {{
    background-color: #1C2E30;
    background-image:
        url("{CANVAS_GRAIN}"),
        radial-gradient(ellipse 68% 52% at 50% 24%, rgba(235, 160, 72, 0.10) 0%, transparent 66%);
    background-repeat: repeat, no-repeat;
    background-attachment: fixed;
}}
/* Continuous vertical oil-painted margins strictly outside the centered reading column */
[data-testid="stAppViewContainer"]::before,
[data-testid="stAppViewContainer"]::after {{
    content: "";
    position: fixed;
    top: 0;
    bottom: 0;
    width: max(0px, calc((100vw - 780px) / 2));
    pointer-events: none;
    z-index: 0;
    opacity: 0.48;
    transition: opacity 0.28s ease;
}}
[data-testid="stAppViewContainer"]::before {{
    left: 0;
    background: url("{BORDER_CANE_URI}") left -18px top / auto 100% no-repeat;
    mask-image: linear-gradient(to right, rgba(0,0,0,1) 0%, rgba(0,0,0,0.88) 28%, rgba(0,0,0,0.50) 56%, rgba(0,0,0,0.16) 80%, rgba(0,0,0,0) 100%);
    -webkit-mask-image: linear-gradient(to right, rgba(0,0,0,1) 0%, rgba(0,0,0,0.88) 28%, rgba(0,0,0,0.50) 56%, rgba(0,0,0,0.16) 80%, rgba(0,0,0,0) 100%);
}}
[data-testid="stAppViewContainer"]::after {{
    right: 0;
    background: url("{BORDER_STILL_URI}") right -24px top / auto 100% no-repeat;
    mask-image: linear-gradient(to left, rgba(0,0,0,1) 0%, rgba(0,0,0,0.88) 28%, rgba(0,0,0,0.50) 56%, rgba(0,0,0,0.16) 80%, rgba(0,0,0,0) 100%);
    -webkit-mask-image: linear-gradient(to left, rgba(0,0,0,1) 0%, rgba(0,0,0,0.88) 28%, rgba(0,0,0,0.50) 56%, rgba(0,0,0,0.16) 80%, rgba(0,0,0,0) 100%);
}}
[data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][data-collapsed="false"])::before,
[data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][aria-expanded="true"])::before {{
    opacity: 0;
}}
[data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][data-collapsed="false"])::after,
[data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][aria-expanded="true"])::after {{
    width: max(0px, calc((100vw - 284px - 780px) / 2));
}}
@media (max-width: 1380px) {{
    [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][data-collapsed="false"])::after,
    [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][aria-expanded="true"])::after {{
        opacity: 0;
    }}
}}
@media (max-width: 1120px) {{
    [data-testid="stAppViewContainer"]::before,
    [data-testid="stAppViewContainer"]::after {{
        display: none;
    }}
}}
#stMain,
[data-testid="stAppScrollToBottomContainer"] {{
    background: transparent;
    position: relative;
    z-index: 1;
}}
#stMain:focus-visible::before,
[data-testid="stAppScrollToBottomContainer"]:focus-visible::before {{
    content: none !important;
    box-shadow: none !important;
}}
#stMain:focus,
#stMain:focus-visible,
[data-testid="stAppScrollToBottomContainer"]:focus,
[data-testid="stAppScrollToBottomContainer"]:focus-visible {{
    outline: none !important;
}}
[data-testid="stBottom"] {{
    overflow-x: clip;
}}
[data-testid="stBottom"],
[data-testid="stBottom"] > div {{
    background: transparent !important;
    z-index: 5;
}}
[data-testid="stMainBlockContainer"],
[data-testid="stBottomBlockContainer"] {{ max-width: 800px; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.1rem; padding-bottom: 3rem; }}
[data-testid="stBottomBlockContainer"] {{
    position: relative;
    background: transparent !important;
    padding-bottom: 2.65rem !important;
}}
[data-testid="stBottomBlockContainer"]::before {{
    content: "";
    position: absolute;
    inset: -28px -72px 0 -72px;
    z-index: -1;
    pointer-events: none;
    background: radial-gradient(
        ellipse 50% 96% at 50% 100%,
        #1C2E30 0%,
        #1C2E30 60%,
        rgba(28, 46, 48, 0.72) 78%,
        rgba(28, 46, 48, 0.24) 90%,
        rgba(28, 46, 48, 0) 100%
    );
}}

/* Chat input styled in RumX pine-petrol & warm amber */
[data-testid="stChatInput"] > div {{
    background-color: #243A3D !important;
    border: 1px solid rgba(235, 168, 92, 0.34) !important;
    border-radius: 0.85rem !important;
}}
[data-testid="stChatInput"] > div:focus-within {{
    border-color: #E6923A !important;
    box-shadow: 0 0 0 1px rgba(230, 146, 58, 0.25) !important;
}}
[data-testid="stChatInputSubmitButton"] {{
    background-color: #E6923A !important;
    color: #162628 !important;
    border-radius: 0.55rem !important;
}}
[data-testid="stChatInputSubmitButton"]:disabled {{
    background-color: rgba(230, 146, 58, 0.38) !important;
    color: rgba(22, 38, 40, 0.72) !important;
}}

/* Disclaimer & Easter Egg */
.disclaimer {{
    position: absolute; left: 0; right: 0; bottom: 0.65rem; box-sizing: border-box;
    padding: 0 20px; text-align: center; pointer-events: none; z-index: 2;
    font-size: 0.75rem; color: rgba(184, 204, 208, 0.86); overflow: hidden;
    letter-spacing: 0.015em;
}}
.disclaimer-inner {{ display: inline-block; white-space: nowrap; transition: color 0.3s ease; }}
.ee-word.ee-active,
.ee-word2.ee-active {{
    pointer-events: auto; cursor: pointer; transition: color 0.18s ease;
    color: #F3AE5E; font-weight: 500;
    padding: 3px 1px;
}}
.ee-word.ee-active:hover,
.ee-word2.ee-active:hover {{
    color: #FFD093;
    text-decoration: underline dotted rgba(230, 146, 58, 0.75);
    text-underline-offset: 2px;
}}
.ee-pop {{ display: inline-block; animation: ee-pop 0.22s ease-out; }}
@keyframes ee-pop {{
    from {{ opacity: 0; transform: translateY(3px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes ee-shake {{
    0%, 100% {{ transform: translate3d(0, 0, 0); }}
    18% {{ transform: translate3d(-5px, 2px, 0); }}
    36% {{ transform: translate3d(5px, -3px, 0); }}
    54% {{ transform: translate3d(-4px, -2px, 0); }}
    72% {{ transform: translate3d(3px, 2px, 0); }}
    88% {{ transform: translate3d(-2px, 1px, 0); }}
}}
.ee-shaking {{ animation: ee-shake 0.45s ease-out; will-change: transform; }}
.ee-backdrop {{
    position: fixed; inset: 0; z-index: 99990;
    background: rgba(6, 20, 24, 0.82);
    display: flex; align-items: center; justify-content: center;
    opacity: 0; transition: opacity 0.28s ease;
    will-change: opacity;
}}
.ee-backdrop.ee-show {{ opacity: 1; }}
.ee-card {{
    position: relative; z-index: 2; max-width: 440px; width: calc(100% - 2rem);
    background: radial-gradient(380px 240px at 50% 0%, rgba(230, 146, 58, 0.18), transparent 72%), #1E3234;
    border: 1.5px solid rgba(230, 146, 58, 0.65); border-radius: 1rem;
    padding: 2rem 1.8rem 1.6rem; text-align: center; color: #F6F1E8;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.65), 0 0 40px rgba(230, 146, 58, 0.18);
    transform: scale(0.9) translate3d(0, 12px, 0);
    transition: transform 0.34s cubic-bezier(0.22, 1, 0.36, 1);
    will-change: transform;
}}
.ee-backdrop.ee-show .ee-card {{ transform: scale(1) translate3d(0, 0, 0); }}
.ee-card img {{
    width: 108px; height: 108px; border-radius: 50%; object-fit: cover;
    border: 2px solid #E6923A; margin-bottom: 1rem;
    box-shadow: 0 0 28px rgba(230, 146, 58, 0.32);
}}
.ee-card .ee-tag {{
    display: inline-block; font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: #F3AE5E; border: 1px solid rgba(230, 146, 58, 0.42); border-radius: 999px;
    padding: 0.22rem 0.75rem; margin-bottom: 0.75rem;
}}
.ee-card h2 {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.75rem; margin: 0 0 0.6rem; color: #F6F1E8;
}}
.ee-card p {{ font-size: 0.95rem; line-height: 1.55; color: rgba(246, 241, 232, 0.88); margin: 0 0 1.05rem; }}
.ee-card .ee-sub {{
    font-size: 0.82rem; line-height: 1.45; color: #B8CCD0;
    margin: -0.35rem 0 1.3rem; transition: color 0.3s ease;
}}
.ee-btn {{
    background: linear-gradient(135deg, #E6923A, #C97622); color: #0D262C;
    border: none; border-radius: 0.65rem; padding: 0.6rem 1.45rem;
    font-weight: 600; font-size: 0.92rem; cursor: pointer;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
.ee-btn:hover {{ transform: translateY(-1px); box-shadow: 0 6px 20px rgba(230, 146, 58, 0.35); }}

/* Start Screen (Variant B): centered oil logo, title, delicate compass hairline divider */
.hero {{
    display: flex; flex-direction: column; align-items: center;
    text-align: center; padding: 2.3rem 0 0.45rem;
}}
.hero > img {{
    display: block; width: 118px; height: 118px; border-radius: 50%; object-fit: cover;
    margin: 0 auto 1.25rem;
    border: 2px solid rgba(230, 146, 58, 0.82);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.38), 0 0 40px rgba(235, 160, 72, 0.22);
    transition: transform 0.25s ease, border-color 0.25s ease;
}}
.hero > img:hover {{
    transform: scale(1.04) rotate(-1.5deg);
    border-color: #F3AE5E;
}}
.hero h1 {{
    font-size: 2.55rem; font-weight: 600; margin: 0 0 0.5rem; line-height: 1.15;
    color: #F6F1E8; letter-spacing: 0.005em;
}}
.hero h1 [data-testid="stHeaderActionElements"] {{ display: none; }}
.hero p {{
    margin: 0 auto; max-width: 30rem; font-size: 0.96rem;
    color: #B6C9CB; line-height: 1.5;
}}
.hero-divider {{
    display: flex; align-items: center; justify-content: center; gap: 0.9rem;
    width: 100%; max-width: 320px; margin: 1.65rem auto 1.15rem; opacity: 0.8;
}}
.hero-divider-line {{
    height: 1px; flex: 1;
    background: linear-gradient(to right, transparent, rgba(243, 174, 94, 0.55));
}}
.hero-divider-line--right {{
    background: linear-gradient(to left, transparent, rgba(243, 174, 94, 0.55));
}}

.examples-label {{
    text-align: center; font-size: 0.94rem; font-weight: 500;
    color: #F3AE5E; margin: 0 0 0.95rem; letter-spacing: 0.015em;
}}
.st-key-examples {{
    max-width: 680px;
    margin: 0 auto;
}}
.st-key-examples [data-testid="stVerticalBlock"] {{
    gap: 0.65rem !important;
}}
.st-key-examples [data-testid="stHorizontalBlock"] {{
    align-items: stretch !important;
}}
.st-key-examples [data-testid="stColumn"] > div,
.st-key-examples [data-testid="stElementContainer"],
.st-key-examples [data-testid="stButton"] {{
    height: 100%;
}}
.st-key-examples button {{
    background: #243A3D;
    border: 1px solid rgba(235, 168, 92, 0.30);
    border-radius: 0.78rem;
    color: #F6F1E8;
    height: 100%;
    min-height: 4.15rem;
    padding: 0.8rem 1.15rem;
    text-align: center;
    justify-content: center;
    align-items: center;
    line-height: 1.38;
    white-space: normal;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
    transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.18s ease;
}}
.st-key-examples button p {{
    text-align: center;
    text-wrap: balance;
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
    font-size: 0.92rem;
}}
.st-key-examples button:hover {{
    border-color: #E6923A;
    background: #2B4448;
    transform: translateY(-2px);
}}

/* Sidebar brand + framed still-life vignette */
.sidebar-brand {{
    display: flex; flex-direction: column; align-items: center; text-align: center;
    gap: 0.4rem; padding: 0 0 0.55rem; margin-bottom: 0.1rem;
}}
.sidebar-brand img {{
    width: 90px; height: 90px; border-radius: 50%; object-fit: cover;
    border: 2px solid rgba(230, 146, 58, 0.8);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.42);
}}
.sidebar-brand h2 {{ margin: 0; font-size: 1.25rem; font-weight: 600; color: #F6F1E8; }}
.sidebar-vignette {{
    margin-top: 0.65rem; padding-top: 0.2rem;
}}
.sidebar-vignette-frame {{
    border-radius: 0.8rem; overflow: hidden;
    border: 1px solid rgba(246, 241, 232, 0.13);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.35);
}}
.sidebar-vignette-frame img {{
    display: block; width: 100%; height: 98px; object-fit: cover; object-position: center;
    opacity: 0.92;
}}
.sidebar-vignette-gh {{
    display: flex;
    justify-content: center;
    margin: 0.52rem 0 0;
}}
.sidebar-vignette-gh a {{
    display: inline-flex;
    align-items: center;
    gap: 0.36rem;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.03em;
    color: rgba(184, 204, 208, 0.66) !important;
    text-decoration: none !important;
    transition: color 0.16s ease;
}}
.sidebar-vignette-gh a svg {{
    width: 13px;
    height: 13px;
    fill: currentColor;
    opacity: 0.85;
}}
.sidebar-vignette-gh a:hover {{
    color: #F5D598 !important;
}}
/* Clean uniform slider preview without a cutout mask */
.sidebar-sliders {{
    position: relative;
    padding: 0.45rem 0.15rem;
    user-select: none;
}}
.sidebar-sliders-tracks {{
    display: flex;
    flex-direction: column;
    gap: 0.62rem;
    opacity: 0.30;
    filter: blur(0.9px);
    pointer-events: none;
}}
.sidebar-slider-row {{
    display: flex;
    flex-direction: column;
    gap: 0.24rem;
}}
.sidebar-slider-head {{
    font-size: 0.72rem;
    color: #F6F1E8;
    font-weight: 500;
}}
.sidebar-slider-ends {{
    display: flex;
    justify-content: space-between;
    font-size: 0.61rem;
    color: rgba(184, 204, 208, 0.85);
}}
.sidebar-slider-track {{
    position: relative;
    height: 4px;
    border-radius: 999px;
    background: rgba(246, 241, 232, 0.22);
}}
.sidebar-slider-fill {{
    height: 100%;
    border-radius: 999px;
    background: rgba(230, 146, 58, 0.82);
}}
.sidebar-slider-thumb {{
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: #F5D598;
    border: 1.5px solid #1C2E30;
}}
.sidebar-sliders-veil {{
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
}}
.sidebar-sliders-label {{
    font-size: 0.94rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: #F5D598;
    text-shadow: 0 1px 10px rgba(20, 19, 17, 0.95), 0 0 18px rgba(20, 19, 17, 0.85);
}}

/* Quiet editorial chat messages (no box-on-box!) */
[data-testid="stChatMessage"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.35rem 0 !important;
    margin-bottom: 0.9rem;
}}
/* User prompt: right-aligned RumX pine-petrol pill */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
    background: #243A3D !important;
    border: 1px solid rgba(235, 168, 92, 0.30) !important;
    border-radius: 1.05rem 1.05rem 0.25rem 1.05rem !important;
    padding: 0.65rem 1.05rem !important;
    width: fit-content;
    max-width: 82%;
    margin-left: auto;
    margin-bottom: 1.2rem;
}}
/* Space above a follow-up question, so that nothing of the previous answer shows above it
   once it is scrolled to the top (glideToQuestion; at most 58px from the edge). */
div:has(> [data-testid="stChatMessage"]) ~ div > [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
    margin-top: 1.75rem;
}}
[data-testid="stChatMessageAvatarUser"] {{
    display: none !important;
}}
/* The browser would otherwise move the page along when messages are drawn anew (scroll
   anchoring): the question left the top as soon as its answer was finished. */
[data-testid="stMain"] {{
    overflow-anchor: none;
}}
/* Assistant reply: open editorial text with circular oil-painted avatar */
[data-testid="stChatMessage"]:has(img[data-testid="stChatMessageAvatarImage"]) {{
    gap: 0.9rem;
    align-items: flex-start;
}}
/* ChatGPT/Claude pattern: latest assistant turn reserves a viewport below the user's
   question so the new question glides to the top and the answer streams into open space. */
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] > div:has(> [data-testid="stChatMessage"] img[data-testid="stChatMessageAvatarImage"]):not(:has(~ div [data-testid="stChatMessage"])) [data-testid="stChatMessage"],
[data-testid="stChatMessage"].rum-latest-turn {{
    min-height: calc(100dvh - 210px);
}}
@media (min-width: 1080px) {{
    /* Optical balance on wide desktops: compensate for assistant avatar width so text centers cleanly */
    [data-testid="stAppViewContainer"]:not(:has(section[data-testid="stSidebar"][data-collapsed="false"])) [data-testid="stChatMessage"] {{
        transform: translateX(-18px);
    }}
}}
[data-testid="stChatMessageContent"] {{
    margin: 0;
    padding-top: 0;
    color: #F6F1E8;
    line-height: 1.66;
}}
[data-testid="stChatMessageContent"] strong {{
    color: #F5D598;
    font-weight: 600;
}}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {{
    margin: 0;
}}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > p:first-child {{
    margin-top: 0;
}}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > p:last-child {{
    margin-bottom: 0;
}}
img[data-testid="stChatMessageAvatarImage"] {{
    width: 38px !important;
    height: 38px !important;
    border-radius: 50% !important;
    object-fit: cover !important;
    border: 1.5px solid rgba(230, 146, 58, 0.82) !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.42);
}}

/* Column-aligned tabular sources (no glowing pills, no emojis, no "ab" before prices) */
.sources-block {{
    margin-top: 1.15rem;
    padding-top: 0.72rem;
    border-top: 1px solid rgba(246, 241, 232, 0.14);
}}
.sources-block--nested {{
    margin-top: 0.25rem;
    padding-top: 0;
    border-top: none;
}}
.sources-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.65rem;
    padding-bottom: 0.42rem;
    font-size: 0.67rem;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    font-weight: 600;
    color: rgba(184, 204, 208, 0.78);
}}
.sources-head .sources-meta {{
    font-size: inherit;
    color: inherit;
}}
.sources-list {{
    border-top: 1px solid rgba(246, 241, 232, 0.10);
}}
.sources-row {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.46rem 0;
    border-bottom: 1px solid rgba(246, 241, 232, 0.09);
    font-size: 0.86rem;
    line-height: 1.35;
}}
.sources-row:last-child {{
    border-bottom: none;
}}
.sources-name {{
    display: flex;
    align-items: baseline;
    min-width: 0;
    flex: 1;
}}
.sources-idx {{
    flex-shrink: 0;
    min-width: 1.25rem;
    color: #F3AE5E;
    font-size: 0.78rem;
    font-variant-numeric: tabular-nums;
}}
.sources-name a {{
    display: inline-flex;
    align-items: baseline;
    min-width: 0;
    max-width: 100%;
    color: #F2CC87 !important;
    text-decoration: none !important;
    font-weight: 500;
    transition: color 0.16s ease;
}}
.sources-label {{
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}}
.sources-name a::after {{
    content: "↗";
    flex-shrink: 0;
    margin-left: 0.28em;
    font-size: 0.72em;
    color: rgba(242, 204, 135, 0.58);
    transition: transform 0.16s ease, color 0.16s ease;
}}
.sources-name a:hover {{
    color: #FFD996 !important;
}}
.sources-name a:hover .sources-label {{
    text-decoration: underline;
    text-decoration-color: rgba(255, 217, 150, 0.55);
    text-underline-offset: 3px;
}}
.sources-name a:hover::after {{
    color: #FFD996;
    transform: translate(1.5px, -1.5px);
}}
.sources-tag {{
    flex-shrink: 0;
    margin-right: 0.4rem;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #F3AE5E;
}}
.sources-meta {{
    display: grid;
    grid-template-columns: 4.3rem 3.7rem 3.4rem 3.2rem;
    gap: 0.65rem;
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-size: 0.82rem;
    color: #B8CCD0;
    flex-shrink: 0;
}}
.sources-meta > span {{
    white-space: nowrap;
}}
.sources-meta .sources-score {{
    color: #F6F1E8;
    font-weight: 600;
}}
.sources-meta .sources-empty {{
    opacity: 0.42;
}}

/* Thinking indicator & startup splash */
.thinking {{
    display: flex; align-items: center; gap: 0.65rem;
    height: 2rem; margin: 0; padding: 0;
    font-size: 0.94rem; line-height: 1;
    color: rgba(246, 241, 232, 0.82);
}}
.thinking-spinner {{
    width: 15px; height: 15px; flex-shrink: 0;
    border: 2px solid rgba(230, 146, 58, 0.25);
    border-top-color: #E6923A;
    border-radius: 50%;
    animation: rum-spin 0.8s linear infinite;
}}
@keyframes rum-spin {{ to {{ transform: rotate(360deg); }} }}
/* over the whole window: after an update the old page is still there underneath */
.splash {{
    position: fixed; inset: 0; z-index: 999999;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    text-align: center; padding: 0 1.5rem;
    background: rgba(28, 46, 48, 0.94); backdrop-filter: blur(6px);
}}
.splash-ring {{
    position: relative; width: 164px; height: 164px;
    margin: 0 auto 1.4rem;
    display: flex; align-items: center; justify-content: center;
}}
.splash-ring::before {{
    content: ""; position: absolute; inset: 0; border-radius: 50%;
    border: 2px solid rgba(230, 146, 58, 0.18);
    border-top-color: #E6923A;
    animation: rum-spin 1.6s linear infinite;
}}
.splash-ring img {{
    width: 148px; height: 148px; border-radius: 50%; object-fit: cover;
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.45);
}}
.splash h1 {{ font-size: 2.35rem; font-weight: 600; margin: 0 0 0.5rem; color: #F6F1E8; }}
.splash p {{ font-size: 0.96rem; color: #F3AE5E; margin: 0; }}

/* citation links in answers (rum names and superscript numbers, both carry a tooltip title) */
[data-testid="stChatMessage"] a[title] {{
    color: #F5D598 !important;
    text-decoration: none;
    font-weight: 600;
    padding: 0 1px;
    transition: color 0.16s ease;
}}
[data-testid="stChatMessage"] a[title] strong,
[data-testid="stChatMessage"] a[title] em {{
    color: inherit !important;
}}
[data-testid="stChatMessage"] a[title]:hover {{
    color: #FFD996 !important;
    text-decoration: underline;
    text-decoration-color: rgba(255, 217, 150, 0.55);
    text-underline-offset: 3px;
}}
/* the frame that holds the helper script and language marker take no room */
[data-testid="stElementContainer"]:has([data-testid="stIFrame"]),
[data-testid="stElementContainer"]:has(#rum-lang-cfg) {{ display: none; }}

@media (max-width: 640px) {{
    [data-testid="stMainBlockContainer"] {{ padding-top: 2.8rem; }}
    .hero {{ padding: 1.0rem 0 0.35rem; }}
    .hero > img {{ width: 102px; height: 102px; margin-bottom: 0.95rem; }}
    .hero h1 {{ font-size: 2.05rem; }}
    .hero-divider {{ margin: 1.2rem auto 0.85rem; }}
    .st-key-examples button {{ min-height: 3.55rem; padding: 0.65rem 0.95rem; }}
    [data-testid="stBottomBlockContainer"] {{ padding-bottom: 3.15rem !important; }}
    .sources-head {{
        font-size: 0.60rem;
        letter-spacing: 0.06em;
    }}
    .sources-meta {{
        grid-template-columns: 3.55rem 3.1rem 2.8rem 2.75rem;
        gap: 0.32rem;
        font-size: 0.76rem;
    }}
    .sources-row {{ font-size: 0.8rem; gap: 0.45rem; }}
    .disclaimer {{
        bottom: 0.38rem; padding: 0 124px 0 16px;
        text-align: center; font-size: 0.68rem; line-height: 1.3;
    }}
    .disclaimer-inner {{ white-space: normal; }}
}}
</style>
"""


@st.cache_data(ttl=60, show_spinner=False)
def ollama_models() -> list[str]:
    """Models installed in the local Ollama app (empty if it is not running)."""
    try:
        return sorted(m["name"] for m in httpx.get("http://localhost:11434/api/tags", timeout=2)
                      .json()["models"])
    except (httpx.HTTPError, ValueError, KeyError):
        return []


@st.cache_data(ttl=3600, show_spinner=False)
def cloud_models(provider: str) -> list[str]:
    """Hand-picked models the provider still serves; asked at most once an hour."""
    return model_choices(provider)


def model_options(provider: str) -> tuple[list[str], int]:
    """Dropdown entries for a provider and the position of its default model."""
    options = ollama_models() if provider == "ollama" else list(cloud_models(provider))
    if provider == config.LLM_PROVIDER and os.getenv("LLM_MODEL"):
        default = config.LLM_MODEL  # chosen in .env: always offered
        if default not in options:
            options.insert(0, default)
    else:
        default = config.PROVIDERS[provider]
    if provider in ("anthropic", "openai"):
        # On the owner's paid key, offer only the cheapest/configured model (no Sonnet/Opus).
        cheap = (FALLBACK[1] if FALLBACK and provider == FALLBACK[0]
                 else default if default in options
                 else options[0] if options else default)
        options, default = [cheap], cheap
    if not options:  # Ollama not running: show the default, the error comes when asking
        options = [default]
    return options, options.index(default) if default in options else 0


SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
CITATION = re.compile(r"\s?\[((?:RX|F)\d+(?:,\s*(?:RX|F)\d+)*)\](?!\()")


def numbers(answer: str) -> dict[str, int]:
    """1, 2, 3 ... for the sources in the order the answer first cites them."""
    order: dict[str, int] = {}
    for m in CITATION.finditer(answer):
        for ref in m.group(1).split(","):
            order.setdefault(ref.strip(), len(order) + 1)
    return order


# A rum's name in bold (or italics) right before its id: the name itself becomes the link
NAMED = re.compile(r"(\*\*|\*|_)([^*_\n]+?)\1\s?\[(RX\d+)\](?!\()")


def render(answer: str, sources) -> str:
    """The answer as shown: a rum's name before its id ("**Stroh 80** [RX1570]", see
    sommelier.bold_names) becomes a link to its RumX page, the id disappears. Other ids (a
    forum thread at the end of a sentence, a rum cited without its name) become small linked
    numbers ¹ ² with the name as tooltip, numbered like the sources below. The stored text
    keeps the ids, the model reads them in the next question."""
    by_ref = {s.ref: (s.name, s.url) for s in sources or []}
    order = numbered(answer)

    def link(m: re.Match) -> str:
        parts = []
        for ref in (r.strip() for r in m.group(1).split(",")):
            if ref in by_ref:
                parts.append(f"[{str(order[ref]).translate(SUPERSCRIPT)}]{_target(*by_ref[ref])}")
        return "\u2009".join(parts)  # thin space: ¹ ² and not ¹²

    text = _link_names(answer.replace("$", "\\$"), by_ref)  # "$" would start a formula
    return CITATION.sub(link, text)


def _target(name: str, url: str) -> str:
    return f'({url} "{name.replace(chr(34), chr(39))}")'


def _link_names(text: str, by_ref: dict[str, tuple[str, str]]) -> str:
    """"**Stroh 80** [RX1570]" -> "[**Stroh 80**](its RumX page)"."""
    def named(m: re.Match) -> str:
        if m.group(3) not in by_ref:
            return m.group(0)
        words = m.group(2).replace("[", "\\[").replace("]", "\\]")
        return f"[{m.group(1)}{words}{m.group(1)}]{_target(*by_ref[m.group(3)])}"
    return NAMED.sub(named, text)


def numbered(answer: str) -> dict[str, int]:
    """1, 2, 3 ... for the ids that stay numbers in the shown answer (not the linked names)."""
    return numbers(NAMED.sub("", answer))


def streamed(text: str, names: dict[str, tuple[str, str]] | None = None) -> str:
    """An answer while the model is still writing it: a rum's name before its id already as
    the link it is in the finished answer (names: id -> (name, link), from Sommelier.ask),
    other rum ids left out, forum ids as plain small numbers (their links come with the
    finished answer), an unfinished "[RX1" held back."""
    if text.rfind("[") > text.rfind("]"):
        text = text[:text.rfind("[")]
    if names:  # only looks: a slip here must not cost the answer, the final one links too
        from rumrag.sommelier import bold_names
        try:
            text = _link_names(bold_names(text, {ref: name for ref, (name, _) in names.items()}),
                               names)
        except Exception:
            log.exception("live links failed")
    order = numbers(re.sub(r"\[RX\d+\]", "", text))
    return CITATION.sub(lambda m: "\u2009".join(
        str(order[ref]).translate(SUPERSCRIPT) for ref in
        (r.strip() for r in m.group(1).split(",")) if not ref.startswith("RX")),
        text.replace("$", "\\$"))


def _source_row_html(s, idx: int | None = None, lang: str = "de") -> str:
    t = I18N[lang]
    idx_html = f'<span class="sources-idx">{idx}</span>' if idx is not None else ""
    url = html.escape(s.url, quote=True)
    name = html.escape(s.name)
    name_tip = html.escape(s.name, quote=True)
    if s.kind == "forum":
        return (
            f'<div class="sources-row">'
            f'<div class="sources-name">{idx_html}'
            f'<span class="sources-tag">Forum</span>'
            f'<a href="{url}" title="{name_tip}" target="_blank" rel="noopener noreferrer">'
            f'<span class="sources-label">{name}</span></a></div>'
            f'</div>'
        )
    fmt = (lambda v: f"{v:g}".replace(".", ",")) if lang == "de" else (lambda v: f"{v:g}")
    ratings = getattr(s, "ratings", None)
    score_txt = f"{fmt(s.rating)}/10" if s.rating else "—"
    score_cls = "sources-score" if s.rating else "sources-empty"
    score_tip = (f' title="{t["ratings_tip"].format(n=ratings)}"'
                 if s.rating and ratings else "")
    price_txt = ((f"{s.price_eur:.0f} €" if lang == "de" else f"€{s.price_eur:.0f}")
                 if s.price_eur else "—")
    price_cls = "" if s.price_eur else ' class="sources-empty"'
    age_val = getattr(s, "age", None)
    if age_val:
        age_unit = " J." if lang == "de" else (" yr" if age_val == 1 else " yrs")
        age_txt = fmt(age_val) + age_unit
    else:
        age_txt = "—"
    age_cls = "" if age_val else ' class="sources-empty"'
    abv_val = getattr(s, "abv", None)
    abv_txt = (f"{fmt(abv_val)} %" if lang == "de" else f"{fmt(abv_val)}%") if abv_val else "—"
    abv_cls = "" if abv_val else ' class="sources-empty"'
    return (
        f'<div class="sources-row">'
        f'<div class="sources-name">{idx_html}'
        f'<a href="{url}" title="{name_tip}" target="_blank" rel="noopener noreferrer">'
        f'<span class="sources-label">{name}</span></a></div>'
        f'<div class="sources-meta">'
        f'<span class="{score_cls}"{score_tip}>{score_txt}</span>'
        f'<span{price_cls}>{price_txt}</span>'
        f'<span{age_cls}>{age_txt}</span>'
        f'<span{abv_cls}>{abv_txt}</span>'
        f'</div></div>'
    )


def _sources_table_html(items, order: dict[str, int] | None = None,
                        nested: bool = False, lang: str = "de") -> str:
    t = I18N[lang]
    has_rums = any(s.kind != "forum" for s in items)
    meta_head = (
        f'<div class="sources-meta"><span>{t["col_rating"]}</span><span>{t["col_price"]}</span>'
        f'<span>{t["col_age"]}</span><span>{t["col_abv"]}</span></div>'
        if has_rums else ""
    )
    head = (
        "" if nested
        else f'<div class="sources-head"><span>{t["sources"]}</span>{meta_head}</div>'
    )
    rows = "".join(_source_row_html(s, order.get(s.ref) if order else None, lang=lang)
                   for s in items)
    cls = "sources-block sources-block--nested" if nested else "sources-block"
    return f'<div class="{cls}">{head}<div class="sources-list">{rows}</div></div>'


def show_sources(sources, answer: str, lang: str = "de") -> None:
    t = I18N[lang]
    order = numbers(answer)
    # rums first, then forum threads; within each, in the order the answer cites them
    cited = sorted((s for s in sources if s.ref in order),
                   key=lambda s: (s.kind == "forum", order[s.ref]))
    others = sorted((s for s in sources if s.ref not in order), key=lambda s: s.kind == "forum")
    if cited:
        # a number in the list only where the text shows that number (rum names are links)
        st.markdown(_sources_table_html(cited, order=numbered(answer) or None, lang=lang),
                    unsafe_allow_html=True)
    if others:
        with st.expander(t["more_matches"]):
            st.caption(t["more_matches_caption"])
            st.markdown(_sources_table_html(others, nested=True, lang=lang),
                        unsafe_allow_html=True)


def error_hint(e: Exception, provider: str, lang: str = "de") -> str:
    """A short explanation for the errors cloud models usually give."""
    from rumrag.setup import is_busy, is_database_error
    if is_database_error(e):  # its message holds SQL full of digits: no status codes to read
        return ""
    t = I18N[lang]
    msg = str(e).lower()
    if any(s in msg for s in ("429", "resource_exhausted", "rate limit", "quota")):
        return t["hint_rate"]
    if is_busy(e):
        return t["hint_busy"]
    if any(s in msg for s in ("404", "not_found", "not found", "no longer available")):
        return t["hint_404"]
    if any(s in msg for s in ("401", "403", "api key", "api_key", "permission")):
        return t["hint_auth"]
    if provider == "ollama":
        return t["hint_ollama"]
    return ""


@st.cache_resource(show_spinner=False)
def usage_table():
    """Today's question count lives in the database: it survives restarts of the app."""
    from sqlalchemy import text
    from rumrag.setup import engine
    db = engine()
    with db.begin() as c:
        c.execute(text("CREATE TABLE IF NOT EXISTS app_usage "
                       "(day date PRIMARY KEY, questions integer NOT NULL)"))
    return db


def count_question() -> int:
    """Counts one more question on the owner's keys; returns today's count (UTC day)."""
    from sqlalchemy import text
    with usage_table().begin() as c:
        return c.execute(text(
            "INSERT INTO app_usage VALUES (current_date, 1) ON CONFLICT (day) "
            "DO UPDATE SET questions = app_usage.questions + 1 RETURNING questions")).scalar()


st.set_page_config(page_title="Rum-Sommelier", page_icon=str(LOGO_PATH),
                   initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

if "lang" not in st.session_state:
    qp_lang = str(st.query_params.get("lang", "")).lower()
    st.session_state.lang = "en" if qp_lang == "en" else "de"
lang: str = st.session_state.lang
T = I18N[lang]
LABELS = T["labels"]
EXAMPLES = T["examples"]

HERO_HTML = (
    f'<div class="hero">'
    f'<img src="{LOGO_URI}" alt="Rum-Sommelier">'
    f'<h1>Rum-Sommelier</h1>'
    f'<p>{T["subtitle"]}</p>'
    f'<div class="hero-divider" aria-hidden="true">'
    f'<span class="hero-divider-line"></span>'
    f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#F3AE5E" stroke-width="1.4">'
    f'<polygon points="12,2 14.3,9.7 22,12 14.3,14.3 12,22 9.7,14.3 2,12 9.7,9.7" '
    f'fill="rgba(243,174,94,0.22)"/></svg>'
    f'<span class="hero-divider-line hero-divider-line--right"></span>'
    f'</div>'
    f'</div>'
)
SIDEBAR_BRAND_HTML = (
    f'<div class="sidebar-brand">'
    f'<img src="{LOGO_URI}" alt="Rum-Sommelier">'
    f'<h2>Rum-Sommelier</h2>'
    f'</div>'
)
SIDEBAR_VIGNETTE_HTML = (
    f'<div class="sidebar-vignette">'
    f'<div class="sidebar-vignette-frame">'
    f'<img src="{SIDEBAR_SCENE_URI}" alt="Rum-Stillleben">'
    f'</div>'
    f'<div class="sidebar-vignette-gh">'
    f'<a href="https://github.com/tizwe/rum-sommelier" target="_blank" rel="noopener noreferrer">'
    f'<svg viewBox="0 0 16 16" aria-hidden="true">'
    f'<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
    f'0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53'
    f'.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 '
    f'0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 '
    f'1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 '
    f'3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8'
    f'c0-4.42-3.58-8-8-8z"/></svg>'
    f'<span>{html.escape(T["github"])}</span></a></div>'
    f'</div>'
)
SIDEBAR_SLIDERS_HTML = (
    '<div class="sidebar-sliders" aria-label="' + html.escape(T["sliders_note"]) + '">'
    '<div class="sidebar-sliders-tracks" aria-hidden="true">'
    + "".join(
        f'<div class="sidebar-slider-row">'
        f'<div class="sidebar-slider-head"><span>{html.escape(label)}</span></div>'
        f'<div class="sidebar-slider-track">'
        f'<div class="sidebar-slider-fill" style="width:{pct}%"></div>'
        f'<span class="sidebar-slider-thumb" style="left:{pct}%"></span>'
        f'</div>'
        f'<div class="sidebar-slider-ends">'
        f'<span>{html.escape(lo)}</span><span>{html.escape(hi)}</span>'
        f'</div></div>'
        for label, lo, hi, pct in T["sliders"]
    )
    + '</div>'
    + '<div class="sidebar-sliders-veil">'
    + f'<span class="sidebar-sliders-label">{html.escape(T["sliders_note"])}</span>'
    + '</div></div>'
)
def splash_html(text: str) -> str:
    return (
        f'<div class="splash">'
        f'<div class="splash-ring"><img src="{LOGO_URI}" alt="Rum-Sommelier"></div>'
        f'<h1>Rum-Sommelier</h1>'
        f'<p>{text}</p>'
        f'</div>'
    )


class LimitReached(Exception):
    """The demo's questions for today are used up."""


THINKING = T["thinking"]


def _show_thinking(slot, text: str) -> None:
    slot.html(
        f'<div class="thinking"><span class="thinking-spinner"></span>'
        f'<span>{html.escape(text)}</span></div>'
    )


def _run_with_ticker(fn, slot, phrases: list[str], interval: float = 3.7,
                     live: dict | None = None):
    """Run fn() in a worker thread while rotating phrases at a steady cadence. live: once
    live["text"] holds the start of the answer, it is shown instead of the phrases."""
    result, error = [], []
    shown = ""  # the part of live["text"] on screen

    def worker() -> None:
        try:
            result.append(fn())
        except Exception as e:
            error.append(e)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    idx, last = 0, time.monotonic()
    while thread.is_alive() or (live and not error and len(shown) < len(live["text"])):
        thread.join(timeout=0.05)
        text = live.get("text", "") if live else ""
        if not text.startswith(shown):  # written again from the start (see Sommelier.ask)
            shown = ""
        if len(text) > len(shown):
            # The model sends a few words at a time; letting them appear a few letters at a
            # time reads smoothly, and a larger backlog is caught up faster.
            shown = text[:len(shown) + max(3, (len(text) - len(shown)) // 6)]
            slot.markdown(streamed(shown, live.get("names")))
        elif thread.is_alive() and not text and time.monotonic() - last >= interval:
            idx = (idx + 1) % len(phrases)
            _show_thinking(slot, phrases[idx])
            last = time.monotonic()
    if error:
        raise error[0]
    return result[0]


def code_version() -> int:
    """Changes with every update of the rumrag package (a push). Objects kept in the cache
    are built anew with it in their key ("ask() got an unexpected keyword argument")."""
    return max(p.stat().st_mtime_ns for p in (Path(__file__).parent / "rumrag").glob("*.py"))


@st.cache_resource(show_spinner=False, max_entries=1)  # the old one is dropped
def _sommelier(version: int):
    # On Streamlit Cloud a push does not re-import the package: the new Sommelier was built
    # from the old modules (the value ranking still gave two white rums after its fix). So
    # the package is imported afresh; sessions still running keep the old modules they have.
    for name in [m for m in sys.modules if m == "rumrag" or m.startswith("rumrag.")]:
        del sys.modules[name]
    from rumrag.sommelier import Sommelier
    return Sommelier()


def sommelier():
    return _sommelier(code_version())


@st.cache_resource(show_spinner=False, max_entries=8)
def _owner_llm(provider: str, model: str, version: int):
    from rumrag.setup import make_llm
    return make_llm(provider, model)


def owner_llm(provider: str, model: str):
    """A model on the owner's keys, built once and shared: a new client for every question
    would open a new connection to the provider each time (~0.1-0.3 s per call)."""
    return _owner_llm(provider, model, code_version())


@st.cache_resource(show_spinner=False, max_entries=1)
def _warmup_state(version: int) -> dict[str, bool]:
    return {"ready": False}


@st.cache_resource(show_spinner=False)
def _server() -> dict[str, bool]:
    """Lives as long as the server process: whether it has warmed up before, so a warm-up
    after a push says that an update is coming in (not a cold start)."""
    return {"warmed": False}


# Warm up the embedding model and Postgres name index once on server cold start,
# so the first question never gets interrupted by a second "Lade Modell und Index" box.
if not _warmup_state(code_version())["ready"]:
    splash = st.empty()
    splash.markdown(splash_html(T["splash_update"] if _server()["warmed"] else T["splash_text"]),
                    unsafe_allow_html=True)
    try:
        sommelier()
        _warmup_state(code_version())["ready"] = True
        _server()["warmed"] = True
    except Exception:  # e.g. DB offline: still show the app, the error appears when asking
        pass
    splash.empty()


# The conversation: {"role": "user" | "assistant", "content": str, "sources": [...],
# "wishes": {...} (what the sommelier understood, handed to the next question)}.
# A question that failed ("failed") and the error shown for it ("error") stay visible but are
# left out of the history the sommelier gets.
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.container(key="lang_switch"):
    if st.button(T["switch_label"], key="lang_toggle", help=T["switch_help"]):
        new_lang = "en" if lang == "de" else "de"
        st.session_state.lang = new_lang
        if new_lang == "en":
            st.query_params["lang"] = "en"
        elif "lang" in st.query_params:
            del st.query_params["lang"]
        st.rerun()

# Expose active UI language to the static helper script below without recreating its iframe.
st.markdown(f'<span id="rum-lang-cfg" data-lang="{lang}" style="display:none"></span>',
            unsafe_allow_html=True)

def chat_for_feedback() -> list[dict]:
    """The conversation as sent with feedback: texts, what the sommelier understood and
    which rums it showed, enough to trace a mistake."""
    chat = []
    for m in st.session_state.messages[-20:]:
        entry = {"role": m["role"], "content": m["content"][:4000]}
        if m.get("error"):
            entry["error"] = True
        if m.get("wishes"):
            entry["wishes"] = m["wishes"]
        if m.get("sources"):
            entry["sources"] = [s.ref for s in m["sources"]]
        chat.append(entry)
    return chat


@st.dialog(T["feedback_title"])
def feedback_dialog(model: str) -> None:
    st.caption(T["feedback_intro"])
    message = st.text_area(T["feedback_title"], max_chars=FEEDBACK_MAX, height=150,
                           placeholder=T["feedback_placeholder"], label_visibility="collapsed")
    attach = st.checkbox(T["feedback_attach"], disabled=not st.session_state.messages)
    if not st.button(T["feedback_send"], type="primary", icon=":material/send:"):
        return
    if not message.strip():
        st.warning(T["feedback_empty"])
        return
    if st.session_state.get("feedback_sent", 0) >= FEEDBACK_PER_SESSION:
        st.warning(T["feedback_limit"])
        return
    try:
        from rumrag.feedback import save
        save(message.strip()[:FEEDBACK_MAX], chat_for_feedback() if attach else None, lang,
             model, db=usage_table())
    except Exception as e:
        log.error("Feedback not saved", exc_info=e)
        st.error(T["feedback_failed"])
        return
    st.session_state.feedback_sent = st.session_state.get("feedback_sent", 0) + 1
    st.session_state.feedback_thanks = True
    st.rerun()  # closes the dialog


if st.session_state.pop("feedback_thanks", False):
    st.toast(T["feedback_thanks"], icon=":material/favorite:")

with st.sidebar:
    st.markdown(SIDEBAR_BRAND_HTML, unsafe_allow_html=True)
    # The answer model is set by the owner (LLM_PROVIDER / LLM_MODEL), not chosen by visitors
    provider, model = config.LLM_PROVIDER, config.LLM_MODEL
    if st.button(T["new_chat"], icon=":material/add_comment:", width="stretch"):
        if st.session_state.messages:
            st.session_state.messages = []
            st.rerun()
    if st.button(T["feedback"], icon=":material/rate_review:", width="stretch"):
        feedback_dialog(f"{provider}:{model}")

    st.divider()
    st.markdown(SIDEBAR_SLIDERS_HTML, unsafe_allow_html=True)
    st.divider()
    st.markdown(SIDEBAR_VIGNETTE_HTML, unsafe_allow_html=True)

# Helper script (character limit threshold, disclaimer + Easter egg, auto-scroll on send).
# Placed at a fixed slot BEFORE the message list with static content so Streamlit never
# recreates the iframe between turns (which would detach live MutationObservers).
st.iframe(r"""<script>
const win = window.parent;
const doc = win.document;

if (win._rumCounterObs) win._rumCounterObs.disconnect();
if (win.rumCounter) doc.removeEventListener("input", win.rumCounter, true);
win.rumCounter = () => {
  const el = doc.getElementById("stChatInputInstructions");
  if (!el) return;
  const m = (el.textContent || "").match(/(\d+)\s*\/\s*(\d+)/);
  el.classList.toggle("show-limit", Boolean(m && Number(m[1]) >= Number(m[2]) * 0.75));
};
doc.addEventListener("input", win.rumCounter, true);
win._rumCounterObs = new MutationObserver(win.rumCounter);
win._rumCounterObs.observe(doc.body, {childList: true, subtree: true, characterData: true});
win.rumCounter();

const EE_COPY = {
  de: {
    prefix: "Privates Hobbyprojekt – steht in keiner Verbindung zu ",
    by: "von",
    tag: (d) => "100 % Fassstärke · " + d + "× verschachtelt",
    title: "RumX-Paradoxon ausgelöst!",
    body: "Du hast <b>RumX von Oliver von RumX</b> bis ans Ende des Horizonts verfolgt. " +
          "Dafür geht virtuell ein Glas <b>Caroni 1996</b> aufs Haus.",
    sub: "Das Projekt steht aber weiterhin in keiner Verbindung zu ",
    btn: "Weitersegeln",
  },
  en: {
    prefix: "Private hobby project – not affiliated with ",
    by: "by",
    tag: (d) => "100% Cask Strength · nested " + d + "×",
    title: "RumX Paradox Triggered!",
    body: "You followed <b>RumX by Oliver by RumX</b> all the way to the horizon. " +
          "Have a virtual dram of <b>Caroni 1996</b> on the house.",
    sub: "Still, this project remains completely unaffiliated with ",
    btn: "Sail on",
  },
};
const currentLang = () => {
  const el = doc.getElementById("rum-lang-cfg");
  return (el && el.dataset.lang === "en") ? "en" : "de";
};
const disclaimerInnerHtml = (lg) =>
  EE_COPY[lg].prefix + '<span class="ee-word ee-active" data-next="Oliver">RumX</span><span class="ee-dot">.</span>';
const mountDisclaimer = () => {
  const bottom = doc.querySelector('[data-testid="stBottom"]');
  if (!bottom) return;
  const lg = currentLang();
  let bar = bottom.querySelector(".disclaimer");
  if (!bar) {
    bar = doc.createElement("div");
    bar.className = "disclaimer";
    bar.dataset.lang = lg;
    bar.innerHTML = '<span class="disclaimer-inner">' + disclaimerInnerHtml(lg) + '</span>';
    bottom.appendChild(bar);
  } else if (bar.dataset.lang !== lg) {
    bar.dataset.lang = lg;
    const inner = bar.querySelector(".disclaimer-inner");
    if (inner) {
      inner.style.transform = "";
      inner.innerHTML = disclaimerInnerHtml(lg);
    }
  }
};
if (win._rumDisclaimerObs) win._rumDisclaimerObs.disconnect();
win._rumDisclaimerObs = new MutationObserver(mountDisclaimer);
win._rumDisclaimerObs.observe(doc.body, {childList: true, subtree: true});
mountDisclaimer();

const findScroller = () => {
  for (const el of [
    doc.getElementById("stMain"),
    doc.querySelector('[data-testid="stAppScrollToBottomContainer"]'),
    doc.querySelector('[data-testid="stAppViewContainer"]'),
    doc.scrollingElement,
  ]) {
    if (el && el.scrollHeight > el.clientHeight + 2) return el;
  }
  return doc.getElementById("stMain") || doc.scrollingElement;
};
const markLatestTurn = () => {
  const msgs = Array.from(doc.querySelectorAll('[data-testid="stChatMessage"]'));
  const last = msgs[msgs.length - 1];
  const latest = last && last.querySelector('img[data-testid="stChatMessageAvatarImage"]') ? last : null;
  for (const m of msgs) {
    m.classList.toggle("rum-latest-turn", m === latest);
  }
  return msgs.length;
};
// Streamlit keeps a chat scrolled to its end by setting scrollTop, frame by frame. That pulled
// against scrollQuestionToTop: the page shook and the question ended up above the visible part.
// So those writes are ignored; this script scrolls with scrollTo, visitors scroll as usual.
const blockAutoScroll = () => {
  const main = doc.getElementById("stMain");
  if (!main || Object.hasOwn(main, "scrollTop")) return;
  const native = Object.getOwnPropertyDescriptor(win.Element.prototype, "scrollTop");
  let told = 0;
  Object.defineProperty(main, "scrollTop", {
    configurable: true,
    get() { return native.get.call(this); },
    set() {
      // Streamlit stops trying once its animation is interrupted and the page scrolls
      if (told) return;
      told = win.setTimeout(() => {
        main.dispatchEvent(new win.Event("pointerdown"));
        win.setTimeout(() => { main.dispatchEvent(new win.Event("scroll")); told = 0; }, 25);
      }, 150);
    },
  });
};
blockAutoScroll();
let scrollRaf = 0;
let scrollTimer = 0;
const glideToQuestion = () => {
  const userMsgs = doc.querySelectorAll('[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])');
  const lastUser = userMsgs[userMsgs.length - 1];
  const scroller = findScroller();
  if (!lastUser || !scroller) return;
  // close to the edge, but below the DE/EN switch where the two would overlap (narrow windows)
  const lang = doc.querySelector(".st-key-lang_switch");
  const overlaps = lang && lastUser.getBoundingClientRect().right > lang.getBoundingClientRect().left;
  const topPad = overlaps ? 58 : 24;
  let target = Math.round(
    scroller.scrollTop + (lastUser.getBoundingClientRect().top - scroller.getBoundingClientRect().top) - topPad
  );
  if (target < 40) target = 0;  // the first question already is at the top: no small jerk
  if (Math.abs(target - scroller.scrollTop) > 4) {
    scroller.scrollTo({ top: target, behavior: "smooth" });
  }
};
const scrollQuestionToTop = () => {
  if (scrollRaf) win.cancelAnimationFrame(scrollRaf);
  scrollRaf = win.requestAnimationFrame(() => {
    scrollRaf = 0;
    glideToQuestion();
  });
  if (scrollTimer) win.clearTimeout(scrollTimer);
  scrollTimer = win.setTimeout(() => {  // again, in case the layout was not final yet
    if (Date.now() > (win._rumWantScroll || 0) || !doc.querySelector(".thinking")) return;
    glideToQuestion();
  }, 220);
};
if (win._rumUserScroll) {
  doc.removeEventListener("wheel", win._rumUserScroll, true);
  doc.removeEventListener("touchstart", win._rumUserScroll, true);
  doc.removeEventListener("pointerdown", win._rumUserScroll, true);
}
if (win._rumScrollGuard) {
  doc.removeEventListener("scroll", win._rumScrollGuard, true);
  win._rumScrollGuard = null;
}
if (win._rumSubmitKey) {
  doc.removeEventListener("keydown", win._rumSubmitKey, true);
  win._rumSubmitKey = null;
}
if (win._rumSubmitClick) {
  doc.removeEventListener("click", win._rumSubmitClick, true);
  win._rumSubmitClick = null;
}
win._rumUserScroll = () => {
  win._rumWantScroll = 0;
};
doc.addEventListener("wheel", win._rumUserScroll, { capture: true, passive: true });
doc.addEventListener("touchstart", win._rumUserScroll, { capture: true, passive: true });

if (win._rumScrollObs) win._rumScrollObs.disconnect();
win._rumDomMsgs = markLatestTurn();
win._rumWasThinking = Boolean(doc.querySelector(".thinking"));
win._rumScrollObs = new MutationObserver(() => {
  blockAutoScroll();
  const count = markLatestTurn();
  const thinkingNow = Boolean(doc.querySelector(".thinking"));
  if (thinkingNow && (!win._rumWasThinking || count > (win._rumDomMsgs || 0))) {
    // New question sent: glide the new user question to the top of the viewport so the
    // answer streams directly into the reserved canvas below it.
    win._rumWantScroll = Date.now() + 1200;
    scrollQuestionToTop();
  } else if (win._rumWasThinking && !thinkingNow) {
    win._rumWantScroll = 0;
  }
  win._rumDomMsgs = count;
  win._rumWasThinking = thinkingNow;
});
// The whole page, not #stMain: Streamlit replaces that element while the page loads, and an
// observer on the old one would notice nothing.
win._rumScrollObs.observe(doc.body, {childList: true, subtree: true});

if (win._rumEE) doc.removeEventListener("click", win._rumEE);
win._rumEE = (ev) => {
  const word = ev.target && ev.target.closest && ev.target.closest(".ee-word.ee-active");
  if (!word) return;
  const bar = word.closest(".disclaimer");
  const inner = bar && bar.querySelector(".disclaimer-inner");
  const dot = inner && inner.querySelector(".ee-dot");
  if (!bar || !inner || !dot) return;

  const lg = currentLang();
  const copy = EE_COPY[lg];
  const next = word.dataset.next || "Oliver";
  const after = next === "Oliver" ? "RumX" : "Oliver";
  word.classList.remove("ee-active");

  const chunk = doc.createElement("span");
  chunk.className = "ee-pop";
  chunk.innerHTML = '&nbsp;' + copy.by + ' <span class="ee-word ee-active" data-next="' + after + '">' + next + '</span>';
  inner.insertBefore(chunk, dot);

  const depth = inner.querySelectorAll(".ee-word").length - 1;

  // On desktop (single line) measure against the chat column while keeping clear of
  // Streamlit Cloud's bottom-right badges. On phones (.disclaimer wraps left of the
  // badges), trigger cleanly after 6 taps.
  const wide = win.innerWidth > 640;
  const column = doc.querySelector('[data-testid="stBottomBlockContainer"]');
  const room = Math.min(bar.clientWidth - 2 * 110,
                        column ? column.clientWidth : bar.clientWidth);
  const tooWide = wide ? inner.offsetWidth >= room - 48 : depth >= 6;
  if (wide && tooWide && depth < 6) {
    inner.style.transformOrigin = "center bottom";
    inner.style.transform = "scale(" + ((room - 48) / inner.offsetWidth).toFixed(3) + ")";
  } else if (tooWide) {
    // Too wide: shake #stMain (not body, so fixed elements stay put), then particles
    // and the card.
    inner.querySelectorAll(".ee-active").forEach(el => el.classList.remove("ee-active"));
    const main = doc.getElementById("stMain");
    if (main) {
      main.classList.remove("ee-shaking");
      void main.offsetWidth;
      main.classList.add("ee-shaking");
      setTimeout(() => main.classList.remove("ee-shaking"), 480);
    }

    const logoSrc = (doc.querySelector(".hero img, .sidebar-brand img") || {}).src || "";
    const backdrop = doc.createElement("div");
    backdrop.className = "ee-backdrop";

    const canvas = doc.createElement("canvas");
    canvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:1;";
    const dpr = Math.min(win.devicePixelRatio || 1, 2);
    const w = win.innerWidth;
    const h = win.innerHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    backdrop.appendChild(canvas);

    const card = doc.createElement("div");
    card.className = "ee-card";
    card.innerHTML =
      (logoSrc ? '<img src="' + logoSrc + '" alt="Rum-Sommelier">' : '') +
      '<div class="ee-tag">' + copy.tag(depth) + '</div>' +
      '<h2>' + copy.title + '</h2>' +
      '<p>' + copy.body + '</p>' +
      '<p class="ee-sub">' + copy.sub +
      '<span class="ee-word2 ee-active" data-next="Oliver">RumX</span><span class="ee-dot2">.</span></p>' +
      '<button class="ee-btn" type="button">' + copy.btn + '</button>';
    backdrop.appendChild(card);
    doc.body.appendChild(backdrop);
    win.requestAnimationFrame(() => backdrop.classList.add("ee-show"));

    // Emojis are drawn once as sprites; each frame only copies them
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const icons = ["🥃", "🏴‍☠️", "🌴", "✨", "🪙", "⚓"];
    const sprites = icons.map((glyph) => {
      const off = doc.createElement("canvas");
      off.width = 48;
      off.height = 48;
      const octx = off.getContext("2d");
      octx.font = "32px sans-serif";
      octx.textAlign = "center";
      octx.textBaseline = "middle";
      octx.fillText(glyph, 24, 26);
      return off;
    });
    const colors = ["#D4AF37", "#F5E6B3", "#E89B3C", "#4FD1C5", "#FFFFFF"];
    const parts = [];
    for (let i = 0; i < 84; i++) {
      const fromLeft = i % 2 === 0;
      const x = fromLeft ? w * 0.1 : w * 0.9;
      const y = h * 0.94;
      const angle = (fromLeft ? -Math.PI / 3 : -2 * Math.PI / 3) + (Math.random() - 0.5) * 0.85;
      const speed = 560 + Math.random() * 580;  // px/sec
      parts.push({
        x, y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 120,
        rot: Math.random() * Math.PI * 2,
        vr: (Math.random() - 0.5) * 8,
        size: 12 + Math.random() * 14,
        sprite: i % 4 === 0 ? sprites[i % sprites.length] : null,
        color: colors[i % colors.length],
        life: 1,
        decay: 0.34 + Math.random() * 0.18,     // per sec (~2.3–2.9 s)
      });
    }
    let rafId = 0;
    let lastTs = 0;
    const tick = (ts) => {
      const dt = lastTs ? Math.min((ts - lastTs) / 1000, 0.05) : 1 / 60;
      lastTs = ts;
      ctx.clearRect(0, 0, w, h);
      const drag = Math.pow(0.62, dt);
      let alive = false;
      for (const p of parts) {
        if (p.life <= 0) continue;
        alive = true;
        p.vy += 880 * dt;
        p.vx *= drag;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.rot += p.vr * dt;
        p.life -= p.decay * dt;
        const alpha = p.life < 0.25 ? Math.max(0, p.life / 0.25) : 1;
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.translate(p.x, p.y);
        ctx.rotate(p.rot);
        if (p.sprite) {
          const s = p.size * 1.15;
          ctx.drawImage(p.sprite, -s / 2, -s / 2, s, s);
        } else {
          ctx.fillStyle = p.color;
          ctx.fillRect(-p.size * 0.35, -p.size * 0.16, p.size * 0.7, p.size * 0.32);
        }
        ctx.restore();
      }
      if (alive) rafId = win.requestAnimationFrame(tick);
      else canvas.remove();
    };
    rafId = win.requestAnimationFrame(tick);

    const close = () => {
      backdrop.classList.remove("ee-show");
      win.cancelAnimationFrame(rafId);
      setTimeout(() => backdrop.remove(), 300);
      inner.style.color = "";
      inner.style.transform = "";
      inner.innerHTML = disclaimerInnerHtml(currentLang());
    };
    backdrop.addEventListener("click", (e) => {
      const w2 = e.target && e.target.closest && e.target.closest(".ee-word2.ee-active");
      if (w2) {
        const sub = w2.closest(".ee-sub");
        const dot2 = sub && sub.querySelector(".ee-dot2");
        if (!sub || !dot2) return;
        const n2 = w2.dataset.next || "Oliver";
        const a2 = n2 === "Oliver" ? "RumX" : "Oliver";
        w2.classList.remove("ee-active");
        const c2 = doc.createElement("span");
        c2.className = "ee-pop";
        c2.innerHTML = '&nbsp;' + copy.by + ' <span class="ee-word2 ee-active" data-next="' + a2 + '">' + n2 + '</span>';
        sub.insertBefore(c2, dot2);
        const d2 = sub.querySelectorAll(".ee-word2").length - 1;
        if (d2 >= 4) {
          sub.querySelectorAll(".ee-active").forEach(el => el.classList.remove("ee-active"));
          const dest = atob("aHR0cHM6Ly93d3cueW91dHViZS5jb20vd2F0Y2g/dj1RRGlhM2UxMmN6Yw==");
          const opened = win.open(dest, "_blank", "noopener");
          if (!opened) win.location.href = dest;
        }
        return;
      }
      if (e.target === backdrop || e.target.closest(".ee-btn")) close();
    });
    const onKey = (e) => { if (e.key === "Escape") { close(); doc.removeEventListener("keydown", onKey); } };
    doc.addEventListener("keydown", onKey);
  }
};
doc.addEventListener("click", win._rumEE);
</script>""", height=1, alt="rum-counter")

# All messages, also the new question and its answer below, are in one container: so they have
# the same place on the page after the final st.rerun() and are not drawn twice for a moment.
chat = st.container()
for msg in st.session_state.messages:
    avatar = str(LOGO_PATH) if msg["role"] == "assistant" else None
    with chat.chat_message(msg["role"], avatar=avatar):
        if msg.get("error"):
            st.error(msg["content"])
            if msg.get("detail"):  # only with SHOW_ERRORS=1, see top
                with st.expander(T["tech_details"]):
                    st.caption(msg["detail"])
        else:
            st.markdown(render(msg["content"], msg.get("sources")))
            if msg.get("note"):
                st.caption(msg["note"])
        if msg.get("sources"):
            try:
                show_sources(msg["sources"], msg["content"], lang=lang)
            except Exception:  # e.g. a source from before an update: the answer still shows
                pass

# The hint fits the first question only; later ones answer the conversation.
question = st.chat_input("" if st.session_state.messages else T["chat_placeholder"],
                         max_chars=MAX_QUESTION)
examples = st.empty()
if not st.session_state.messages and not question:
    with examples.container():
        st.markdown(HERO_HTML, unsafe_allow_html=True)
        st.markdown(f'<p class="examples-label">{T["examples_label"]}</p>',
                    unsafe_allow_html=True)
        with st.container(key="examples"):
            for i in range(0, len(EXAMPLES), 2):
                row = EXAMPLES[i:i + 2]
                for col, example in zip(st.columns(len(row), gap="small"), row):
                    if col.button(example, width="stretch"):
                        question = example
if question:
    question = question[:MAX_QUESTION]  # max_chars is only checked in the browser
    examples.empty()
    history = [(m["role"], m["content"]) for m in st.session_state.messages
               if not (m.get("failed") or m.get("error"))]
    # the wishes behind the last answer, so "zu teuer" or "und stärker?" keeps the rest
    previous = next((m.get("wishes") for m in reversed(st.session_state.messages)
                     if m["role"] == "assistant" and not m.get("error")), None)
    understood: dict = {}  # filled by ask with this question's wishes
    st.session_state.messages.append({"role": "user", "content": question})
    chat.chat_message("user").markdown(question)
    with chat.chat_message("assistant", avatar=str(LOGO_PATH)):
        # Overloaded or rate-limited (free tiers often are): ask the next model of the same
        # provider, then the paid fallback, instead of showing an error. Not for a wrong key
        # or an unknown model.
        hosted = provider != "ollama"  # runs on the owner's keys
        # The first step (message -> search wishes, a short JSON) may run on a free small model
        # (UNDERSTAND_LLM), on the owner's keys only. Each try is (answer model, understanding
        # model or None = the same); if the understanding model is the busy one, the answer's
        # model does both.
        understand = (config.UNDERSTAND_LLM if hosted and config.UNDERSTAND_LLM
                      and os.getenv(KEY_ENV.get(config.UNDERSTAND_LLM[0], "")) else None)
        tries: list[tuple[tuple[str, str], tuple[str, str] | None]] = [
            ((provider, model), understand),
        ]
        if understand and understand != (provider, model):
            tries.append(((provider, model), None))
        fallbacks_loaded = False
        phrases = random.sample(THINKING, len(THINKING))
        thinking = st.empty()
        _show_thinking(thinking, phrases[0])
        from rumrag.setup import is_busy, is_database_error  # see top: cold start
        try:
            if hosted and count_question() > DAILY_LIMIT:
                raise LimitReached()
            client = sommelier()
            i = 0
            while i < len(tries):
                (prov, current), first = tries[i]
                try:
                    llm = owner_llm(prov, current)
                    understand_llm = owner_llm(*first) if first else None
                    # the answer so far and the rums it may name, written by the worker thread
                    live = {"text": "", "names": {}}
                    answer, sources = _run_with_ticker(
                        lambda: client.ask(question, history=history, llm=llm,
                                           previous=previous, understood=understood,
                                           understand_llm=understand_llm,
                                           on_text=lambda text: live.update(text=text),
                                           on_names=lambda names: live.update(names=names)),
                        thinking, phrases, live=live)
                    break
                except Exception as e:
                    if not is_busy(e):
                        raise
                    if i + 1 == len(tries) and not fallbacks_loaded:
                        # Check which backup model is still served only when the main model is
                        # actually overloaded, instead of on every page load.
                        fallbacks_loaded = True
                        options, _ = model_options(provider)
                        tries += [((provider, m), None) for m in options if m != model][:1]
                        if (hosted and FALLBACK and FALLBACK[0] != provider
                                and os.getenv(KEY_ENV[FALLBACK[0]])):
                            tries.append((FALLBACK, None))
                    if i + 1 >= len(tries):
                        raise
                    i += 1
                    _show_thinking(thinking, T["busy_retry"].format(model=tries[i][0][1]))
        except Exception as e:  # e.g. Ollama not running, wrong key, unknown model name
            thinking.empty()
            if not isinstance(e, LimitReached):
                log.error("Question failed: %s", question, exc_info=e)
            st.session_state.messages[-1]["failed"] = True
            text = (T["err_limit"].format(limit=DAILY_LIMIT)
                    if isinstance(e, LimitReached)
                    else T["err_db"] if is_database_error(e)
                    # the model hit its length limit (see setup.make_llm): rare, retrying helps
                    else T["err_max_tokens"]
                    if "max_tokens" in str(e).lower()
                    else T["err_no_reply"].format(provider=LABELS[provider],
                                                  hint=error_hint(e, provider, lang=lang)))
            st.session_state.messages.append({
                "role": "assistant", "error": True, "content": text,
                "detail": str(e)[:500] if SHOW_ERRORS and not isinstance(e, LimitReached)
                else ""})
        else:
            # the finished answer in place of the streamed one: the rerun below then draws
            # the same text, instead of a blank moment and the answer appearing again
            thinking.markdown(render(answer, sources))
            note = (T["fallback_note"].format(model=model, provider=LABELS[prov], current=current)
                    if (prov, current) != (provider, model) else None)
            st.session_state.messages.append({"role": "assistant", "content": answer,
                                              "sources": sources, "note": note,
                                              "wishes": dict(understood)})
    st.rerun()  # show the new messages from the history (and enable "Neuer Chat")
