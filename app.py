"""Rum-Sommelier: a small web app on top of the RAG pipeline.  Run: streamlit run app.py"""
import base64
import html
import logging
import os
import random
import re
import threading
import time
import urllib.parse
from pathlib import Path

import httpx
import streamlit as st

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

LABELS = {"ollama": "Lokal (Ollama)", "anthropic": "Claude", "openai": "ChatGPT", "gemini": "Gemini"}
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GOOGLE_API_KEY"}
# Budget and wishes go into the message itself; the sommelier reads them from there.
EXAMPLES = ["Süß und weich für Einsteiger, um die 30 €", "Funky Jamaica-Rum für einen Mai Tai",
            "Was halten Kenner vom Don Papa?"]
# Guards for the hosted demo, where questions run on the app owner's keys:
MAX_QUESTION = 500  # characters per question; a pasted essay would cost as much as 20 questions
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "150"))  # questions per day on those keys, all visitors
# Error details (SQL, stack traces) are for whoever runs the app: they always go to the log
# (terminal, or "Manage app" on Streamlit Cloud), into the chat only with SHOW_ERRORS=1.
SHOW_ERRORS = os.getenv("SHOW_ERRORS") == "1"
log = logging.getLogger("rum-sommelier")
# A paid model that answers when the free one is overloaded or its free quota is used up, e.g.
# "anthropic:claude-haiku-5-5". Without one of the visitor's own keys this is also the only model
# of that provider on offer, so nobody picks an expensive one on the owner's key.
FALLBACK = tuple(os.getenv("FALLBACK_LLM", "").split(":", 1)) if ":" in os.getenv(
    "FALLBACK_LLM", "") else None
ASSETS_DIR = Path(__file__).parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
SIDEBAR_SCENE_PATH = ASSETS_DIR / "sidebar_scene.webp"
BORDER_CANE_PATH = ASSETS_DIR / "border_cane_left.webp"
BORDER_STILL_PATH = ASSETS_DIR / "border_still_right.webp"
SUBTITLE = "Empfehlungen aus Community-Tasting-Notes von RumX."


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
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stStatusWidget"],
[data-testid="stToolbarActions"] {{ display: none !important; }}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {{
    visibility: visible !important;
    opacity: 1 !important;
}}
[data-testid="stExpandSidebarButton"] button,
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
[data-testid="stExpandSidebarButton"] button {{
    background: rgba(246, 241, 232, 0.075) !important;
    backdrop-filter: blur(4px);
}}
[data-testid="stExpandSidebarButton"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {{
    background: rgba(246, 241, 232, 0.15) !important;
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
        radial-gradient(ellipse 68% 52% at 50% 24%, rgba(235, 160, 72, 0.10) 0%, transparent 66%),
        radial-gradient(ellipse 85% 65% at 50% 100%, rgba(16, 28, 30, 0.36) 0%, transparent 72%);
    background-repeat: repeat, no-repeat, no-repeat;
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
[data-testid="stBottom"],
[data-testid="stBottom"] > div {{
    background: transparent !important;
    z-index: 5;
}}
[data-testid="stMainBlockContainer"],
[data-testid="stBottomBlockContainer"] {{ max-width: 800px; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.1rem; padding-bottom: 3rem; }}
[data-testid="stBottomBlockContainer"] {{
    background: linear-gradient(to top, #1C2E30 78%, rgba(28, 46, 48, 0)) !important;
    padding-bottom: 2.65rem !important;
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
.st-key-examples button {{
    background: #243A3D;
    border: 1px solid rgba(235, 168, 92, 0.30);
    color: #F6F1E8;
    min-height: 5.0rem;
    padding: 0.85rem 1rem;
    text-align: center;
    justify-content: center;
    align-items: center;
    line-height: 1.42;
    white-space: normal;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
    transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.18s ease;
}}
.st-key-examples button p {{
    text-align: center;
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
.sidebar-vignette p {{
    margin: 0.45rem 0 0; text-align: center; font-size: 0.68rem;
    color: rgba(184, 204, 208, 0.6); letter-spacing: 0.04em;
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
[data-testid="stChatMessageAvatarUser"] {{
    display: none !important;
}}
/* Assistant reply: open editorial text with circular oil-painted avatar */
[data-testid="stChatMessage"]:has(img[data-testid="stChatMessageAvatarImage"]) {{
    gap: 0.9rem;
    align-items: flex-start;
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
.splash {{ text-align: center; padding: 5rem 0 2rem; }}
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

/* citation numbers in answers (the only links with a tooltip title) */
[data-testid="stChatMessage"] a[title] {{
    color: #F3AE5E !important;
    text-decoration: none;
    font-weight: 600;
    padding: 0 1px;
}}
/* the frame that holds the helper script takes no room */
[data-testid="stElementContainer"]:has([data-testid="stIFrame"]) {{ display: none; }}

@media (max-width: 640px) {{
    [data-testid="stMainBlockContainer"] {{ padding-top: 2.8rem; }}
    .hero {{ padding: 1.0rem 0 0.35rem; }}
    .hero > img {{ width: 102px; height: 102px; margin-bottom: 0.95rem; }}
    .hero h1 {{ font-size: 2.05rem; }}
    .hero-divider {{ margin: 1.2rem auto 0.85rem; }}
    .st-key-examples button {{ min-height: 4.1rem; padding: 0.7rem 0.9rem; }}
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
def cloud_models(provider: str, api_key: str) -> list[str]:
    """Hand-picked models the provider still serves; asked at most once an hour."""
    return model_choices(provider, api_key or None)


def model_options(provider: str, api_key: str) -> tuple[list[str], int]:
    """Dropdown entries for a provider and the position of its default model."""
    options = ollama_models() if provider == "ollama" else list(cloud_models(provider, api_key))
    if provider == config.LLM_PROVIDER and os.getenv("LLM_MODEL"):
        default = config.LLM_MODEL  # chosen in .env: always offered
        if default not in options:
            options.insert(0, default)
    else:
        default = config.PROVIDERS[provider]
    if provider in ("anthropic", "openai") and not api_key:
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


def render(answer: str, sources) -> str:
    """The answer as shown: "[RX43, RX7]" becomes small linked numbers ¹ ² whose tooltip names
    the rum. The stored text keeps the ids, the model reads them in the next question."""
    by_ref = {s.ref: s for s in sources or []}
    order = numbers(answer)

    def link(m: re.Match) -> str:
        parts = []
        for ref in (r.strip() for r in m.group(1).split(",")):
            if ref in by_ref:
                s = by_ref[ref]
                title = s.name.replace('"', "'")
                parts.append(f'[{str(order[ref]).translate(SUPERSCRIPT)}]({s.url} "{title}")')
        return "\u2009".join(parts)  # thin space: ¹ ² and not ¹²

    return CITATION.sub(link, answer.replace("$", "\\$"))  # "$" would start a formula


def _source_row_html(s, idx: int | None = None) -> str:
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
    ratings = getattr(s, "ratings", None)
    score_txt = f"{s.rating:g}/10".replace(".", ",") if s.rating else "—"
    score_cls = "sources-score" if s.rating else "sources-empty"
    score_tip = f' title="{ratings} Bewertungen"' if s.rating and ratings else ""
    price_txt = f"{s.price_eur:.0f} €" if s.price_eur else "—"
    price_cls = "" if s.price_eur else ' class="sources-empty"'
    age_val = getattr(s, "age", None)
    age_txt = f"{age_val:g}".replace(".", ",") + " J." if age_val else "—"
    age_cls = "" if age_val else ' class="sources-empty"'
    abv_val = getattr(s, "abv", None)
    abv_txt = f"{abv_val:g} %".replace(".", ",") if abv_val else "—"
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


def _sources_table_html(items, order: dict[str, int] | None = None, nested: bool = False) -> str:
    has_rums = any(s.kind != "forum" for s in items)
    meta_head = (
        '<div class="sources-meta"><span>Wertung</span><span>Preis</span>'
        '<span>Alter</span><span>Alk.</span></div>'
        if has_rums else ""
    )
    head = (
        "" if nested
        else f'<div class="sources-head"><span>Quellen</span>{meta_head}</div>'
    )
    rows = "".join(_source_row_html(s, order[s.ref] if order else None) for s in items)
    cls = "sources-block sources-block--nested" if nested else "sources-block"
    return f'<div class="{cls}">{head}<div class="sources-list">{rows}</div></div>'


def show_sources(sources, answer: str) -> None:
    order = numbers(answer)
    cited = sorted((s for s in sources if s.ref in order), key=lambda s: order[s.ref])
    others = [s for s in sources if s.ref not in order]
    if cited:
        st.markdown(_sources_table_html(cited, order=order), unsafe_allow_html=True)
    if others:
        with st.expander("Weitere Treffer der Suche"):
            st.caption("Gefunden, aber in der Antwort nicht verwendet.")
            st.markdown(_sources_table_html(others, nested=True), unsafe_allow_html=True)


def error_hint(e: Exception, provider: str) -> str:
    """A short explanation for the errors cloud models usually give."""
    from rumrag.setup import is_busy, is_database_error
    if is_database_error(e):  # its message holds SQL full of digits: no status codes to read
        return ""
    msg = str(e).lower()
    if any(s in msg for s in ("429", "resource_exhausted", "rate limit", "quota")):
        return "Anfragelimit erreicht. Gratis-Kontingente sind klein: später nochmal oder anderes Modell."
    if is_busy(e):
        return "Das Modell ist gerade überlastet. Versuch es gleich nochmal oder wähle ein anderes."
    if any(s in msg for s in ("404", "not_found", "not found", "no longer available")):
        return "Dieses Modell gibt es nicht (mehr). Wähle ein anderes, die Liste prüft das stündlich."
    if any(s in msg for s in ("401", "403", "api key", "api_key", "permission")):
        return "Der API-Key fehlt oder ist ungültig."
    if provider == "ollama":
        return "Läuft die Ollama-App, und ist das Modell installiert (ollama list)?"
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
HERO_HTML = (
    f'<div class="hero">'
    f'<img src="{LOGO_URI}" alt="Rum-Sommelier">'
    f'<h1>Rum-Sommelier</h1>'
    f'<p>{SUBTITLE}</p>'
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
    f'<p>Tasting Notes · Community-Wissen</p>'
    f'</div>'
)
SPLASH_HTML = (
    f'<div class="splash">'
    f'<div class="splash-ring"><img src="{LOGO_URI}" alt="Rum-Sommelier"></div>'
    f'<h1>Rum-Sommelier</h1>'
    f'<p>Das Glas wird schon mal geschwenkt ...</p>'
    f'</div>'
)


class LimitReached(Exception):
    """The demo's questions for today are used up."""


# Rum-related lines shown while the sommelier works (rotated steadily every few seconds).
THINKING = [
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
]


def _show_thinking(slot, text: str) -> None:
    slot.html(
        f'<div class="thinking"><span class="thinking-spinner"></span>'
        f'<span>{html.escape(text)}</span></div>'
    )


def _run_with_ticker(fn, slot, phrases: list[str], interval: float = 3.7):
    """Run fn() in a worker thread while rotating phrases at a steady cadence."""
    result, error = [], []

    def worker() -> None:
        try:
            result.append(fn())
        except Exception as e:
            error.append(e)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    idx, last = 0, time.monotonic()
    while thread.is_alive():
        thread.join(timeout=0.25)
        if thread.is_alive() and time.monotonic() - last >= interval:
            idx = (idx + 1) % len(phrases)
            _show_thinking(slot, phrases[idx])
            last = time.monotonic()
    if error:
        raise error[0]
    return result[0]


@st.cache_resource(show_spinner=False)
def sommelier():
    from rumrag.sommelier import Sommelier
    return Sommelier()


@st.cache_resource(show_spinner=False)
def _warmup_state() -> dict[str, bool]:
    return {"ready": False}


# Warm up the embedding model and Postgres name index once on server cold start,
# so the first question never gets interrupted by a second "Lade Modell und Index" box.
if not _warmup_state()["ready"]:
    splash = st.empty()
    splash.markdown(SPLASH_HTML, unsafe_allow_html=True)
    try:
        sommelier()
        _warmup_state()["ready"] = True
    except Exception:  # e.g. DB offline: still show the app, the error appears when asking
        pass
    splash.empty()


# The conversation: {"role": "user" | "assistant", "content": str, "sources": [...],
# "wishes": {...} (what the sommelier understood, handed to the next question)}.
# A question that failed ("failed") and the error shown for it ("error") stay visible but are
# left out of the history the sommelier gets.
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown(SIDEBAR_BRAND_HTML, unsafe_allow_html=True)
    if st.button("Neuer Chat", icon=":material/add_comment:", width="stretch",
                 disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("KI-Modell")
    # Ollama only where it runs (on your own computer, not on the hosted demo)
    providers = [p for p in LABELS if p != "ollama" or ollama_models()]
    default = providers.index(config.LLM_PROVIDER) if config.LLM_PROVIDER in providers else 0
    provider = st.selectbox("Anbieter", providers, index=default, format_func=LABELS.get)
    api_key = ""
    if provider != "ollama":
        in_env = bool(os.getenv(KEY_ENV[provider]))
        api_key = st.text_input("API-Key", type="password",
                                placeholder="leer lassen: hinterlegter Key" if in_env
                                else f"oder {KEY_ENV[provider]} in .env",
                                help="Wird nur für diese Sitzung verwendet.")
    options, default_model = model_options(provider, api_key)
    model = st.selectbox("Modell", options, index=default_model, key=f"model_{provider}")
    if provider == "ollama":
        st.caption("Läuft auf deinem Rechner, kostenlos. Braucht eine laufende Ollama-App.")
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

const DISCLAIMER_HTML =
  '<span class="disclaimer-inner">Privates Hobbyprojekt – steht in keiner Verbindung zu ' +
  '<span class="ee-word ee-active" data-next="Oliver">RumX</span><span class="ee-dot">.</span></span>';
const mountDisclaimer = () => {
  const bottom = doc.querySelector('[data-testid="stBottom"]');
  if (bottom && !bottom.querySelector(".disclaimer")) {
    const bar = doc.createElement("div");
    bar.className = "disclaimer";
    bar.innerHTML = DISCLAIMER_HTML;
    bottom.appendChild(bar);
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
let scrollRaf = 0;
let scrollTimer = 0;
let answerTimers = [];
const clearAnswerTimers = () => {
  while (answerTimers.length) win.clearTimeout(answerTimers.pop());
};
const scrollDown = () => {
  if (scrollRaf) win.cancelAnimationFrame(scrollRaf);
  scrollRaf = win.requestAnimationFrame(() => {
    scrollRaf = 0;
    const scroller = findScroller();
    if (scroller) scroller.scrollTo({ top: scroller.scrollHeight, behavior: "smooth" });
  });
  if (scrollTimer) win.clearTimeout(scrollTimer);
  scrollTimer = win.setTimeout(() => {
    const scroller = findScroller();
    if (scroller && Date.now() <= (win._rumWantScroll || 0) && doc.querySelector(".thinking")) {
      scroller.scrollTo({ top: scroller.scrollHeight, behavior: "smooth" });
    }
  }, 180);
};
const scrollToAnswerStart = () => {
  const msgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
  const last = msgs[msgs.length - 1];
  const scroller = findScroller();
  if (!last || !scroller) return;
  const scrollerRect = scroller.getBoundingClientRect();
  const msgRect = last.getBoundingClientRect();
  const topPad = 56;
  if (msgRect.top < scrollerRect.top + topPad) {
    const target = Math.max(0, scroller.scrollTop + (msgRect.top - scrollerRect.top) - topPad);
    scroller.scrollTop = target;
  }
};
const triggerScrollOnSend = () => {
  clearAnswerTimers();
  win._rumSnapAnswerUntil = 0;
  win._rumWantScroll = Date.now() + 2500;
  scrollDown();
};
if (win._rumUserScroll) {
  doc.removeEventListener("wheel", win._rumUserScroll, true);
  doc.removeEventListener("touchstart", win._rumUserScroll, true);
}
win._rumUserScroll = () => {
  win._rumWantScroll = 0;
  win._rumSnapAnswerUntil = 0;
  clearAnswerTimers();
};
doc.addEventListener("wheel", win._rumUserScroll, { capture: true, passive: true });
doc.addEventListener("touchstart", win._rumUserScroll, { capture: true, passive: true });

if (win._rumSubmitKey) doc.removeEventListener("keydown", win._rumSubmitKey, true);
win._rumSubmitKey = (ev) => {
  if (ev.key !== "Enter" || ev.shiftKey || ev.isComposing) return;
  const ta = ev.target && ev.target.closest && ev.target.closest('[data-testid="stChatInputTextArea"]');
  if (ta && (ta.value || "").trim()) triggerScrollOnSend();
};
doc.addEventListener("keydown", win._rumSubmitKey, true);

if (win._rumSubmitClick) doc.removeEventListener("click", win._rumSubmitClick, true);
win._rumSubmitClick = (ev) => {
  const btn = ev.target && ev.target.closest && ev.target.closest('[data-testid="stChatInputSubmitButton"]');
  if (btn && !btn.disabled) triggerScrollOnSend();
};
doc.addEventListener("click", win._rumSubmitClick, true);

if (win._rumScrollObs) win._rumScrollObs.disconnect();
win._rumDomMsgs = doc.querySelectorAll('[data-testid="stChatMessage"]').length;
win._rumWasThinking = Boolean(doc.querySelector(".thinking"));
win._rumScrollObs = new MutationObserver(() => {
  const count = doc.querySelectorAll('[data-testid="stChatMessage"]').length;
  const thinkingNow = Boolean(doc.querySelector(".thinking"));
  if (thinkingNow && (!win._rumWasThinking || count > (win._rumDomMsgs || 0))) {
    // New question sent (thinking spinner just appeared): scroll down to it.
    clearAnswerTimers();
    win._rumSnapAnswerUntil = 0;
    win._rumWantScroll = Math.max(win._rumWantScroll || 0, Date.now() + 1200);
    scrollDown();
  } else if (win._rumWasThinking && !thinkingNow && count > 0) {
    // AI answer just replaced the thinking spinner: keep the start of the answer in view
    // instead of letting Streamlit's sticky-scroll pull past it to the very bottom.
    win._rumWantScroll = 0;
    win._rumSnapAnswerUntil = Date.now() + 1500;
    clearAnswerTimers();
    for (const ms of [60, 220, 500, 900]) {
      answerTimers.push(win.setTimeout(scrollToAnswerStart, ms));
    }
  } else if (!thinkingNow && Date.now() <= (win._rumSnapAnswerUntil || 0)) {
    win.requestAnimationFrame(scrollToAnswerStart);
  }
  win._rumDomMsgs = count;
  win._rumWasThinking = thinkingNow;
});
win._rumScrollObs.observe(doc.getElementById("stMain") || doc.body, {childList: true, subtree: true});

if (win._rumEE) doc.removeEventListener("click", win._rumEE);
win._rumEE = (ev) => {
  const word = ev.target && ev.target.closest && ev.target.closest(".ee-word.ee-active");
  if (!word) return;
  const bar = word.closest(".disclaimer");
  const inner = bar && bar.querySelector(".disclaimer-inner");
  const dot = inner && inner.querySelector(".ee-dot");
  if (!bar || !inner || !dot) return;

  const next = word.dataset.next || "Oliver";
  const after = next === "Oliver" ? "RumX" : "Oliver";
  word.classList.remove("ee-active");

  const chunk = doc.createElement("span");
  chunk.className = "ee-pop";
  chunk.innerHTML = '&nbsp;von <span class="ee-word ee-active" data-next="' + after + '">' + next + '</span>';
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
      '<div class="ee-tag">100 % Fassstärke · ' + depth + '× verschachtelt</div>' +
      '<h2>RumX-Paradoxon ausgelöst!</h2>' +
      '<p>Du hast <b>RumX von Oliver von RumX</b> bis ans Ende des Horizonts verfolgt. ' +
      'Dafür geht virtuell ein Glas <b>Caroni 1996</b> aufs Haus.</p>' +
      '<p class="ee-sub">Das Projekt steht aber weiterhin in keiner Verbindung zu ' +
      '<span class="ee-word2 ee-active" data-next="Oliver">RumX</span><span class="ee-dot2">.</span></p>' +
      '<button class="ee-btn" type="button">Weitersegeln</button>';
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
      inner.innerHTML = 'Privates Hobbyprojekt – steht in keiner Verbindung zu ' +
        '<span class="ee-word ee-active" data-next="Oliver">RumX</span><span class="ee-dot">.</span>';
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
        c2.innerHTML = '&nbsp;von <span class="ee-word2 ee-active" data-next="' + a2 + '">' + n2 + '</span>';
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

for msg in st.session_state.messages:
    avatar = str(LOGO_PATH) if msg["role"] == "assistant" else None
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("error"):
            st.error(msg["content"])
            if msg.get("detail"):  # only with SHOW_ERRORS=1, see top
                with st.expander("Technische Details"):
                    st.caption(msg["detail"])
        else:
            st.markdown(render(msg["content"], msg.get("sources")))
            if msg.get("note"):
                st.caption(msg["note"])
        if msg.get("sources"):
            try:
                show_sources(msg["sources"], msg["content"])
            except Exception:  # e.g. a source from before an update: the answer still shows
                pass

# The hint fits the first question only; later ones answer the conversation.
question = st.chat_input("" if st.session_state.messages else
                         "Was magst du? Aromen, Anlass, Budget ...", max_chars=MAX_QUESTION)
examples = st.empty()
if not st.session_state.messages and not question:
    with examples.container():
        st.markdown(HERO_HTML, unsafe_allow_html=True)
        st.markdown('<p class="examples-label">Wonach steht dir der Sinn?</p>',
                    unsafe_allow_html=True)
        with st.container(key="examples"):
            for col, example in zip(st.columns(len(EXAMPLES), gap="small"), EXAMPLES):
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
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant", avatar=str(LOGO_PATH)):
        # Overloaded or rate-limited (free tiers often are): ask the next model of the same
        # provider, then the paid fallback, instead of showing an error. Not for a wrong key
        # or an unknown model.
        hosted = provider != "ollama" and not api_key  # runs on the owner's keys
        chain = [(provider, model)] + [(provider, m) for m in options if m != model][:1]
        if hosted and FALLBACK and FALLBACK[0] != provider and os.getenv(KEY_ENV[FALLBACK[0]]):
            chain.append(FALLBACK)
        # The first step (message -> search wishes, a short JSON) may run on a free small model
        # (UNDERSTAND_LLM), on the owner's keys only. Each try is (answer model, understanding
        # model or None = the same); if the understanding model is the busy one, the answer's
        # model does both.
        understand = (config.UNDERSTAND_LLM if hosted and config.UNDERSTAND_LLM
                      and os.getenv(KEY_ENV.get(config.UNDERSTAND_LLM[0], "")) else None)
        tries = [(answer_model, understand if i == 0 else None)
                 for i, answer_model in enumerate(chain)]
        if understand and understand != chain[0]:
            tries.insert(1, (chain[0], None))
        phrases = random.sample(THINKING, len(THINKING))
        thinking = st.empty()
        _show_thinking(thinking, phrases[0])
        from rumrag.setup import is_busy, is_database_error, make_llm  # see top: cold start
        try:
            if hosted and count_question() > DAILY_LIMIT:
                raise LimitReached()
            client = sommelier()
            for i, ((prov, current), first) in enumerate(tries):
                try:
                    llm = make_llm(prov, current, api_key)
                    understand_llm = make_llm(*first) if first else None
                    answer, sources = _run_with_ticker(
                        lambda: client.ask(question, history=history, llm=llm,
                                           previous=previous, understood=understood,
                                           understand_llm=understand_llm),
                        thinking, phrases)
                    break
                except Exception as e:
                    if not (is_busy(e) and i + 1 < len(tries)):
                        raise
                    _show_thinking(thinking, f"Ein Modell ist überlastet, frage {tries[i + 1][0][1]} ...")
        except Exception as e:  # e.g. Ollama not running, wrong key, unknown model name
            thinking.empty()
            if not isinstance(e, LimitReached):
                log.error("Question failed: %s", question, exc_info=e)
            st.session_state.messages[-1]["failed"] = True
            text = (f"Für heute sind die {DAILY_LIMIT} Fragen der Demo aufgebraucht. Morgen geht's "
                    "weiter, oder trag links einen eigenen API-Key ein."
                    if isinstance(e, LimitReached)
                    else "Bei der Suche in den Rums ist etwas schiefgegangen. Versuch es "
                    "nochmal oder frag etwas anders." if is_database_error(e)
                    # the model hit its length limit (see setup.make_llm): rare, retrying helps
                    else "Mitten im Logbuch-Eintrag ist mir die Tinte ausgegangen, die Antwort "
                    "wurde zu lang. Frag gern nochmal, vielleicht etwas enger gefasst."
                    if "max_tokens" in str(e).lower()
                    else f"{LABELS[provider]} hat nicht geantwortet. {error_hint(e, provider)}")
            st.session_state.messages.append({
                "role": "assistant", "error": True, "content": text,
                "detail": str(e)[:500] if SHOW_ERRORS and not isinstance(e, LimitReached)
                else ""})
        else:
            thinking.empty()
            note = (f"{model} war überlastet, geantwortet hat {LABELS[prov]} ({current})."
                    if (prov, current) != (provider, model) else None)
            st.session_state.messages.append({"role": "assistant", "content": answer,
                                              "sources": sources, "note": note,
                                              "wishes": dict(understood)})
    st.rerun()  # show the new messages from the history (and enable "Neuer Chat")
