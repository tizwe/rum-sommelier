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
            "Ein Community-Liebling mit mindestens 8,0 Punkten"]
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
LOGO_PATH = Path(__file__).parent / "assets" / "logo.png"
SWIRL_PATH = Path(__file__).parent / "assets" / "logo_swirl.webp"
SUBTITLE = "Empfehlungen aus Community-Tasting-Notes von RumX."

def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml," + urllib.parse.quote(svg)


CANE_LEFT = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 345 760' fill='none'>"
    "<defs><linearGradient id='fade' x1='0' y1='0' x2='0' y2='1'>"
    "<stop offset='0%' stop-color='white' stop-opacity='1'/>"
    "<stop offset='73%' stop-color='white' stop-opacity='1'/>"
    "<stop offset='85%' stop-color='white' stop-opacity='0'/>"
    "</linearGradient><mask id='m'><rect width='345' height='760' fill='url(#fade)'/></mask></defs>"
    "<g mask='url(#m)' stroke='#D4AF37' fill='#D4AF37'>"
    "<g stroke-opacity='0.16' fill-opacity='0.06' stroke-width='1.35' stroke-linecap='round'>"
    "<path d='M 68.0 758.9 L 86.1 666.5 L 97.3 668.6 L 80.0 761.1 Z'/>"
    "<path d='M 86.8 663.1 L 108.5 572.4 L 118.8 574.8 L 97.9 665.7 Z'/>"
    "<path d='M 109.4 569.0 L 134.9 480.2 L 144.2 482.9 L 119.5 571.9 Z'/>"
    "<path d='M 135.9 476.9 L 165.3 390.1 L 173.7 392.9 L 145.1 480.0 Z'/>"
    "<path d='M 166.4 386.9 L 199.7 302.0 L 207.2 304.9 L 174.7 390.1 Z'/>"
    "<path d='M 201.0 298.9 L 238.0 218.0 L 244.6 221.0 L 208.3 302.2 Z'/>"
    "<path d='M 239.4 215.1 L 274.4 138.1 L 280.3 140.8 L 246.0 218.0 Z'/>"
    "<path d='M 275.6 135.3 L 303.4 67.0 L 308.6 69.0 L 281.6 137.7 Z'/>"
    "</g>"
    "<g stroke-opacity='0.24' stroke-width='2.0' stroke-linecap='round' fill='none'>"
    "<line x1='85.1' y1='664.7' x2='98.9' y2='667.3'/>"
    "<line x1='107.6' y1='570.5' x2='120.4' y2='573.5'/>"
    "<line x1='134.1' y1='478.3' x2='145.9' y2='481.7'/>"
    "<line x1='164.5' y1='388.2' x2='175.5' y2='391.8'/>"
    "<line x1='199.0' y1='300.1' x2='209.0' y2='303.9'/>"
    "<line x1='237.5' y1='216.0' x2='246.5' y2='220.0'/>"
    "<line x1='273.9' y1='136.1' x2='282.1' y2='139.9'/>"
    "</g>"
    "<g stroke-opacity='0.12' fill-opacity='0.07' stroke-width='1'>"
    "<path d='M 110 572 Q 70 546 34 552 Q 70 558 109 579 Z'/>"
    "<path d='M 143 481 Q 190 458 234 468 Q 190 470 142 488 Z'/>"
    "<path d='M 166 390 Q 122 358 80 360 Q 122 372 165 397 Z'/>"
    "<path d='M 207 303 Q 258 278 308 286 Q 258 291 206 310 Z'/>"
    "<path d='M 238 218 Q 196 178 158 168 Q 198 190 237 225 Z'/>"
    "<path d='M 245 219 Q 294 192 338 200 Q 294 205 244 226 Z'/>"
    "<path d='M 274 138 Q 242 96 212 78 Q 244 108 273 145 Z'/>"
    "<path d='M 281 139 Q 312 114 340 116 Q 312 126 280 146 Z'/>"
    "<path d='M 304 68 Q 292 36 280 12 Q 296 40 307 70 Z'/>"
    "<path d='M 308 69 Q 324 42 340 26 Q 325 52 310 73 Z'/>"
    "</g>"
    "<g stroke-opacity='0.11' fill-opacity='0.045' stroke-width='1.15' stroke-linecap='round'>"
    "<path d='M 25.2 759.2 L 40.2 672.8 L 49.3 674.3 L 34.8 760.8 Z'/>"
    "<path d='M 40.9 669.5 L 59.5 584.7 L 67.8 586.5 L 49.8 671.4 Z'/>"
    "<path d='M 60.3 581.4 L 81.8 498.6 L 89.4 500.5 L 68.5 583.5 Z'/>"
    "<path d='M 82.7 495.3 L 108.0 414.4 L 115.0 416.6 L 90.3 497.6 Z'/>"
    "<path d='M 109.1 411.2 L 138.3 332.4 L 144.6 334.6 L 116.0 413.8 Z'/>"
    "<path d='M 139.6 329.1 L 174.6 254.2 L 180.1 256.7 L 145.7 331.9 Z'/>"
    "<path d='M 176.2 251.1 L 216.9 180.1 L 221.6 182.7 L 181.4 254.1 Z'/>"
    "<path d='M 218.7 177.1 L 262.0 114.6 L 266.0 117.4 L 223.1 180.2 Z'/>"
    "</g>"
    "<g stroke-opacity='0.18' stroke-width='1.6' stroke-linecap='round' fill='none'>"
    "<line x1='39.2' y1='671.0' x2='50.8' y2='673.0'/>"
    "<line x1='58.6' y1='582.8' x2='69.4' y2='585.2'/>"
    "<line x1='80.9' y1='496.7' x2='91.1' y2='499.3'/>"
    "<line x1='107.3' y1='412.5' x2='116.7' y2='415.5'/>"
    "<line x1='137.6' y1='330.4' x2='146.4' y2='333.6'/>"
    "<line x1='174.1' y1='252.2' x2='181.9' y2='255.8'/>"
    "<line x1='216.5' y1='178.0' x2='223.5' y2='182.0'/>"
    "</g>"
    "<g stroke-opacity='0.095' fill-opacity='0.05' stroke-width='1'>"
    "<path d='M 82 498 Q 42 472 6 476 Q 42 484 81 505 Z'/>"
    "<path d='M 115 415 Q 158 392 198 400 Q 158 404 114 422 Z'/>"
    "<path d='M 138 332 Q 94 300 52 300 Q 94 314 137 339 Z'/>"
    "<path d='M 174 254 Q 134 218 96 210 Q 136 232 173 261 Z'/>"
    "<path d='M 221 181 Q 264 152 306 156 Q 264 166 220 188 Z'/>"
    "<path d='M 262 116 Q 246 80 232 54 Q 250 86 265 118 Z'/>"
    "<path d='M 265 117 Q 290 92 316 84 Q 290 102 267 121 Z'/>"
    "</g></g></svg>"
)

STILL_RIGHT = _svg_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 220 370' fill='none'>"
    "<g transform='translate(220 0) scale(-1 1)' stroke='#D4AF37' fill='#D4AF37' "
    "stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M 32 340 C 10 320 8 270 24 238 C 36 216 48 208 52 194 L 56 108 "
    "C 56 58 84 36 112 42 C 140 48 158 78 166 136' stroke-opacity='0.22' stroke-width='2' fill='none'/>"
    "<path d='M 120 340 C 142 320 144 270 128 238 C 116 216 104 208 100 194 L 96 112 "
    "C 96 84 86 70 74 72' stroke-opacity='0.22' stroke-width='2' fill='none'/>"
    "<path d='M 32 340 C 10 320 8 270 24 238 C 36 216 48 208 52 194 L 100 194 "
    "C 104 208 116 216 128 238 C 144 270 142 320 120 340 Z' fill-opacity='0.065' stroke='none'/>"
    "<path d='M 52 194 L 56 112 L 96 112 L 100 194 Z' fill-opacity='0.04' stroke='none'/>"
    "<line x1='46' y1='194' x2='106' y2='194' stroke-opacity='0.26' stroke-width='2.2'/>"
    "<line x1='52' y1='132' x2='100' y2='132' stroke-opacity='0.18' stroke-width='1.4'/>"
    "<line x1='18' y1='276' x2='134' y2='276' stroke-opacity='0.14' stroke-width='1.2' stroke-dasharray='4 4'/>"
    "<path d='M 24 340 L 128 340 L 134 356 L 18 356 Z' fill-opacity='0.09' stroke-opacity='0.22' stroke-width='1.6'/>"
    "<rect x='148' y='136' width='40' height='220' rx='5' fill-opacity='0.045' stroke-opacity='0.18' stroke-width='1.5'/>"
    "<line x1='148' y1='148' x2='188' y2='148' stroke-opacity='0.12' stroke-width='1.1'/>"
    "<path d='M 156 158 C 180 166 156 182 180 190 C 156 198 180 214 156 222 "
    "C 180 230 156 246 180 254 C 156 262 180 278 156 286 C 180 294 156 310 180 318 "
    "C 156 326 174 333 188 334' stroke-opacity='0.19' stroke-width='1.6' fill='none'/>"
    "<line x1='188' y1='334' x2='208' y2='334' stroke-opacity='0.19' stroke-width='1.5'/>"
    "</g></svg>"
)

CSS = f"""
<style>
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stStatusWidget"],
[data-testid="stToolbarActions"] {{ display: none !important; }}
[data-testid="stSidebarCollapseButton"] {{
    visibility: visible !important;
    opacity: 1 !important;
}}
section[data-testid="stSidebar"][data-collapsed="false"] {{
    width: 288px !important;
    min-width: 288px !important;
}}
div:has(> [data-testid="stSidebarResizeHandle"]),
[data-testid="stSidebarResizeHandle"] {{
    display: none !important;
}}
#stChatInputInstructions {{ visibility: hidden !important; }}
#stChatInputInstructions.show-limit {{ visibility: visible !important; }}
[data-testid="stAppViewContainer"] {{
    background-color: #0D1B2A;
    background-image:
        url("{CANE_LEFT}"),
        url("{STILL_RIGHT}"),
        radial-gradient(600px 340px at 50% 10%, rgba(212, 175, 55, 0.11), transparent 70%);
    background-position: left 0px bottom 0px, right 28px bottom 112px, center top;
    background-size: 385px auto, 205px auto, auto;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}
#stMain,
[data-testid="stAppScrollToBottomContainer"] {{
    background: transparent;
}}
@media (max-width: 1200px) {{
    [data-testid="stAppViewContainer"] {{
        background-size: 385px auto, 160px auto, auto;
    }}
}}
@media (max-width: 820px) {{
    [data-testid="stAppViewContainer"] {{
        background-image:
            radial-gradient(600px 340px at 50% 10%, rgba(212, 175, 55, 0.11), transparent 70%);
    }}
}}
[data-testid="stMainBlockContainer"],
[data-testid="stBottomBlockContainer"] {{ max-width: 760px; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.25rem; padding-bottom: 3rem; }}
[data-testid="stBottomBlockContainer"] {{ padding-bottom: 2.5rem !important; }}
.disclaimer {{
    position: absolute; left: 0; right: 0; bottom: 0.65rem; box-sizing: border-box;
    padding: 0 20px; text-align: center; pointer-events: none; z-index: 2;
    font-size: 0.74rem; color: rgba(238, 242, 246, 0.42); overflow: hidden;
}}
.disclaimer-inner {{ display: inline-block; white-space: nowrap; transition: color 0.3s ease; }}
.ee-word.ee-active,
.ee-word2.ee-active {{
    pointer-events: auto; cursor: pointer; transition: color 0.18s ease;
    color: rgba(228, 197, 106, 0.65);
    padding: 3px 1px;
}}
.ee-word.ee-active:hover,
.ee-word2.ee-active:hover {{
    color: rgba(228, 197, 106, 0.92);
    text-decoration: underline dotted rgba(212, 175, 55, 0.6);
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
    background: rgba(7, 15, 24, 0.80);
    display: flex; align-items: center; justify-content: center;
    opacity: 0; transition: opacity 0.28s ease;
    will-change: opacity;
}}
.ee-backdrop.ee-show {{ opacity: 1; }}
.ee-card {{
    position: relative; z-index: 2; max-width: 440px; width: calc(100% - 2rem);
    background: radial-gradient(380px 240px at 50% 0%, rgba(212, 175, 55, 0.16), transparent 72%), #102033;
    border: 1.5px solid rgba(212, 175, 55, 0.65); border-radius: 1rem;
    padding: 2rem 1.8rem 1.6rem; text-align: center; color: #EEF2F6;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.65), 0 0 40px rgba(212, 175, 55, 0.18);
    transform: scale(0.9) translate3d(0, 12px, 0);
    transition: transform 0.34s cubic-bezier(0.22, 1, 0.36, 1);
    will-change: transform;
}}
.ee-backdrop.ee-show .ee-card {{ transform: scale(1) translate3d(0, 0, 0); }}
.ee-card img {{
    width: 108px; height: 108px; border-radius: 50%;
    border: 2px solid #D4AF37; margin-bottom: 1rem;
    box-shadow: 0 0 28px rgba(212, 175, 55, 0.32);
}}
.ee-card .ee-tag {{
    display: inline-block; font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: #E4C56A; border: 1px solid rgba(212, 175, 55, 0.35); border-radius: 999px;
    padding: 0.22rem 0.75rem; margin-bottom: 0.75rem;
}}
.ee-card h2 {{
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.75rem; margin: 0 0 0.6rem; color: #F5E6B3;
}}
.ee-card p {{ font-size: 0.95rem; line-height: 1.55; color: rgba(238, 242, 246, 0.85); margin: 0 0 1.05rem; }}
.ee-card .ee-sub {{
    font-size: 0.8rem; line-height: 1.45; color: rgba(238, 242, 246, 0.56);
    margin: -0.35rem 0 1.3rem; transition: color 0.3s ease;
}}
.ee-btn {{
    background: linear-gradient(135deg, #D4AF37, #B89124); color: #0D1B2A;
    border: none; border-radius: 0.65rem; padding: 0.6rem 1.45rem;
    font-weight: 600; font-size: 0.92rem; cursor: pointer;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
.ee-btn:hover {{ transform: translateY(-1px); box-shadow: 0 6px 20px rgba(212, 175, 55, 0.35); }}

.hero {{ text-align: center; padding: 2rem 0 1.85rem; }}
.hero img {{
    display: block; margin: 0 auto 1.2rem;
    width: 132px; height: 132px; border-radius: 50%;
    border: 1.5px solid rgba(212, 175, 55, 0.5);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.42);
    transition: transform 0.25s ease, border-color 0.25s ease;
}}
.hero img:hover {{
    transform: scale(1.03) rotate(-1.5deg);
    border-color: rgba(212, 175, 55, 0.8);
}}
.hero h1 {{ font-size: 2.5rem; font-weight: 600; margin: 0 0 0.5rem; letter-spacing: 0.01em; }}
.hero h1 [data-testid="stHeaderActionElements"] {{ display: none; }}
.hero p {{ margin: 0 auto; max-width: 32rem; font-size: 0.98rem; opacity: 0.75; line-height: 1.5; }}

.examples-label {{
    text-align: center; font-size: 0.92rem;
    color: rgba(228, 197, 106, 0.8); margin: 0.4rem 0 0.8rem;
}}
.st-key-examples button {{
    background: rgba(19, 35, 54, 0.88);
    border: 1px solid rgba(212, 175, 55, 0.22);
    min-height: 5.2rem;
    padding: 0.85rem 1rem;
    text-align: center;
    justify-content: center;
    align-items: center;
    line-height: 1.42;
    white-space: normal;
    transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.18s ease;
}}
.st-key-examples button p {{
    text-align: center;
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
}}
.st-key-examples button:hover {{
    border-color: #D4AF37;
    background: rgba(24, 44, 68, 0.96);
    transform: translateY(-2px);
}}

.sidebar-brand {{
    display: flex; flex-direction: column; align-items: center; text-align: center;
    gap: 0.6rem; padding: 0.25rem 0 0.9rem; margin-bottom: 0.2rem;
}}
.sidebar-brand img {{
    width: 112px; height: 112px; border-radius: 50%;
    border: 1.5px solid rgba(212, 175, 55, 0.52);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.38);
}}
.sidebar-brand h2 {{ margin: 0; font-size: 1.35rem; font-weight: 600; }}

[data-testid="stChatMessage"] {{
    background: rgba(19, 35, 54, 0.90);
    backdrop-filter: blur(2px);
    border: 1px solid rgba(212, 175, 55, 0.12);
    border-radius: 0.85rem;
    padding: 0.85rem 1rem;
    margin-bottom: 0.55rem;
}}
[data-testid="stChatMessageContent"] {{
    margin: auto 0;
    padding-top: 0;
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
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > p:only-child {{
    line-height: 1.3;
    transform: translateY(-2px);
}}
.sources-sep {{
    border: none; height: 1px;
    background: linear-gradient(90deg, rgba(212, 175, 55, 0.4), rgba(238, 242, 246, 0.08));
    margin: 0.57rem 0 0.4rem;
}}
img[data-testid="stChatMessageAvatarImage"] {{
    border-radius: 50%;
    border: 1px solid rgba(212, 175, 55, 0.4);
}}
.thinking {{
    display: flex; align-items: center; gap: 0.65rem;
    height: 2rem; margin: 0; padding: 0;
    font-size: 0.94rem; line-height: 1;
    color: rgba(238, 242, 246, 0.78);
}}
.thinking-spinner {{
    width: 15px; height: 15px; flex-shrink: 0;
    border: 2px solid rgba(212, 175, 55, 0.25);
    border-top-color: #D4AF37;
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
    border: 2px solid rgba(212, 175, 55, 0.16);
    border-top-color: #D4AF37;
    animation: rum-spin 1.6s linear infinite;
}}
.splash-ring img {{
    width: 148px; height: 148px; border-radius: 50%;
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.45);
}}
.splash h1 {{ font-size: 2.35rem; font-weight: 600; margin: 0 0 0.5rem; }}
.splash p {{ font-size: 0.96rem; color: rgba(228, 197, 106, 0.8); margin: 0; }}
[data-testid="stChatMessageAvatarUser"] {{
    background-color: #1A2F47 !important;
    color: #E4C56A !important;
    border: 1px solid rgba(212, 175, 55, 0.4);
    border-radius: 50% !important;
}}
[data-testid="stChatMessageAvatarUser"] * {{
    color: #E4C56A !important;
}}
/* citation numbers in answers (the only links with a tooltip title) */
[data-testid="stChatMessage"] a[title] {{
    text-decoration: none;
    font-weight: 600;
    padding: 0 1px;
}}
/* the frame that holds the helper script takes no room */
[data-testid="stElementContainer"]:has([data-testid="stIFrame"]) {{ display: none; }}
@media (max-width: 640px) {{
    [data-testid="stMainBlockContainer"] {{ padding-top: 3.2rem; }}
    .hero {{ padding: 0.6rem 0 1.2rem; }}
    .hero img {{ width: 116px; height: 116px; margin-bottom: 0.9rem; }}
    .st-key-examples button {{ min-height: 4.3rem; padding: 0.7rem 0.9rem; }}
    [data-testid="stBottomBlockContainer"] {{ padding-bottom: 3.1rem !important; }}
    .disclaimer {{
        bottom: 0.38rem; padding: 0 124px 0 16px;
        text-align: center; font-size: 0.68rem; line-height: 1.3;
    }}
    .disclaimer-inner {{ white-space: normal; }}
}}
</style>
"""


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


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


def source_line(s) -> str:
    if s.kind == "forum":
        return f"💬 Forum: [{s.name}]({s.url})"
    price = f"ab {s.price_eur:.0f} €" if s.price_eur else "kein Angebot"
    # getattr: answers kept in the chat from before an update have sources without them
    ratings = getattr(s, "ratings", None)
    votes = f" ({ratings} Bewertungen)" if s.rating and ratings else ""
    extra = "".join(f" · {x}" for x in (getattr(s, "years", lambda: "")(), s.strength()) if x)
    return f"🥃 [{s.name}]({s.url}) · {s.score()}{votes} · {price}{extra}"


def show_sources(sources, answer: str) -> None:
    order = numbers(answer)
    cited = sorted((s for s in sources if s.ref in order), key=lambda s: order[s.ref])
    others = [s for s in sources if s.ref not in order]
    if cited or others:
        st.markdown('<hr class="sources-sep">', unsafe_allow_html=True)
    if cited:  # numbered like the small numbers in the answer
        st.markdown("**Quellen**\n\n" + "\n".join(f"{order[s.ref]}. {source_line(s)}"
                                                  for s in cited))
    if others:
        with st.expander("Weitere Treffer der Suche"):
            st.caption("Gefunden, aber in der Antwort nicht verwendet.")
            st.markdown("\n".join(f"- {source_line(s)}" for s in others))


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
LOGO_URI = _data_uri(LOGO_PATH, "image/png")
SWIRL_URI = _data_uri(SWIRL_PATH, "image/webp")
HERO_HTML = (
    f'<div class="hero">'
    f'<img src="{LOGO_URI}" alt="Rum-Sommelier">'
    f'<h1>Rum-Sommelier</h1>'
    f'<p>{SUBTITLE}</p>'
    f'</div>'
)
SIDEBAR_BRAND_HTML = (
    f'<div class="sidebar-brand">'
    f'<img src="{LOGO_URI}" alt="Rum-Sommelier">'
    f'<h2>Rum-Sommelier</h2>'
    f'</div>'
)
SPLASH_HTML = (
    f'<div class="splash">'
    f'<div class="splash-ring"><img src="{SWIRL_URI}" alt="Rum-Sommelier"></div>'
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
    // Overflow! Gentle shake on #stMain (not body, so position:fixed never jumps),
    // pre-rendered GPU-friendly particle sprites with delta-time physics, and modal card.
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

    // Pre-render emoji sprites once so each frame only does fast drawImage blits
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
