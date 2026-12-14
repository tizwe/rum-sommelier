"""Polite scraper for two RumX community forum categories (Discourse JSON API).

Buying advice and country discussions are exactly the kind of questions a rum sommelier
gets asked, written by people who have tasted the bottles. robots.txt allows /c/ and /t/.
Like the rum data, the result stays local in data/ (posts belong to their authors).
"""
import html
import json
import re
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from .scrape import UA, fetch

BASE = "https://community.rumx.com"
CATEGORIES = ["buying-advice-and-recommendations/38", "rum-countries/14"]
# News and deal threads rather than advice; their prices and offers are long outdated.
SKIP_THREADS = {
    227,    # Rare rums radar: 7,000+ posts of release news and chatter
    498,    # Rum deals & discounts: 2,300 posts of shop offers
    23488,  # Hot New Arrivals on RumX: lists of new bottles
    34109,  # RumX Auktions-Radar: auction alerts
}
OUT = Path("data/forum.jsonl")


RUM_LINK = re.compile(r"rumx\.com/\w\w/rums/(\d+)/")


def clean(cooked: str) -> str:
    """Discourse HTML -> plain text that keeps what matters for retrieval.

    - quotes are dropped (the quoted post is in the thread anyway)
    - images are dropped (otherwise "image_cropper_123 1502x2000 410 KB" ends up in the text)
    - links to RumX rums become [[RX123]] markers, resolved to rum names at ingest
    - link previews (oneboxes) to shops etc. are reduced to their title
    """
    soup = BeautifulSoup(cooked, "html.parser")
    for el in soup.select("aside.quote, div.lightbox-wrapper, img"):
        el.decompose()
    for box in soup.select("aside.onebox"):
        link = box.find("a", href=RUM_LINK)
        if link:
            box.replace_with(f" [[RX{RUM_LINK.search(link['href']).group(1)}]] ")
        else:
            title = box.find(["h3", "h4"]) or box.find("a")
            box.replace_with(f" [Link: {title.get_text(' ', strip=True)}] " if title else " ")
    for a in soup.find_all("a", href=RUM_LINK):
        marker = f"[[RX{RUM_LINK.search(a['href']).group(1)}]]"
        text = a.get_text(" ", strip=True)
        a.replace_with(marker if not text or "rumx.com" in text else f"{text} {marker}")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "li", "div", "h1", "h2", "h3", "h4", "blockquote"]):
        block.insert_after("\n")
    text = re.sub(r"[ \t]+", " ", soup.get_text())
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", html.unescape(text)).strip()


def topic_ids(client: httpx.Client, category: str, delay: float) -> list[dict]:
    topics, url = [], f"{BASE}/c/{category}.json"
    while url:
        resp = fetch(client, url)
        if resp is None or resp.status_code != 200:
            print(f"could not list {url}, skipping the rest of this category")
            break
        data = resp.json()["topic_list"]
        topics += [t for t in data["topics"] if not t["title"].startswith("About the ")]
        more = data.get("more_topics_url")
        url = f"{BASE}{more.replace('?', '.json?', 1)}" if more else None
        time.sleep(delay)
    return topics


def all_posts(client: httpx.Client, topic_id: int, delay: float) -> list[dict]:
    """/t/{id}.json only contains the first 20 posts; fetch the rest of the stream in batches."""
    resp = fetch(client, f"{BASE}/t/{topic_id}.json")
    if resp is None or resp.status_code != 200:
        return []
    data = resp.json()
    posts = data["post_stream"]["posts"]
    loaded = {p["id"] for p in posts}
    missing = [i for i in data["post_stream"]["stream"] if i not in loaded]
    for start in range(0, len(missing), 20):
        time.sleep(delay)
        batch = missing[start:start + 20]
        query = "&".join(f"post_ids[]={i}" for i in batch)
        more = fetch(client, f"{BASE}/t/{topic_id}/posts.json?{query}")
        if more is not None and more.status_code == 200:
            posts += more.json()["post_stream"]["posts"]
    return sorted(posts, key=lambda p: p["post_number"])


def format_posts(posts: list[dict]) -> list[str]:
    """Discourse threads are flat; a reply only points back via reply_to_post_number.
    Prefix each reply with the start of the post it answers, so a chunk that contains
    "Do! it is excellent!" still says what "it" is."""
    texts = {p["post_number"]: clean(p["cooked"]) for p in posts if p.get("cooked")}
    out = []
    for p in posts:
        n = p["post_number"]
        if n not in texts:
            continue
        head = f"#{n}"
        parent = p.get("reply_to_post_number")
        if parent in texts:
            excerpt = " ".join(texts[parent].split())[:100]
            head += f' (reply to #{parent}: "{excerpt}")'
        out.append(f"{head} @{p.get('username', '?')}: {texts[n]}")
    return out


def thread_record(topic: dict, category: str, posts: list[dict]) -> dict:
    """One thread -> one record (a line of data/forum.jsonl)."""
    rxids = sorted(set(RUM_LINK.findall(" ".join(p.get("cooked") or "" for p in posts))))
    return {
        "id": topic["id"],
        "title": topic["title"],
        "category": category.split("/")[0],
        "url": f"{BASE}/t/{topic['slug']}/{topic['id']}",
        "rxids": [f"RX{i}" for i in rxids],
        "posts": format_posts(posts),
    }


def scrape_forum(delay: float = 1.5) -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = {json.loads(line)["id"] for line in OUT.open()} if OUT.exists() else set()
    with httpx.Client(headers={"User-Agent": UA}, timeout=30) as client, OUT.open("a") as f:
        for cat in CATEGORIES:
            topics = [t for t in topic_ids(client, cat, delay)
                      if t["id"] not in done and t["id"] not in SKIP_THREADS]
            print(f"{cat}: {len(topics)} topics to fetch")
            for t in topics:
                posts = all_posts(client, t["id"], delay)
                if not posts:
                    continue  # failed; not written, so the next run retries it
                f.write(json.dumps(thread_record(t, cat, posts), ensure_ascii=False) + "\n")
                f.flush()
                time.sleep(delay)
