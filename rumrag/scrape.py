"""Polite scraper for RumX product pages.

Reads the public sitemap, fetches product pages one by one (default: 1 request / 1.5 s)
and keeps the Schema.org JSON-LD `Product` block (facts, rating, price) plus the parts
only the visible page has: all written reviews, origin, RumX's taste summary.
robots.txt allows /rums/ pages and declares `ai-input=yes`.

The scraped data stays local (data/ is git-ignored): reviews belong to their authors.
"""
import json
import random
import re
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

SITEMAP = "https://rumx.com/en/sitemap-rums.xml"
UA = "rum-rag/0.1 (non-commercial hobby project; polite crawler: one request at a time, with pauses)"
OUT = Path("data/rums.jsonl")
# the page shortens the serving styles that RumX's filters (and our chunks) name in full
SERVE = {"Neat": "Sipping neat", "Cocktails": "Cocktails & mixing"}


def product_urls(client: httpx.Client) -> list[str]:
    xml = client.get(SITEMAP).text
    urls = re.findall(r"<loc>(https://rumx\.com/en/rums/\d+/[^<]+)</loc>", xml)
    return list(dict.fromkeys(urls))  # drop duplicate entries, keep order


def extract_product(html: str) -> dict | None:
    for block in re.findall(r'<script[^>]*type=["\']?application/ld\+json["\']?[^>]*>(.*?)</script>', html, re.S):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        for node in data.get("@graph", [data]):
            if node.get("@type") == "Product":
                return node
    return None


def extract_reviews(html: str) -> list[dict]:
    """All written reviews rendered on the page (<article class="pdp-report">, RumX's layout
    since December 2026; the critics' cards share that class and are left out).

    The JSON-LD block only carries the 10 newest reviews, some cut off with "…";
    the HTML has every review with text, in full.
    """
    soup = BeautifulSoup(html, "html.parser")
    reviews = []
    for card in soup.select("article.pdp-report:not(.pdp-critic)"):
        body = card.select_one(".pdp-report__text")
        if not body or not body.get_text(strip=True):
            continue
        rating = card.get("data-rx-rating")  # e.g. "80" = 8.0/10
        # author experience: "180 rums rated" under the name; forum username in the profile link
        who = card.select_one(".pdp-report__who")
        link = who.select_one('a[href*="/u/"]') if who else None
        user = re.search(r"/u/([^/]+)", link["href"]).group(1) if link else None
        about = who.get_text(" ") if who else ""
        count = re.search(r"([\d,.]+)\s+rums?\s+rated", about)
        foot = card.select_one(".pdp-report__foot")
        likes = re.search(r"([\d,.]+)\s+found this helpful", foot.get_text(" ")) if foot else None
        reviews.append({
            "text": body.get_text(" ", strip=True),
            "rating": int(rating) / 10 if rating and rating.isdigit() else None,
            "date": card.get("data-rx-date"),
            "likes": int(re.sub(r"[,.]", "", likes.group(1))) if likes else 0,
            "author": user,
            "author_reviews": int(re.sub(r"[,.]", "", count.group(1))) if count else None,
            "top_voice": "Top voice" in about,
        })
    return reviews


def extract_page_info(html: str) -> dict:
    """Things only the visible page has (none of this is in the JSON-LD block):

    - origin tiles + spec sheet: distillery / bottler, all styles ("Aged rum, Unsweetened")
    - RumX's taste summary: one-line takeaway, short narrative, style & occasion
    - most mentioned notes, "Perfect for ...", pros/cons summarised from all tasting notes
    - share of ratings that are "Good" or better
    Rums with only a few reviews have no summary; those fields stay None.
    """
    soup = BeautifulSoup(html, "html.parser")
    text = lambda el: el.get_text(" ", strip=True) if el else None  # noqa: E731
    info: dict = {"origin": {}, "specs": {}}

    for tile in soup.select(".rx-guide-tile"):
        k, v = tile.select_one(".rx-guide-tile__kicker"), tile.select_one(".rx-guide-tile__name")
        if k and v:
            info["origin"].setdefault(text(k), text(v))
    for spec in soup.select("#specs .pdp-spec"):
        label, value = spec.find("b"), spec.find("span")
        if not (label and value):
            continue
        small = value.find("small")  # distillery stats line ("over 620 rums on RumX ...")
        if small:
            small.decompose()
        links = [text(a) for a in value.find_all("a")]
        info["specs"][text(label)] = ", ".join(links) if len(links) > 1 else text(value)
    for role in ("Distillery", "Bottler", "Brand"):  # bottler is often only in the spec sheet
        if role in info["specs"]:
            info["origin"].setdefault(role, info["specs"][role])

    info["takeaway"] = text(soup.select_one(".pdp-taste__takeaway"))
    info["narrative"] = text(soup.select_one(".pdp-taste__narrative"))
    if (info["narrative"] or "").startswith("First impression from"):
        info["narrative"] = None  # a filler for rums without a summary: only lists the aromas
    facts = {text(div.find("dt")): div.find_all("a") for div in soup.select(".pdp-taste__facts > div")}
    occasion = [SERVE.get(text(a), text(a)) for key in ("Style", "Serve") for a in facts.get(key, [])]
    info["occasion"] = ", ".join(occasion) or None
    # inside a <template>: select() does not look in there and get_text() skips its text
    notes = soup.find(class_="pdp-taste-view__notes")
    notes = "".join(map(str, notes.contents)) if notes else ""
    info["notes"] = [n.strip() for n in notes.split(",") if n.strip()]
    lead = text(soup.select_one(".pdp-glance__lead")) or ""
    info["perfect_for"] = (lead.removeprefix("Perfect for").strip()
                           if lead.startswith("Perfect for") else None)
    for group in soup.select(".pdp-glance__say > div"):
        head = text(group.find("p"))
        if head in ("Praised", "Criticised"):
            info[head.lower()] = " · ".join(text(li) for li in group.find_all("li"))
    # "90% good or better" is only shown when it is flattering: otherwise add up the bars
    good = re.search(r"(\d+)% good or better", text(soup.select_one(".pdp-reviews__counts")) or "")
    bars = [float(m.group(1)) for button in soup.select(".pdp-reviews__bars button")
            if int((button.get("data-rx-range") or "0").split("-")[0]) >= 70
            and (m := re.search(r"width:\s*([\d.]+)%", str(button)))]
    info["share_good"] = int(good.group(1)) if good else round(sum(bars)) if bars else None
    return info


def simplify(p: dict) -> dict:
    """Keep the fields the RAG needs, drop offers/shipping noise."""
    props = {a["name"]: a.get("value") for a in p.get("additionalProperty", [])}
    rating = p.get("aggregateRating") or {}
    offers = p.get("offers") or {}
    return {
        "rxid": p.get("sku") or p.get("productID"),
        "name": p.get("name"),
        "url": p.get("url"),
        "country": (p.get("countryOfOrigin") or {}).get("name"),
        "distillery": (p.get("manufacturer") or {}).get("name"),
        "brand": (p.get("brand") or {}).get("name"),
        "rating": float(rating["ratingValue"]) if rating.get("ratingValue") else None,
        "rating_count": rating.get("ratingCount"),
        "price_low": float(offers["lowPrice"]) if offers.get("lowPrice") else None,
        "props": props,
        "audience": (p.get("audience") or {}).get("audienceType"),   # "Novice", "Explorer", ...
        "awards": [a] if isinstance(a := p.get("award") or [], str) else a,
        "critics": [  # expert scores (no text in the markup)
            {"name": (c.get("author") or {}).get("name"),
             "rating": (c.get("reviewRating") or {}).get("ratingValue")}
            for c in p.get("subjectOf", []) if c.get("@type") == "CriticReview"
        ],
        "reviews": [
            {
                "text": r.get("reviewBody", ""),
                "rating": float((r.get("reviewRating") or {}).get("ratingValue") or 0) or None,
                "date": r.get("datePublished"),
            }
            for r in p.get("review", [])
            if r.get("reviewBody")
        ],
    }


def merge_reviews(html_reviews: list[dict], ld_reviews: list[dict]) -> list[dict]:
    """The page shows a selection of reviews in full and with author info; JSON-LD has the
    10 newest (some cut off with "…"). For popular rums the page has far more, for rums with
    few reviews JSON-LD can have more (e.g. 2 on the page, 5 in JSON-LD). Keep all page
    reviews and add the JSON-LD ones the page does not show (matched by date + rating)."""
    shown = {(rv["date"], rv["rating"]) for rv in html_reviews}
    return html_reviews + [rv for rv in ld_reviews if (rv["date"], rv["rating"]) not in shown]


def read_rum(html: str, url: str) -> dict | None:
    """One product page -> one rum record (a line of data/rums.jsonl); None if the page has
    no product data."""
    p = extract_product(html)
    if not p:
        return None
    rum = simplify(p)
    rum["url"] = url
    rum.update(extract_page_info(html))
    rum["distillery"] = rum["distillery"] or rum["origin"].get("Distillery")
    rum["reviews"] = merge_reviews(extract_reviews(html), rum["reviews"])
    return rum


def fetch(client: httpx.Client, url: str, tries: int = 5) -> httpx.Response | None:
    """GET with retries, so one network hiccup does not kill a 4-hour overnight run.
    Backs off on errors and on 429/5xx; gives up on a URL after `tries` attempts."""
    for attempt in range(tries):
        try:
            resp = client.get(url)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = int(resp.headers.get("Retry-After", 0)) or 30 * 2 ** attempt
                print(f"  {resp.status_code} on {url}, waiting {wait}s")
                time.sleep(wait)
                continue
            return resp
        except httpx.HTTPError as e:
            wait = 30 * 2 ** attempt
            print(f"  {type(e).__name__} on {url}, retry in {wait}s")
            time.sleep(wait)
    print(f"  giving up on {url}")
    return None


def scrape(limit: int = 600, delay: float = 1.5, seed: int = 42, part: int = 0, parts: int = 1) -> None:
    """parts > 1 splits the work between that many processes, e.g. --parts 2 --part 0 and
    --parts 2 --part 1 in two terminals. The split goes by RumX id, so a restarted process
    keeps its share. Each process writes its own file (data/rums.0.jsonl, ...); merge them
    afterwards with cat."""
    out = OUT if parts == 1 else OUT.with_suffix(f".{part}.jsonl")
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["url"] for line in out.open()}

    with httpx.Client(headers={"User-Agent": UA}, timeout=30, follow_redirects=True) as client:
        urls = product_urls(client)  # if this fails, nothing has been written yet: just rerun
        random.Random(seed).shuffle(urls)  # a random sample, not just the newest bottles
        mine = [u for u in urls if int(re.search(r"/rums/(\d+)/", u).group(1)) % parts == part]
        todo = [u for u in mine if u not in done][: max(0, limit - len(done))]
        print(f"{len(urls)} rums in sitemap, {len(mine)} in this part, {len(done)} cached, "
              f"fetching {len(todo)} into {out}")

        with out.open("a") as f:
            for i, url in enumerate(todo, 1):
                resp = fetch(client, url)
                if resp is not None and resp.status_code == 200 and (rum := read_rum(resp.text, url)):
                    f.write(json.dumps(rum, ensure_ascii=False) + "\n")
                    f.flush()
                if i % 25 == 0:
                    print(f"  {i}/{len(todo)}")
                time.sleep(delay)
