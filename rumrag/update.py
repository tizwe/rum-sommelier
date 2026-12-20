"""Keeps the database up to date without a new ingest. GitHub Actions runs it on two nights
every weekend (.github/workflows/update.yml).

Prices change every week, reviews and RumX's summaries now and then, and new rums appear.
Each run fetches the rum pages that were checked longest ago, new ones first, until its time
is up (rums without a current offer only every second weekend), and changes only what changed:

- price, rating and the other numbers: written into the chunks' metadata. They are not part
  of the embedded text, so the vectors stay valid.
- profile or review text: the new chunks are embedded and stored first, then the old ones
  are deleted, so a search never finds a rum without chunks.
- forum threads with new posts: fetched again and replaced the same way.

What is stored is compared with the database itself (a fingerprint of the chunk texts), so
the update needs no copy of the scraped files. A small table remembers when each page was
checked: a page that failed keeps its old time and is first in line next run, and a run that
did not finish is continued by the next one. Rums that disappear from RumX stay in the
database with their last data.
"""
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

import httpx
from llama_index.core import Settings
from llama_index.core.schema import MetadataMode
from sqlalchemy import text

from . import config
from .ingest import forum_documents, rum_documents, set_metadata
from .scrape import UA, fetch, product_urls, read_rum
from .scrape_forum import CATEGORIES, SKIP_THREADS, all_posts, thread_record, topic_ids
from .setup import engine, init_settings, vector_store

TABLE = f"data_{config.TABLE}"
CHECKS = "page_checks"  # ref ("RX43" or "F18995"), name, version (forum only), checked, sold_out
NEVER = datetime(1970, 1, 1, tzinfo=timezone.utc)
# A rum without a current offer (44 % of them, mostly sold out) has no price to change and
# rarely new reviews: it is checked every second weekend only (13 days leave a day's slack).
SOLD_OUT_EVERY = timedelta(days=13)
# A chunk's embedded text starts with the rum's name and country, so when RumX renames a rum
# (Plantation -> Planteray) all its chunks are embedded again. The rating is in there too, but
# it changes with every new rating, and a vector made with 8.1 instead of 8.2 finds the same.
EMBEDDED = ("name", "country")
# A page that lost more than half its text is suspicious: RumX rarely deletes reviews, but a
# changed page layout makes the scraper miss them. The old chunks are kept (see _replace).
SHRINK = 0.5
# Much-reviewed rums whose pages have everything the scraper reads. They are read first: if
# something is missing there, RumX changed its layout, and the run stops before it replaces
# good chunks with poorer ones (as on 2026-12-20, when only the JSON-LD data was left).
LAYOUT_CHECK = ("RX4", "RX43", "RX251")
EXPECTED = ("takeaway", "narrative", "occasion", "notes", "perfect_for", "praised", "criticised",
            "share_good", "country", "rating")
BATCH = 50  # rums per database write of new numbers and check times
FORUM_TIME = 30 * 60  # seconds the forum may take after the rums' time is up
NOT_METADATA = ("_node_content", "_node_type", "doc_id", "document_id", "ref_doc_id", "part")


def update(hours: float = 5.0, delay: float = 2.0, limit: int | None = None,
           forum: bool = True) -> None:
    updater = Updater()
    deadline = time.monotonic() + hours * 3600
    with httpx.Client(headers={"User-Agent": UA}, timeout=30, follow_redirects=True) as client:
        updater.rums(client, delay, deadline, limit)
        if forum:  # after the rums: forum links to rums without reviews need their names
            updater.forum(client, delay, deadline + FORUM_TIME)
    updater.report()


def fingerprint(texts: list[str]) -> str:
    """md5 of the sorted chunk texts, computed the same way as in SQL (see Updater._stored)."""
    return hashlib.md5("\x1f".join(sorted(texts)).encode()).hexdigest()


class Updater:
    def __init__(self) -> None:
        init_settings(with_llm=False)
        self.store = vector_store()
        self.db = engine()
        self.counts = Counter()
        self.new_metadata: dict[str, dict] = {}
        self.checked: list[dict] = []
        with self.db.begin() as conn:
            conn.execute(text(f"CREATE TABLE IF NOT EXISTS {CHECKS} (ref text PRIMARY KEY, "
                              "name text, version text, checked timestamptz)"))
            conn.execute(text(f"ALTER TABLE {CHECKS} ADD COLUMN IF NOT EXISTS sold_out boolean "
                              "NOT NULL DEFAULT false"))

    def rums(self, client: httpx.Client, delay: float, deadline: float, limit: int | None) -> None:
        urls = product_urls(client)
        if len(urls) < 5000:  # a broken sitemap must not look like "nothing to do"
            raise SystemExit(f"only {len(urls)} rums in the sitemap: did RumX change it?")
        with self.db.connect() as conn:
            rows = conn.execute(text(
                f"SELECT ref, checked, sold_out FROM {CHECKS} WHERE ref LIKE 'RX%'")).all()
        checked = {r: when for r, when, _ in rows}
        resting = {r for r, when, sold_out in rows
                   if sold_out and when > datetime.now(timezone.utc) - SOLD_OUT_EVERY}
        ref = {url: "RX" + re.search(r"/rums/(\d+)/", url).group(1) for url in urls}
        self._check_layout(client, {ref[url]: url for url in urls}, delay)
        # never checked first (False sorts before True), then the longest ago
        todo = sorted((url for url in urls if ref[url] not in resting),
                      key=lambda url: (ref[url] in checked, checked.get(ref[url], NEVER)))
        print(f"{len(urls)} rums on RumX, {sum(r not in checked for r in ref.values())} never "
              f"checked, {len(resting)} sold out and checked recently; checking the oldest first")
        for i, url in enumerate(todo[:limit], 1):
            if time.monotonic() > deadline:
                print("time is up, the next run continues here")
                break
            self._rum(client, url, ref[url])
            if i % BATCH == 0:
                self._save()
                print(f"  {i} pages: {dict(self.counts)}")
                if self.counts["failed"] > max(20, self.counts["checked"]):
                    raise SystemExit("most pages fail: RumX is down or refuses this runner")
            time.sleep(delay)
        self._save()

    def _check_layout(self, client: httpx.Client, urls: dict[str, str], delay: float) -> None:
        for ref in LAYOUT_CHECK:
            resp = fetch(client, urls[ref]) if ref in urls else None
            r = read_rum(resp.text, urls[ref]) if resp is not None and resp.status_code == 200 else None
            if not r:
                raise SystemExit(f"{ref} could not be read: RumX down, or changed?")
            missing = [k for k in EXPECTED if not r.get(k)]
            # the JSON-LD has at most 10 reviews, without their authors' experience
            if sum(bool(rv.get("author_reviews")) for rv in r["reviews"]) <= 10:
                missing.append("reviews")
            if missing:
                raise SystemExit(f"{ref}: no {', '.join(missing)} found on the page. Did RumX "
                                 "change its page layout? Nothing was changed; check scrape.py")
            time.sleep(delay)

    def _rum(self, client: httpx.Client, url: str, ref: str) -> None:
        resp = fetch(client, url)
        r = read_rum(resp.text, url) if resp is not None and resp.status_code == 200 else None
        if not r:  # no check time: first in line next run
            self.counts["failed"] += 1
            return
        self.counts["checked"] += 1
        self.checked.append({"ref": ref, "name": r["name"], "version": None,
                             "sold_out": not r.get("price_low")})
        if not r["reviews"]:  # nothing to retrieve on, so not in the database (as in ingest)
            return
        docs = rum_documents(r)
        metadata = {k: v for k, v in docs[0].metadata.items() if k != "part"}
        parts, stored = self._stored(r["rxid"])
        if not parts:
            self.counts["new rums"] += 1
        renamed = any(old.get(k) != metadata[k] for old in stored for k in EMBEDDED)
        for part in ("profile", "reviews"):
            self._replace(r["rxid"], part, [d for d in docs if d.metadata["part"] == part],
                          parts.get(part), renamed)
        if any(old.get(k) != v for old in stored for k, v in metadata.items()):
            self.new_metadata[r["rxid"]] = metadata
            self.counts["new numbers"] += 1

    def _stored(self, ref: str) -> tuple[dict, list[dict]]:
        """What the database holds for one rum or thread: fingerprint and length of each part
        (profile, reviews; None for a forum thread), and its metadata as stored in the chunks
        (once per different version, normally one). Only the fingerprints travel, not the
        texts: the hosted database counts every byte sent."""
        strip = " - ".join(f"'{key}'" for key in NOT_METADATA)
        with self.db.connect() as conn:
            parts = {part: (digest, size) for part, digest, size in conn.execute(text(f"""
                SELECT metadata_->>'part',
                       md5(string_agg(text, chr(31) ORDER BY text COLLATE "C")),
                       sum(length(text))
                FROM {TABLE} WHERE metadata_->>'ref' = :ref GROUP BY 1"""), {"ref": ref})}
            metadata = [json.loads(m) for m in conn.execute(text(f"""
                SELECT DISTINCT (metadata_::jsonb - {strip})::text
                FROM {TABLE} WHERE metadata_->>'ref' = :ref"""), {"ref": ref}).scalars()]
        return parts, metadata

    def _replace(self, ref: str, part: str | None, docs: list, stored: tuple | None,
                 force: bool = False) -> None:
        """Store the chunks of one part of a rum (or a whole forum thread) if its text changed:
        new chunks in first, then the old ones out, so there is no moment without any."""
        nodes = Settings.node_parser.get_nodes_from_documents(docs)
        texts = [n.get_content(MetadataMode.NONE) for n in nodes]
        if not nodes or (stored and stored[0] == fingerprint(texts) and not force):
            return
        if stored and sum(map(len, texts)) < SHRINK * stored[1]:
            print(f"  {ref} {part or ''}: {stored[1]} -> {sum(map(len, texts))} characters, "
                  "kept the old chunks")
            self.counts["shrunk"] += 1
            return
        vectors = Settings.embed_model.get_text_embedding_batch(
            [n.get_content(MetadataMode.EMBED) for n in nodes])
        for node, vector in zip(nodes, vectors):
            node.embedding = vector
        self.store.add(nodes)
        with self.db.begin() as conn:
            conn.execute(text(f"""
                DELETE FROM {TABLE} WHERE metadata_->>'ref' = :ref
                AND metadata_->>'part' IS NOT DISTINCT FROM :part AND NOT node_id = ANY(:keep)"""),
                {"ref": ref, "part": part, "keep": [n.node_id for n in nodes]})
        self.counts[f"new {part or 'forum'}"] += 1

    def _save(self) -> None:
        """New numbers and check times, in one transaction every BATCH rums. A run that is
        stopped in between loses at most these: their pages are checked again next time,
        and the chunks already replaced then simply match."""
        with self.db.begin() as conn:
            if self.new_metadata:
                set_metadata(conn, self.new_metadata)
            if self.checked:
                conn.execute(text(f"""
                    INSERT INTO {CHECKS} (ref, name, version, checked, sold_out)
                    VALUES (:ref, :name, :version, now(), :sold_out)
                    ON CONFLICT (ref) DO UPDATE
                    SET name = excluded.name, version = excluded.version, checked = now(),
                        sold_out = excluded.sold_out"""),
                    self.checked)
        self.new_metadata, self.checked = {}, []

    def forum(self, client: httpx.Client, delay: float, deadline: float) -> None:
        """Threads whose post count or last post changed since the last run (or that are new)."""
        with self.db.connect() as conn:
            known = dict(conn.execute(text(
                f"SELECT ref, version FROM {CHECKS} WHERE ref LIKE 'F%'")).all())
        names = experience = None
        for category in CATEGORIES:
            for t in topic_ids(client, category, delay):
                ref = f"F{t['id']}"
                version = f"{t.get('posts_count')} posts, last {t.get('last_posted_at')}"
                if t["id"] in SKIP_THREADS or known.get(ref) == version:
                    continue
                if time.monotonic() > deadline:
                    self._save()
                    return
                posts = all_posts(client, t["id"], delay)
                if not posts:
                    self.counts["failed threads"] += 1
                    continue
                if names is None:  # only needed when a thread changed
                    names, experience = self._rum_names(), self._experience()
                docs = forum_documents(thread_record(t, category, posts), names, experience)
                self._replace(ref, None, docs, self._stored(ref)[0].get(None))
                self.checked.append({"ref": ref, "name": t["title"], "version": version,
                                     "sold_out": False})
                time.sleep(delay)
        self._save()

    def _rum_names(self) -> dict[str, str]:
        """Rum id -> name, for the rum links in forum posts: the rums in the database, and
        those without reviews that a run has seen."""
        with self.db.connect() as conn:
            names = dict(conn.execute(text(f"""
                SELECT DISTINCT ON (metadata_->>'ref') metadata_->>'ref', metadata_->>'name'
                FROM {TABLE} WHERE metadata_->>'kind' = 'rum'""")).all())
            names.update(conn.execute(text(
                f"SELECT ref, name FROM {CHECKS} WHERE ref LIKE 'RX%'")).all())
        return names

    def _experience(self) -> dict[str, int]:
        """Forum username -> rums rated, read from the review heads in the database
        ("Review by @h2d (8.0/10, reviewer has rated 334 rums)", see ingest.review_head)."""
        with self.db.connect() as conn:
            return dict(conn.execute(text(rf"""
                SELECT m[1], max(m[2]::int)
                FROM {TABLE}, regexp_matches(text,
                    'Review by @(\S+) \([^)]*reviewer has rated (\d+) rums', 'g') AS m
                WHERE metadata_->>'kind' = 'rum' AND metadata_->>'part' = 'reviews'
                GROUP BY 1""")).all())

    def report(self) -> None:
        """Ends with an error (a red run in GitHub, which sends an e-mail) when something
        looks wrong, instead of quietly keeping old data for weeks."""
        c = self.counts
        print(f"done: {dict(c)}")
        if c["failed"] > max(20, 0.1 * (c["checked"] + c["failed"])):
            raise SystemExit(f"{c['failed']} pages could not be read: RumX down, or changed?")
        if c["shrunk"] > max(10, 0.02 * c["checked"]):
            raise SystemExit("many pages lost more than half their text: did RumX change its "
                             "page layout? The old chunks were kept; check scrape.py")
