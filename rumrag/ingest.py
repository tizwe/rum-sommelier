"""Scraped rums -> LlamaIndex Documents -> chunks + embeddings in pgvector."""
import json
import re
from pathlib import Path

from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode
from llama_index.core.utils import get_tokenizer

from . import config
from .scrape_forum import SKIP_THREADS
from .setup import init_settings, vector_store

RX_MARKER = re.compile(r"\[\[(RX\d+)\]\]")


def review_head(rv: dict) -> str:
    """'Review by @h2d (8.0/10, reviewer has rated 334 rums, top voice)': who wrote it, and
    whether a newcomer or an expert. Without a name (the page did not show one) it stays
    anonymous, so the LLM cannot attach the text to somebody else."""
    parts = [f"{rv['rating']}/10"]
    if rv.get("author_reviews"):
        parts.append(f"reviewer has rated {rv['author_reviews']} rums")
    if rv.get("top_voice"):
        parts.append("top voice")
    who = f"Review by @{rv['author']}" if rv.get("author") else "Anonymous review"
    return f"{who} ({', '.join(parts)})"


POST_HEAD = re.compile(r'^(#\d+(?: \(reply to #\d+: ".*?"\))?) @([^\s:]+): ', re.S)


def author_counts(rums: dict) -> dict[str, int]:
    """Forum username -> number of rums rated, learned from the review cards."""
    counts = {}
    for r in rums.values():
        for rv in r["reviews"]:
            if rv.get("author") and rv.get("author_reviews"):
                counts[rv["author"]] = max(counts.get(rv["author"], 0), rv["author_reviews"])
    return counts


def abv(text: str | None) -> float:
    """"44,4%" -> 44.4; 0 if the page names no alcohol content."""
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*%", text or "")
    return float(m.group(1).replace(",", ".")) if m else 0.0


def age(text: str | None) -> float:
    """"12 years" -> 12, "8 years 6mo" -> 8.5, "18mo" -> 1.5, "5 years - 8 years" -> 5 (the
    youngest part counts); 0 if unknown, unaged or only "<2 years"."""
    if not text or text.lstrip().startswith("<"):
        return 0.0
    m = re.match(r"\s*(?:(\d+(?:[.,]\d+)?)\s*years?)?\s*(?:(\d+)\s*mo)?", text)
    years, months = (m.group(1) or "0").replace(",", "."), m.group(2) or "0"
    return round(float(years) + int(months) / 12, 1)


# RumX "Base Material" -> the words a question uses ("Zuckerrohrsaft", "agricole" -> cane juice)
MATERIALS = {"Molasses": "molasses", "Sugar cane juice": "cane juice",
             "Sugar cane honey": "cane honey", "Molasses and sugar cane juice": "mixed",
             "Sugar beet": "sugar beet"}


def split(reviews: list[dict]) -> dict:
    """Average rating from experts and from beginners (see config.EXPERT) for one rum, with
    how many reviews each, so experts' and beginners' favourites can be ranked."""
    experts = [rv["rating"] for rv in reviews
               if rv.get("rating") and (rv.get("author_reviews") or 0) >= config.EXPERT]
    beginners = [rv["rating"] for rv in reviews
                 if rv.get("rating") and 0 < (rv.get("author_reviews") or 0) < config.BEGINNER]
    return {"experts": round(sum(experts) / len(experts), 2) if experts else 0,
            "experts_n": len(experts),
            "beginners": round(sum(beginners) / len(beginners), 2) if beginners else 0,
            "beginners_n": len(beginners)}


def numbers(r: dict) -> dict:
    """The metadata the sommelier filters and sorts by (none of it is embedded: embeddings
    cannot compare numbers). 0 / "" = unknown."""
    p = r.get("props") or {}
    style = {s.strip() for s in ((r.get("specs") or {}).get("Style")
                                 or (r.get("origin") or {}).get("Style") or "").split(",")}
    return {"abv": abv(p.get("Alcohol Content")),
            "age": age(p.get("Age Statement")),
            "ratings": int(r.get("rating_count") or 0),  # how many members rated it
            "material": MATERIALS.get(p.get("Base Material"), ""),
            # RumX tags 46 % of rums "Unsweetened" and only 2 % "Sweetened": no tag means
            # unknown, not sweetened
            "sugar": ("unsweetened" if "Unsweetened" in style
                      else "sweetened" if "Sweetened" in style else ""),
            # EU law: over 20 g/l sugar or added flavour is no longer rum but a "spirit drink
            # on a rum base" (Stroh, Don Papa); 1 = yes, 0 = rum or unknown
            "spirit_drink": int(p.get("EU spirit-drinks classification")
                                == "Spirit drink on a rum base"),
            "spiced": int("Spiced rum" in style),
            "distillery": r.get("distillery") or "",  # to count tasting notes by distillery
            # RumX's AI-written list of weak points. The answer model gets to read it (see
            # sommelier._context), but it is not embedded: only rums with many reviews have
            # one, and a search over such texts favours them
            "criticised": r.get("criticised") or "",
            **split(r.get("reviews") or [])}


SPLIT = ["experts", "experts_n", "beginners", "beginners_n"]
NUMBERS = ["abv", "age", "ratings", "material", "sugar", "spirit_drink", "spiced",
           "distillery", "criticised", *SPLIT]
# the context heading puts these in words (see sommelier._context)
HIDDEN_FROM_LLM = ["age", "ratings", "material", "sugar", "spirit_drink", "spiced",
                   "distillery", "criticised", *SPLIT]


NOTES_HEAD = "RumX summary of all members' tasting notes (written by RumX):"


def rum_documents(r: dict) -> list[Document]:
    """Two documents per rum, so the sommelier can fetch review evidence separately:

    - profile: facts, ratings, awards, plus the notes members mention most (counted by RumX).
      RumX's AI-written summaries ("Perfect for ...", pros) stay out: only rums with many
      reviews have them, so the search preferred those
    - reviews: the individual member reviews
    """
    p, specs, origin = r["props"], r.get("specs", {}), r.get("origin", {})
    made_by = [f"{k.lower()} {v}" for k, v in origin.items() if k in ("Distillery", "Bottler", "Brand")]
    if not made_by and r.get("distillery"):
        made_by = [f"distillery {r['distillery']}"]
    lines = [f"{r['name']} from {r.get('country') or 'unknown origin'}"
             + (", " + ", ".join(made_by) if made_by else "") + "."]
    facts = {
        "Style": specs.get("Style") or origin.get("Style"),
        "Style & occasion": r.get("occasion"),
        "Suitable for": r.get("audience"),  # RumX audience level: Novice, Explorer, ...
        **{k: p.get(k) for k in ("Age Statement", "Alcohol Content", "Base Material",
                                 "Distillation Method", "Aroma Profile", "Taste Profile",
                                 "Finish Profile", "Single Cask", "Limited Edition",
                                 "EU spirit-drinks classification", "Country Ranking",
                                 "Distillery Ranking")},
        "Complexity": f"{p['Complexity Level']}/5" if p.get("Complexity Level") else None,
    }
    lines += [f"{k}: {v}" for k, v in facts.items() if v not in (None, "", [])]
    if r.get("rating") is not None:
        rating = f"Community rating: {r['rating']}/10 from {r.get('rating_count')} ratings"
        if r.get("share_good"):
            rating += f", {r['share_good']}% rate it good or better"
        lines.append(rating + ".")
    else:  # reviewed, but RumX shows no overall rating yet
        lines.append("No community rating yet.")
    if r.get("awards"):
        lines.append("Awards: " + "; ".join(r["awards"]))
    if r.get("critics"):
        lines.append("Expert scores: " + "; ".join(f"{c['name']} {c['rating']}/10"
                                                    for c in r["critics"] if c.get("rating")))
    if r.get("notes"):  # only rums with enough tasting notes have them
        lines += ["", NOTES_HEAD, "Most mentioned notes: " + ", ".join(r["notes"])]

    meta = {
        "kind": "rum",
        "ref": r["rxid"],
        "name": r["name"],
        "url": r["url"],
        "country": r.get("country") or "",
        "rating": r.get("rating") or 0.0,
        "price_eur": r.get("price_low") or 0.0,
        **numbers(r),
    }
    # The name stays in the embedded text, the URL is only for citations.
    hidden = dict(excluded_embed_metadata_keys=["url", "ref", "kind", "price_eur", "part", *NUMBERS],
                  excluded_llm_metadata_keys=["url", *HIDDEN_FROM_LLM])
    profile = Document(text="\n".join(lines), doc_id=r["rxid"],
                       metadata={**meta, "part": "profile"}, **hidden)
    reviews = [(review_head(rv), rv["text"]) for rv in r["reviews"]]
    review_meta = dict(metadata={**meta, "part": "reviews"}, **hidden)
    return [profile] + [
        Document(text=text, doc_id=f"{r['rxid']}-reviews-{i}", **review_meta)
        for i, text in enumerate(pack(reviews, room(Document(text="", **review_meta))))]


def room(doc: Document) -> int:
    """Tokens left for text in one chunk of this document, after the metadata that LlamaIndex
    puts in front of every chunk (counted the way its splitter counts)."""
    tokens = get_tokenizer()
    meta = max(len(tokens(doc.get_metadata_str(mode))) for mode in (MetadataMode.EMBED, MetadataMode.LLM))
    return Settings.chunk_size - meta - 10  # a little slack for the separator


def pack(items: list[tuple[str, str]], budget: int, sep: str = "\n\n") -> list[str]:
    """Whole reviews (or forum posts) into chunks of at most `budget` tokens.

    Cut at fixed sizes, three of four chunks would start in the middle of a review: the
    head with author, rating and experience stays in the chunk before, so the LLM sees
    opinions without knowing whose. Here every chunk starts with a head, and a
    review too long for one chunk is split with its head repeated in each part.
    items: (head, text) pairs; an empty head means the text stands alone."""
    tokens = get_tokenizer()
    size = lambda s: len(tokens(s))  # noqa: E731
    chunks, current, used = [], [], 0
    for head, body in items:
        whole = f"{head}: {body}" if head else body
        if size(whole) <= budget:
            parts = [whole]
        else:
            splitter = SentenceSplitter(chunk_size=max(budget - size(head) - 10, 50), chunk_overlap=0)
            parts = [f"{head}{' (continued)' if i else ''}: {p}" if head else p
                     for i, p in enumerate(splitter.split_text(body))]
        for part in parts:
            n = size(part) + size(sep)
            if current and used + n > budget:
                chunks.append(sep.join(current))
                current, used = [], 0
            current.append(part)
            used += n
    if current:
        chunks.append(sep.join(current))
    return chunks


def forum_documents(t: dict, rum_names: dict[str, str], experience: dict[str, int]) -> list[Document]:
    """A forum thread as documents of whole posts (see pack), each with title and question."""
    def resolve(m: re.Match) -> str:  # [[RX123]] -> [Smith & Cross, RX123]
        name = rum_names.get(m.group(1))
        return f"[{name}, {m.group(1)}]" if name else f"[{m.group(1)}]"

    def head(m: re.Match) -> str:  # "#3 @h2d" -> "#3 @h2d (has rated 334 rums)"
        n = experience.get(m.group(2))
        return f"{m.group(1)} @{m.group(2)}{f' (has rated {n} rums)' if n else ''}"

    posts = []
    for p in t["posts"]:
        p = RX_MARKER.sub(resolve, p)
        m = POST_HEAD.match(p)
        posts.append((head(m), p[m.end():]) if m else ("", p))
    question = posts[0][1][:300] if posts else ""
    settings = dict(
        # name + question are prepended to every chunk, so each reply keeps its context
        metadata={"kind": "forum", "ref": f"F{t['id']}", "name": t["title"], "question": question,
                  "url": t["url"], "mentions": ", ".join(t["rxids"])},
        # mentions (all linked rums, up to hundreds) stays in the database for SQL, but is
        # not prepended to every chunk: it would not fit into the chunk size
        excluded_embed_metadata_keys=["url", "ref", "kind", "mentions"],
        excluded_llm_metadata_keys=["url", "mentions"],
    )
    return [Document(text=text, doc_id=f"F{t['id']}-{i}", **settings)
            for i, text in enumerate(pack(posts, room(Document(text="", **settings)),
                                          sep="\n\n---\n\n"))]


def ingest() -> None:
    init_settings(with_llm=False)
    rums = {}
    for line in open(config.DATA):
        r = json.loads(line)
        rums[r["rxid"]] = r  # dedupe by RumX ID
    # a rum without a single written review has nothing to retrieve on
    reviewed = [r for r in rums.values() if r["reviews"]]
    docs = [d for r in reviewed for d in rum_documents(r)]
    forum = []
    if Path(config.FORUM).exists():
        names = {r["rxid"]: r["name"] for r in rums.values()}  # forum links may point to any rum
        threads = [json.loads(line) for line in open(config.FORUM)]
        experience = author_counts(rums)
        forum = [d for t in threads if t["id"] not in SKIP_THREADS
                 for d in forum_documents(t, names, experience)]
    store = vector_store()
    store.clear()
    ctx = StorageContext.from_defaults(vector_store=store)
    VectorStoreIndex.from_documents(docs + forum, storage_context=ctx, show_progress=True)
    print(f"indexed {len(reviewed)} rums and {len({d.metadata['ref'] for d in forum})} forum threads")


def backfill() -> None:
    """Add the numbers (alcohol content, age, number of ratings, base material, sugar, spirit
    drink, spiced, experts' and beginners' averages; see numbers()) to an existing database, from data/rums.jsonl. They are
    not part of the embedded text, so the vectors stay valid and no new ingest (with hours
    of embedding) is needed. Running it again changes nothing."""
    from .setup import engine
    rows = {}
    for line in open(config.DATA):
        r = json.loads(line)
        rows[r["rxid"]] = numbers(r)
    with engine().begin() as conn:  # one transaction: all rows or none
        changed = set_metadata(conn, rows)
    print(f"{', '.join(NUMBERS)} added to {changed} chunks")


def set_metadata(conn, rows: dict[str, dict]) -> int:
    """Write metadata values (rum id -> {key: value}) into all chunks of these rums, without
    touching their text or vectors. Returns the number of chunks changed.
    LlamaIndex keeps the metadata twice per chunk: as columns of the JSON (for filters) and
    inside the stored node "_node_content" (what it rebuilds the node from), so both get them,
    and the numbers are kept out of the embedded and the LLM text there too."""
    from sqlalchemy import text
    table = f"data_{config.TABLE}"
    update = text(f"""
        WITH n AS (
            SELECT d.id, b.meta::jsonb AS meta, (d.metadata_->>'_node_content')::jsonb AS node
            FROM {table} d JOIN new_metadata b ON d.metadata_->>'ref' = b.ref
            WHERE d.metadata_->>'kind' = 'rum')
        UPDATE {table} d
        SET metadata_ = (
            d.metadata_::jsonb || n.meta || jsonb_build_object(
                '_node_content', jsonb_set(
                    jsonb_set(
                        jsonb_set(n.node, '{{metadata}}', (n.node->'metadata') || n.meta),
                        '{{excluded_embed_metadata_keys}}',
                        (SELECT jsonb_agg(DISTINCT k) FROM jsonb_array_elements_text(
                            (n.node->'excluded_embed_metadata_keys') || CAST(:embed AS jsonb)) k)),
                    '{{excluded_llm_metadata_keys}}',
                    (SELECT jsonb_agg(DISTINCT k) FROM jsonb_array_elements_text(
                        (n.node->'excluded_llm_metadata_keys') || CAST(:llm AS jsonb)) k))::text)
        )::json
        FROM n
        WHERE d.id = n.id""")
    conn.execute(text("CREATE TEMP TABLE new_metadata (ref text PRIMARY KEY, meta text)"))
    conn.execute(text("INSERT INTO new_metadata VALUES (:ref, :meta)"),
                 [{"ref": ref, "meta": json.dumps(meta)} for ref, meta in rows.items()])
    changed = conn.execute(update, {"embed": json.dumps(NUMBERS),
                                    "llm": json.dumps(HIDDEN_FROM_LLM)}).rowcount
    conn.execute(text("DROP TABLE new_metadata"))
    return changed
