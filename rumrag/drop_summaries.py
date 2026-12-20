"""One-off: takes RumX's AI-written summaries out of the profiles of an existing database,
so they read as ingest.rum_documents writes them now. What members criticise moves into the
metadata. Works on the stored texts (no RumX page is fetched) and embeds only the profiles
that change. Can be stopped and started again: it picks up the profiles still to do.

The nightly update alone would need about two weeks for this, and its guard against lost
text (update.SHRINK) would keep the old profile of rums with few other facts."""
import json
import os
import re
import time

from llama_index.core import Document, Settings
from llama_index.core.schema import MetadataMode
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from . import config
from .ingest import HIDDEN_FROM_LLM, NOTES_HEAD, NUMBERS
from .setup import engine, init_settings, vector_store

WRITTEN = re.compile(r"^(?:In short|Perfect for|Members praise|Members criticise): .*\n?", re.M)
CRITICISED = re.compile(r"^Members criticise: (.*)$", re.M)
FIELD = re.compile(  # how a line of a profile starts (see ingest.rum_documents)
    r"(?:Style|Style & occasion|Suitable for|Age Statement|Alcohol Content|Base Material|"
    r"Distillation Method|(?:Aroma|Taste|Finish) Profile|Single Cask|Limited Edition|"
    r"EU spirit-drinks classification|(?:Country|Distillery) Ranking|Complexity|"
    r"Community rating|Awards|Expert scores|In short|Perfect for|Most mentioned notes|"
    r"Members praise|Members criticise): |No community rating yet|RumX summary of all")
BATCH = 50  # rums
TRIES = 6   # per batch: a home connection to the hosted database drops now and then


def strip(profile: str) -> tuple[str, str]:
    """The profile without the AI-written lines, and what members criticise."""
    found = CRITICISED.search(profile)
    rest = WRITTEN.sub("", profile).rstrip()
    return rest.removesuffix(NOTES_HEAD).rstrip(), found.group(1).strip() if found else ""


def join(chunks: list[dict]) -> str:
    """The whole text again from its overlapping chunks (stored nodes), by their positions."""
    whole = ""
    for c in sorted(chunks, key=lambda c: c["start_char_idx"] or 0):
        start = c["start_char_idx"] or 0
        # the splitter drops the space or line break between two chunks: a new field starts a
        # new line, anything else continues a sentence (of a summary, which has to go whole)
        whole = whole.ljust(start, "\n" if FIELD.match(c["text"]) else " ")
        whole = whole[:start] + c["text"] + whole[start + len(c["text"]):]
    return whole


def drop_summaries(neon: bool = False) -> None:
    if neon:
        from sqlalchemy.engine import make_url
        if not os.getenv("NEON_URL"):
            raise SystemExit("NEON_URL is missing in .env")
        url = make_url(os.environ["NEON_URL"])
        os.environ["PGSSLMODE"] = "require"
        config.PG.update(host=url.host, port=str(url.port or 5432), database=url.database,
                         user=url.username, password=url.password)
    init_settings(with_llm=False)
    store, db, table = vector_store(), engine(), f"data_{config.TABLE}"
    with db.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT metadata_->>'ref', node_id, text, metadata_->>'_node_content' FROM {table}
            WHERE metadata_->>'part' = 'profile' AND metadata_->>'ref' IN (
                SELECT metadata_->>'ref' FROM {table} WHERE metadata_->>'part' = 'profile'
                AND text ~ '(^|\\n)(In short|Perfect for|Members praise|Members criticise): ')
            """)).all()
    stored: dict[str, list[dict]] = {}
    for ref, node_id, body, node in rows:
        stored.setdefault(ref, []).append({**json.loads(node), "id": node_id, "text": body})
    print(f"{config.PG['host'].split('.')[0]}: {len(stored)} profiles to change", flush=True)
    refs = sorted(stored)
    for i in range(0, len(refs), BATCH):
        nodes, old_ids, criticised = [], [], {}
        for ref in refs[i:i + BATCH]:
            chunks = stored[ref]
            old_ids += [c["id"] for c in chunks]
            # stopped between storing and deleting: new chunks (they have the key) are there too
            chunks = [c for c in chunks if "criticised" not in c["metadata"]] or chunks
            profile, found = strip(join(chunks))
            criticised[ref] = found or chunks[0]["metadata"].get("criticised") or ""
            doc = Document(text=profile, doc_id=ref,
                           metadata={**chunks[0]["metadata"], "criticised": criticised[ref]},
                           excluded_embed_metadata_keys=["url", "ref", "kind", "price_eur",
                                                         "part", *NUMBERS],
                           excluded_llm_metadata_keys=["url", *HIDDEN_FROM_LLM])
            nodes += Settings.node_parser.get_nodes_from_documents([doc])
        vectors = Settings.embed_model.get_text_embedding_batch(
            [n.get_content(MetadataMode.EMBED) for n in nodes])
        for node, vector in zip(nodes, vectors):
            node.embedding = vector
        delete = text(f"DELETE FROM {table} WHERE node_id = ANY(:ids)")
        for attempt in range(1, TRIES + 1):
            try:
                if attempt > 1:  # the connection may have dropped after these were stored
                    with db.begin() as conn:
                        conn.execute(delete, {"ids": [n.node_id for n in nodes]})
                store.add(nodes)  # new chunks in first, so no rum is ever without a profile
                with db.begin() as conn:
                    conn.execute(delete, {"ids": old_ids})
                break
            except OperationalError as e:
                if attempt == TRIES:
                    raise SystemExit("The connection keeps dropping. Start the command again "
                                     "later, it continues here.") from e
                print(f"  connection lost, trying again ({attempt} of {TRIES - 1})", flush=True)
                store._engine.dispose()
                db.dispose()
                time.sleep(10 * attempt)
        print(f"  {min(i + BATCH, len(refs))} of {len(refs)}", flush=True)
    print("done")
