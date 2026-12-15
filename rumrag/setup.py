"""Shared LlamaIndex objects: embedding model, LLM, and the pgvector store."""
import os

from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy import event

from . import config


def init_settings(with_llm: bool = True) -> None:
    prefixes = {"query_instruction": "query: ", "text_instruction": "passage: "} \
        if "e5" in config.EMBED_MODEL else {}
    Settings.embed_model = HuggingFaceEmbedding(model_name=_local_model(config.EMBED_MODEL),
                                                **prefixes)
    # Ingest and search need no LLM; a mock one keeps LlamaIndex from building a default
    # (and from printing "LLM is explicitly disabled").
    from llama_index.core.llms import MockLLM
    Settings.llm = make_llm() if with_llm else MockLLM()
    # e5 reads at most 512 tokens; leave room for metadata (name, question) that
    # LlamaIndex prepends to every chunk, and for tokenizer differences.
    Settings.chunk_size = 384
    Settings.chunk_overlap = 40


def _local_model(name: str) -> str:
    """With HF_HUB_OFFLINE=1, load the downloaded copy by its folder: given only the name,
    the libraries still try to ask the Hub for updates and log that they could not."""
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    if not constants.HF_HUB_OFFLINE or os.path.isdir(name):
        return name
    try:
        return snapshot_download(name, local_files_only=True)
    except LocalEntryNotFoundError:  # not downloaded yet: the library reports that clearly
        return name


THINKING = ("minimal", "low", "medium", "high")


def make_llm(provider: str | None = None, model: str | None = None, api_key: str | None = None):
    """The LLM that writes the answer. Without arguments it uses the configured provider;
    the web app passes a provider and key chosen in the sidebar. Only the chosen provider's
    package is imported. An empty api_key means: take it from the environment / .env."""
    provider = provider or config.LLM_PROVIDER
    if provider not in config.PROVIDERS:
        raise ValueError(f"unknown LLM provider {provider!r}, use one of {list(config.PROVIDERS)}")
    model = model or (config.LLM_MODEL if provider == config.LLM_PROVIDER else None) \
        or config.PROVIDERS[provider]
    api_key = api_key or None
    # "gemini-4-hydrogen@low": the model thinks at most this much. Without it the model's own
    # default applies (Hydrogen: high). An API setting, so the model cannot think more.
    model, _, thinking = model.partition("@")
    if thinking and (provider != "gemini" or thinking.lower() not in THINKING):
        raise ValueError(f"thinking level {thinking!r}: only for gemini, one of {THINKING}")
    # Cloud libraries retry failed requests on their own (3 to 10 times, with growing pauses),
    # and wait for an answer as long as it takes. When a model is overloaded the user then
    # watches a spinner for minutes. One retry and a time limit instead: the app tells the
    # user what is going on and tries another model (see is_busy).
    retries = 1
    timeout = 60  # seconds for one answer from a cloud model
    if provider == "ollama":
        from llama_index.llms.ollama import Ollama
        # Without an explicit context, Ollama reserves memory for the model's full 256K tokens.
        # Local models are slow on a laptop: allow up to 5 minutes per answer.
        return Ollama(model=model, context_window=config.OLLAMA_CONTEXT, request_timeout=300,
                      thinking=config.OLLAMA_THINK)
    if provider == "anthropic":
        from llama_index.llms.anthropic import Anthropic
        # Haiku 5.5 thinks by default (effort medium), and thinking counts against max_tokens:
        # with 2000 a long thought left the answer cut mid-word or empty, and the Anthropic
        # API reports that only as stop_reason "max_tokens", without an error. Only a ceiling.
        return Anthropic(model=model, max_tokens=8192, api_key=api_key, max_retries=retries,
                         timeout=timeout)
    if provider == "openai":
        from llama_index.llms.openai import OpenAI
        return OpenAI(model=model, api_key=api_key, max_retries=retries, timeout=timeout)
    from google.genai import types
    from llama_index.llms.google_genai import GoogleGenAI
    # with both limits given, it does not call the API just to look them up
    # (LlamaIndex's max_retries counts attempts, not retries; Google's own client would retry
    # on top of that, so it gets a single attempt)
    http = types.HttpOptions(timeout=timeout * 1000,  # milliseconds
                             retry_options=types.HttpRetryOptions(attempts=1))
    # Gemini's thinking counts against max_tokens: with 2000, a model that thought long ran
    # out before the answer ("Response was terminated early: MAX_TOKENS"). It is only a
    # ceiling: billed are the tokens really used.
    generation = None
    if thinking:  # a given config replaces max_tokens, so the ceiling goes in here too
        generation = types.GenerateContentConfig(
            max_output_tokens=8192,
            thinking_config=types.ThinkingConfig(thinking_level=thinking.upper()))
    return GoogleGenAI(model=model, api_key=api_key, max_tokens=8192, context_window=128_000,
                       max_retries=retries + 1, http_options=http, generation_config=generation)


BUSY = ("503", "504", "502", "unavailable", "overloaded", "deadline_exceeded", "529", "429",
        "resource_exhausted", "rate limit", "timed out", "timeout")


def is_database_error(error: Exception) -> bool:
    """An error from the database, not from the model. Its message contains the SQL with the
    whole query embedding, and among those digits there is soon a "503" or "401": searched
    for status codes, a database error passed for an overloaded model or a wrong key."""
    from sqlalchemy.exc import SQLAlchemyError
    return (isinstance(error, SQLAlchemyError)
            or type(error).__module__.split(".")[0] in ("psycopg2", "psycopg", "asyncpg"))


def is_busy(error: Exception) -> bool:
    """The model is overloaded, rate-limited or too slow: nothing wrong with the question or
    the key, so another model (or the same one later) can answer it."""
    if is_database_error(error):
        return False
    text = f"{type(error).__name__} {error}".lower()
    return any(s in text for s in BUSY)


# Neon closes all connections when its compute sleeps, after 5 minutes without a query. A
# pooled connection older than 4 minutes is replaced before use, so one that went through
# such a sleep is never used. (Testing each connection before use instead, pool_pre_ping,
# costs a round trip to the database before each of the ~20 searches of an answer.)
POOL_KWARGS = {"pool_recycle": 240}


def engine():
    """A plain SQLAlchemy connection to the database, for queries outside LlamaIndex."""
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL
    pg = config.PG
    url = URL.create("postgresql+psycopg2", username=pg["user"], password=pg["password"],
                     host=pg["host"], port=int(pg["port"]), database=pg["database"])
    return create_engine(url, **POOL_KWARGS)


def vector_store() -> PGVectorStore:
    store = PGVectorStore.from_params(
        **config.PG,
        table_name=config.TABLE,
        embed_dim=config.EMBED_DIM,
        hybrid_search=True,            # vector similarity + Postgres full-text search
        text_search_config="english",
        hnsw_kwargs={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 40,
                     "hnsw_dist_method": "vector_cosine_ops"},
        create_engine_kwargs=POOL_KWARGS,
    )
    # The HNSW index finds the 40 nearest chunks first and applies the filters afterwards:
    # with a rare combination (under 70 €, 55 % or more, rated 8.5+) none of the 40 may
    # pass, and the vector search returns nothing. With an iterative scan pgvector keeps
    # searching until enough chunks pass the filters (pgvector 0.8 or newer). It is set on
    # every new connection rather than in the connection string, because hosted databases
    # (Neon) do not pass such startup options on. The engine is LlamaIndex-internal.
    store._initialize()

    def iterative_scan(dbapi_connection, _record) -> None:
        try:
            with dbapi_connection.cursor() as cursor:
                cursor.execute("SET hnsw.iterative_scan = strict_order")
            dbapi_connection.commit()  # else the pool's rollback would undo it
        except Exception as e:  # pgvector older than 0.8: search works, rare filters may miss
            dbapi_connection.rollback()
            print(f"pgvector without iterative scan ({e.__class__.__name__}): "
                  "update the database image to pgvector 0.8 or newer")

    event.listen(store._engine, "connect", iterative_scan)
    store._engine.dispose()  # connections opened during setup lack it: start fresh
    _metadata_indexes(store._engine)
    return store


def _metadata_indexes(db) -> None:
    """Indexes on the rum id and the kind of chunk. Per answer about twenty searches filter
    by them (each picked rum's profile and reviews, the forum threads), and without an index
    each one reads the whole table: 0.4 s for one rum's profile on a laptop, 15 s for a whole
    answer, far more on the small hosted database. With them: well under a second.
    Created once (a database restored from a dump brings them along)."""
    from sqlalchemy import text
    table = f"data_{config.TABLE}"
    try:
        with db.begin() as conn:
            have = set(conn.execute(text("SELECT indexname FROM pg_indexes WHERE tablename = :t"),
                                    {"t": table}).scalars())
            new = [key for key in ("ref", "kind") if f"{table}_{key}_idx" not in have]
            for key in new:
                conn.execute(text(f"CREATE INDEX IF NOT EXISTS {table}_{key}_idx "
                                  f"ON {table} ((metadata_->>'{key}'))"))
            if new:
                conn.execute(text(f"ANALYZE {table}"))  # so the planner knows to use them
    except Exception as e:  # a read-only user: search still works, only slower
        print(f"no metadata indexes ({e.__class__.__name__}): searches will be slow")


def load_index() -> VectorStoreIndex:
    init_settings(with_llm=False)  # the sommelier builds its LLM only when needed
    return VectorStoreIndex.from_vector_store(vector_store())
