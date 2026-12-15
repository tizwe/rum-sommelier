import os

from dotenv import load_dotenv

load_dotenv()  # settings and API keys may live in a git-ignored .env file (see .env.example)

PG = dict(
    host=os.getenv("PGHOST", "localhost"),
    port=os.getenv("PGPORT", "5433"),
    database=os.getenv("PGDATABASE", "rag"),
    user=os.getenv("PGUSER", "rag"),
    password=os.getenv("PGPASSWORD", "rag"),
)
TABLE = "rums"

# Multilingual model: reviews are English, questions may be German.
# e5 models expect "query: " / "passage: " prefixes.
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
EMBED_DIM = 384

# Which LLM writes the answer. It only has to summarise a few retrieved excerpts,
# so a small model is enough.
#   ollama    - local model, free, no key (install Ollama, then: ollama pull qwen3.5:4b)
#   anthropic - Claude, needs ANTHROPIC_API_KEY or `ant auth login`
#   openai    - ChatGPT models, needs OPENAI_API_KEY
#   gemini    - Google Gemini, needs GOOGLE_API_KEY (has a free tier)
PROVIDERS = {
    "ollama": "qwen3.5:4b",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-5.4-mini",
    "gemini": "gemini-3.7-flash@low",  # @low: little thinking (setup.make_llm)
}
# Models offered in the app's dropdown, cheapest first. For Ollama the app lists the models
# installed on this computer instead. A model set as LLM_MODEL in .env is always offered too.
MODEL_CHOICES = {
    "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"],
    "openai": ["gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.5"],
    "gemini": ["gemini-3.5-flash-lite", "gemini-3.7-flash@low"],
}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL") or PROVIDERS.get(LLM_PROVIDER)
# How experienced a reviewer is, by how many rums they have rated on RumX: 28 members have
# rated 1,000 or more (they write 45 % of the named reviews), 153 at least 200.
EXPERT, BEGINNER = 1000, 200
# Optional: another model for the first step, which only turns the message into search
# wishes (a short JSON), e.g. "gemini:gemini-4-hydrogen@low" while a cheaper model writes the
# answers. Empty: the answer's model does both.
UNDERSTAND_LLM = (tuple(os.getenv("UNDERSTAND_LLM", "").split(":", 1))
                  if ":" in os.getenv("UNDERSTAND_LLM", "") else None)
OLLAMA_CONTEXT = int(os.getenv("OLLAMA_CONTEXT", "16384"))  # tokens; our prompts are ~7k
# Qwen 3.5 "thinks" before answering by default: better on hard puzzles, but much slower on a
# laptop, and summarising retrieved excerpts needs no long reasoning. true / false / empty
# (= the model's own default, for models that have no thinking mode).
OLLAMA_THINK = {"true": True, "false": False}.get(os.getenv("OLLAMA_THINK", "false").lower())
DATA = os.getenv("RUMS_FILE", "data/rums.jsonl")  # e.g. data/rums_old.jsonl while a new scrape runs
FORUM = "data/forum.jsonl"
