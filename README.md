# Rum-Sommelier

A hobby project: a chat app that recommends rums and answers questions about them, based
on what the [RumX](https://www.rumx.com) community wrote: about 10,000 rum profiles, their
member reviews, and threads from the RumX forum. Under the hood it is a retrieval-augmented
generation (RAG) pipeline on LlamaIndex and pgvector.

**Live demo:** https://rum-sommelier.streamlit.app (German/English UI; if nobody used it for a
while, Streamlit has to wake it up first)

Example questions:

- "Was sagt die Community zum Don Papa?"
- "Funky Jamaica-Rum für einen Mai Tai, unter 30 €" → and then "zu teuer" or "und stärker?"
- "Was hat bei den RumX Awards bis 50 € gewonnen?"
- "Welches Land schmeckt am meisten nach Bleistift?"
- "Etwas wie Smith & Cross, aber pur trinkbar"

Every answer cites its sources (rum pages and forum threads), so each claim can be checked
against what members actually wrote.

## Architecture

![Rum-Sommelier System Architecture](assets/arch_system.svg)

## How it works

![Query & Two-Stage RAG Pipeline](assets/arch_query.svg)

**Ingest.** Each rum becomes two documents: a *profile* (facts, ratings, awards and the
notes members mention most) and its *member reviews*. Reviews are packed into
chunks whole, so every chunk starts with who wrote it, their rating and how experienced
they are. Numbers like price, alcohol content, age and number of ratings are stored as
metadata, not embedded: embeddings can't compare numbers.

**Understand.** A first LLM call turns the message into JSON: an English search
query (the reviews are English, most questions German), the intent (recommendation,
question about a rum, general question, off-topic, or too unclear, which gets a question
back), explicit wishes (budget, "günstig", strength, age, origin, cane juice or molasses,
what it's for, rums named or referred to), and—for purposes, pairings, gifts or other
drinks (baking, Mai Tai, cigar, whisky drinker)—a soft *target rum profile* (tasting notes,
ABV range, aging, base material, distillation, occasion) derived from rum-expert knowledge
with no hardcoded lookup tables. Follow-ups like "zu teuer" or "noch stärker" are worked
out in code from the rums suggested last.

**Retrieve and re-rank.** Two parallel paths collect candidates before re-ranking:
1. *Text search:* vector and keyword search each collect candidates, merged by reciprocal
   rank fusion (counting each rum by its best chunk).
2. *Profile matching:* all ~10,000 structured RumX profiles (aroma/taste/finish notes,
   most-mentioned notes, ABV, aging, base material, distillation, style & occasion) are
   loaded in memory at startup and scored against the derived target profile with
   IDF-weighted note matching—so a rum whose properties fit (e.g. *Myers's Dark* for
   baking) enters even when reviews never mention the use word.

The wishes then re-rank the combined candidate pool instead of hard-filtering everything,
so a rum slightly over budget can still come as an "a few euros more" tip. "Cheap" or
"strong" are measured against all rums, not just the candidates, with a moderate bonus
within the cheap quarter so fit still beats a few euros difference. If a forum thread
matches the question, the rums its members recommend join the candidates, so the answer
can pass on their advice with real bottles.

Tastes ("nicht holzig", "mit Banane") are counted over *all* reviews of each candidate and
compared with what is usual for a rum, because a search for "dry rum" mostly finds the
reviews that say dry.

**Answer.** For each picked rum the model gets its profile, how many members mention the
taste asked for, and a mix of reviews: the best match, one that contradicts the wish (if
any) and a typical one. They are grouped under one heading with the key facts in words. The
answer streams in as it is written and is checked as it goes: citations are repaired and
moved next to the rum's name, which the app turns into a link to the rum's RumX page; ids
the model was not given are dropped, and an answer in the wrong language is written again.

## Design decisions

- **Code computes, the model writes.** RAG only sees a handful of retrieved notes. Anything
  that needs all the data is done in code and handed to the model as a fact: who won the
  most RumX awards, the strongest or best-rated rum of all, whether a rating is high *for
  its price*, whether experts and beginners disagree about a rum, which country's reviews
  mention pencil shavings most often (counted over all reviews).
- **Re-ranking over hard filters.** A misread wish only changes the order, never empties
  the result. Stated limits ("unter 40 €", "mindestens 55 %") are still strict as long as
  some rums meet them; if none do, the answer says so.
- **Varied picks.** Among rums that score almost the same, the next pick is the one least
  like those already chosen (distillery, country, cane juice or molasses, aged or not), so
  a list of good deals isn't five white agricoles in a row. A clearly better rum always
  stays ahead.
- **Names are looked up, not searched.** "Smith & Cross oder Wray & Nephew?" finds Jamaican
  overproofs in general by meaning. Named rums are matched by the words of all ~10,000
  names, weighted by how rare each word is (IDF).
- **Keyword search without the common words.** Postgres ranks full-text hits by frequency,
  so words found in most texts ("rum", "notes") are left out of the keyword query and the
  rare ones (names, places, marks) decide.
- **Any model.** Ollama (local), Claude, OpenAI or Gemini, chosen in `.env` or in the app;
  the understanding step can run on a different model than the answer (`UNDERSTAND_LLM`).
  The hosted demo uses Gemini, falls back to another model when one is overloaded, and has
  a daily question limit.

## Testing the answers

`python -m rumrag probe` asks a fixed set of tricky questions and writes everything to a
Markdown file: the answer, the understood wishes, which sources were cited and which were
found but not used, and the full context the model saw. The cases cover grounding (no facts
that are not in the notes), rums that don't exist, wrong premises, prompt injection,
follow-ups across several messages and language switches. Each question also lists the
time per step and which safety nets fired (a JSON retry, a repaired citation ...), so a
prompt change that leans on them more shows up. `--questions FILE` runs your own list,
`--bare` asks the same model without RAG for comparison, `--nur-auswahl` tests candidate
selection without an answer model, and `--understand-cache FILE` reuses the first step's
JSON replies across runs.

`python -m rumrag variety` asks 40 different recommendation questions and counts how often
each rum is picked, to see whether a few bottles come up for everything.

## Keeping the data current

Prices on RumX change every week; reviews and new rums come in more slowly. A GitHub
Actions workflow runs `python -m rumrag update` every night. Each run
fetches the rum pages that were checked longest ago (new rums first; sold-out rums only
every two weeks) for two hours, then
the forum threads with new posts, and changes only what changed: new prices and numbers go
straight into the metadata without new embeddings, changed profiles and reviews are
embedded again, and new chunks are stored before the old ones are deleted. What changed is
found by comparing a fingerprint of the stored chunk texts, so the update needs no copy of
the scraped data. If many pages fail or suddenly lose half their text (a changed page
layout), the old chunks are kept and the run fails, which sends an e-mail.

## Run it locally

Needs Python 3.12+ and Docker.

```bash
pip install -r requirements.txt
docker compose up -d                 # Postgres with pgvector on port 5433
cp .env.example .env                 # pick an LLM provider, add its key
pip install llama-index-llms-ollama  # only for a local model via Ollama

python -m rumrag scrape --limit 11000   # RumX rum pages -> data/rums.jsonl (1.5 s per page)
python -m rumrag scrape-forum           # two forum categories -> data/forum.jsonl
python -m rumrag ingest                 # chunk, embed, store

streamlit run app.py
python -m rumrag ask "Ein runder Rum zum Pur-Trinken unter 40 €" --show-context
```

The scraped data is not part of this repository: reviews and posts belong to their
authors. The scrapers are polite (one request every 1.5 s) and only fetch pages that
RumX's `robots.txt` allows.

## Project layout

| File | What it does |
| --- | --- |
| `rumrag/scrape.py`, `scrape_forum.py` | Fetch rum pages and forum threads |
| `rumrag/ingest.py` | Documents, chunking, embeddings, pgvector |
| `rumrag/update.py`, `.github/workflows/update.yml` | Nightly update of prices, reviews, rums and forum threads |
| `.github/workflows/keepalive.yml` | Opens the demo every 3 hours so that it doesn't fall asleep |
| `rumrag/wishes.py` | The UNDERSTAND prompt, parsing its JSON, re-ranking |
| `rumrag/tastes.py` | Counting tastes over all reviews of a rum |
| `rumrag/sommelier.py` | Retrieval, context building, answer prompt, citation repair |
| `rumrag/names.py` | Finding rums by name |
| `rumrag/awards.py` | RumX Community Awards from the profiles |
| `rumrag/levels.py` | Rum style levels for "next step" recommendations |
| `rumrag/probe.py`, `variety.py` | Test runs with fixed question sets; how varied the picks are |
| `rumrag/setup.py`, `config.py`, `models.py` | Embedding model, LLM providers, database |
| `app.py` | Streamlit chat app |

## Stack

LlamaIndex, PostgreSQL with pgvector (hybrid search), `intfloat/multilingual-e5-small`
embeddings, Streamlit. Hosted on Streamlit Community Cloud with a Neon Postgres database.
Built with Claude (backend & RAG pipeline) and Google Antigravity (frontend & UI design).
