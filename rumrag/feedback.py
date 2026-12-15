"""Feedback from the app's visitors, stored in the database next to the rums, so it needs no
other service. `python -m rumrag feedback` prints it."""
import json
import os

from sqlalchemy import text

from .setup import engine

TABLE = ("CREATE TABLE IF NOT EXISTS app_feedback (id serial PRIMARY KEY, "
         "created timestamptz NOT NULL DEFAULT now(), lang text, model text, "
         "message text NOT NULL, chat json)")


def save(message: str, chat: list[dict] | None = None, lang: str = "", model: str = "",
         db=None) -> None:
    """chat: the conversation, only if the visitor chose to send it along."""
    with (db or engine()).begin() as c:
        c.execute(text(TABLE))
        c.execute(text("INSERT INTO app_feedback (lang, model, message, chat) "
                       "VALUES (:lang, :model, :message, CAST(:chat AS json))"),
                  {"lang": lang, "model": model, "message": message,
                   "chat": json.dumps(chat, ensure_ascii=False, default=str) if chat else None})


def show(days: int = 30, local: bool = False) -> None:
    """From the hosted app's database (NEON_URL in .env) unless local."""
    url = os.getenv("NEON_URL")
    if url and not local:
        from sqlalchemy import create_engine
        from sqlalchemy.engine import make_url
        # The same driver as engine(): SQLAlchemy 2.1 would pick psycopg 3 for postgresql://
        db = create_engine(make_url(url.replace("postgres://", "postgresql://", 1))
                           .set(drivername="postgresql+psycopg2"))
    else:
        db = engine()
    with db.begin() as c:
        c.execute(text(TABLE))
        rows = c.execute(text("SELECT created, lang, model, message, chat FROM app_feedback "
                              "WHERE created > now() - make_interval(days => :days) "
                              "ORDER BY created"), {"days": days}).all()
    if not rows:
        print(f"no feedback in the last {days} days")
    for created, lang, model, message, chat in rows:
        print(f"=== {created:%Y-%m-%d %H:%M} UTC · {lang} · {model}")
        print(message)
        for m in chat or []:
            print(f"  [{m['role']}{' error' if m.get('error') else ''}] "
                  + m["content"].replace("\n", " ")[:300])
            if m.get("wishes"):
                print(f"    wishes: {json.dumps(m['wishes'], ensure_ascii=False)[:300]}")
        print()
