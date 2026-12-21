"""CLI: python -m rumrag {scrape,scrape-forum,ingest,backfill,drop-summaries,update,ask,probe,variety,feedback}"""
import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="rumrag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scrape", help="fetch rum pages from RumX into data/rums.jsonl")
    s.add_argument("--limit", type=int, default=600)
    s.add_argument("--delay", type=float, default=1.5)
    s.add_argument("--parts", type=int, default=1, help="split the work between N processes")
    s.add_argument("--part", type=int, default=0, help="which part this process does (0..N-1)")
    f = sub.add_parser("scrape-forum", help="fetch two RumX forum categories into data/forum.jsonl")
    f.add_argument("--delay", type=float, default=1.5)
    sub.add_parser("ingest", help="chunk, embed and store in Postgres")
    sub.add_parser("backfill", help="add age, ratings, base material and alcohol content to an "
                                    "older database (no re-ingest)")
    d = sub.add_parser("drop-summaries", help="one-off: take RumX's AI-written summaries out "
                                              "of the profiles of an existing database")
    d.add_argument("--neon", action="store_true",
                   help="the hosted database (NEON_URL in .env) instead of the local one")
    u = sub.add_parser("update", help="bring the database up to date with RumX: prices, "
                                      "reviews, new rums, forum threads (no re-ingest)")
    u.add_argument("--hours", type=float, default=5.0,
                   help="start no new page after this long; the next run continues")
    u.add_argument("--delay", type=float, default=2.0)
    u.add_argument("--limit", type=int, help="at most this many rum pages (to try it out)")
    u.add_argument("--no-forum", action="store_true")
    a = sub.add_parser("ask", help="ask the sommelier from the terminal")
    a.add_argument("question")
    # Hard filters, to test the retrieval. Normally the sommelier reads budget and wishes
    # from the question itself and re-ranks instead of filtering.
    a.add_argument("--min-price", type=float)
    a.add_argument("--max-price", type=float)
    a.add_argument("--min-rating", type=float)
    a.add_argument("--include-sold-out", action="store_true",
                   help="also rums without a current offer on RumX (usually sold out)")
    a.add_argument("--show-context", action="store_true",
                   help="also print the excerpts the LLM got to see (to debug retrieval)")
    p = sub.add_parser("probe", help="ask a set of tricky test questions, write results to data/probe/")
    p.add_argument("--provider", help="ollama, anthropic, openai or gemini (default: from .env)")
    p.add_argument("--model", help="default: the provider's default model")
    p.add_argument("--only", help="only these question numbers, e.g. 3,4,10")
    p.add_argument("--pause", type=float, help="seconds between questions (default 10 for cloud)")
    p.add_argument("--questions", help="file with your own QUESTIONS list (same format)")
    p.add_argument("--understand", help="model for the first step, e.g. "
                   "gemini:gemini-3.5-flash-lite, or 'same' (default: UNDERSTAND_LLM from .env)")
    p.add_argument("--lean", action="store_true", help="first step without the rules added "
                   "for a small model (wishes.PATCHES), to test a stronger one")
    p.add_argument("--bare", action="store_true", help="ask the model alone, without database "
                   "and prompt, to compare the same model with and without RAG")
    p.add_argument("--nur-auswahl", dest="picks_only", action="store_true",
                   help="only which rums are picked: no answer model, only the first step "
                   "calls a model (--understand or UNDERSTAND_LLM, else --provider/--model)")
    p.add_argument("--understand-cache", dest="understand_cache", help="JSON file: replies of "
                   "the first step are saved there and reused, so that runs with different "
                   "answer models get the same wishes")
    v = sub.add_parser("variety", help="ask many recommendation questions and count how often "
                                       "each rum is picked (data/probe/variety-*.md)")
    v.add_argument("--questions", help="file with your own list of questions")
    v.add_argument("--understand", help="model for the first step, e.g. "
                   "gemini:gemini-4-hydrogen@low (default: UNDERSTAND_LLM from .env)")
    v.add_argument("--pause", type=float, default=1.0, help="seconds between questions")
    fb = sub.add_parser("feedback", help="print what visitors of the app sent as feedback")
    fb.add_argument("--days", type=int, default=30)
    fb.add_argument("--local", action="store_true",
                    help="the local database instead of the hosted one (NEON_URL in .env)")
    args = ap.parse_args()

    if args.cmd == "scrape":
        from .scrape import scrape
        scrape(args.limit, args.delay, part=args.part, parts=args.parts)
    elif args.cmd == "scrape-forum":
        from .scrape_forum import scrape_forum
        scrape_forum(args.delay)
    elif args.cmd == "ingest":
        from .ingest import ingest
        ingest()
    elif args.cmd == "backfill":
        from .ingest import backfill
        backfill()
    elif args.cmd == "drop-summaries":
        from .drop_summaries import drop_summaries
        drop_summaries(args.neon)
    elif args.cmd == "update":
        from .update import update
        update(args.hours, args.delay, args.limit, forum=not args.no_forum)
    elif args.cmd == "feedback":
        from .feedback import show
        show(args.days, args.local)
    elif args.cmd == "variety":
        from .variety import variety
        variety(args.questions, args.understand, args.pause)
    elif args.cmd == "probe":
        from .probe import probe
        only = [int(n) for n in args.only.split(",")] if args.only else None
        probe(args.provider, args.model, only, args.pause, args.questions, args.understand,
              args.bare, args.lean, args.picks_only, args.understand_cache)
    else:
        from .sommelier import Sommelier
        sommelier = Sommelier()
        answer, sources = sommelier.ask(args.question, min_price=args.min_price,
                                        max_price=args.max_price, min_rating=args.min_rating,
                                        include_sold_out=args.include_sold_out)
        if args.show_context:
            w = sommelier.last_wishes
            print(f"intent: {w.intent}  search query: {w.query}  names: {w.names or '-'}  reference: {w.reference or '-'}  "
                  f"rums: {w.rums or '-'}\n"
                  f"wishes: {w.describe(sommelier.last_step_up)}")
            for n in sommelier.last_context:
                m = n.node.metadata
                text = " ".join(n.node.get_content().split())
                print(f"--- [{m['ref']}] {m.get('part', m['kind'])}: {m['name']}\n{text[:400]} ...")
            print("=" * 80)
        print(answer + "\n")
        for heading, cited in (("Quellen:", True), ("Weitere Treffer der Suche:", False)):
            group = [s for s in sources if s.cited == cited]
            if group:
                print(heading)
            for s in group:
                price = f"ab {s.price_eur:.0f} €" if s.price_eur else "kein Angebot"
                extra = (f"  {s.score()}  {price}  {s.strength()}" if s.kind == "rum"
                         else "  (Forum)")
                print(f"  [{s.ref}] {s.name}{extra}  {s.url}")


if __name__ == "__main__":
    main()
