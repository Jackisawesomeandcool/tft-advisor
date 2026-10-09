"""Command line entry point: generate data, ingest from Riot, train, and inspect."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import pandas as pd

from . import model, synthetic


def _read(path: str) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def _write(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True)


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))



def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    p = argparse.ArgumentParser(prog="tft_advisor")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="simulate synthetic lobbies")
    g.add_argument("--games", type=int, default=20000)

    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="data/synthetic.jsonl")

    i = sub.add_parser("ingest", help="crawl real ranked matches from the Riot API")
    i.add_argument("--platform", default="na1")

    i.add_argument("--region", default="americas")
    i.add_argument("--players", type=int, default=50)
    
    i.add_argument("--matches-per-player", type=int, default=20)
    i.add_argument("--out", default="data/riot.jsonl")
    
    i.add_argument("--api-key", default=os.environ.get("RIOT_API_KEY"))
    t = sub.add_parser("train", help="train and save the model bundle")
   
    t.add_argument("--data", default="data/synthetic.jsonl")
    t.add_argument("--out", default="models/advisor.joblib")
    
    t.add_argument("--seed", type=int, default=0)



    args = p.parse_args(argv)

    if args.cmd == "ingest" and not args.api_key:
        p.error("Set RIOT_API_KEY in .env or pass --api-key")
    if args.cmd == "generate":
        df = synthetic.generate(args.games, args.seed)
        _write(df, args.out)
        print(f"wrote {len(df):,} rows ({args.games:,} games) to {args.out}")
    elif args.cmd == "ingest":
        from .riot import RiotClient, collect
        df = collect(RiotClient(args.api_key, args.platform, args.region),
                     args.players, args.matches_per_player)
        _write(df, args.out)
        print(f"wrote {len(df):,} rows to {args.out}")
    elif args.cmd == "train":
        bundle = model.train(_read(args.data), seed=args.seed)
        bundle.save(args.out)
        print(json.dumps(bundle.metrics, indent=2))
        print(f"saved model to {args.out}")


if __name__ == "__main__":
    main()
