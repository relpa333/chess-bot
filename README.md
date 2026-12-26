# chess-bot

A self-play chess learning engine written in Python from scratch (no Stockfish or neural-network weights), designed to train within free-tier hardware limits and play via the official Lichess BOT API.

## How it works

- **Opening exploration:** Uses UCB1 to balance trying under-explored moves against playing moves with higher historical reward.
- **Value updates:** Updates position/move statistics using Monte Carlo rewards from completed self-play games.
- **Storage:** Migrated from an in-memory JSON table (which caused RAM bloat as the tree grew) to SQLite in WAL mode (`chess_ai_memory.db`), with optional JSON export (`--export-json --min-visits 3`).
- **Search performance:** Parallelized training loop plus a transposition table cut training time roughly 24x compared to the initial single-core implementation.
- **Lichess integration:** Runs through the official Lichess BOT API (`lichess_bot_runner.py`). Do not commit API tokens.

## Cloud training (CircleCI)

The `.circleci/config.yml` workflow runs 4.5-hour training jobs on a `medium` (2 vCPU) runner (`no_output_timeout: 5h`). At the end of a run, download `chess_ai_memory.db` and `chess_ai_memory.json` from the `train-chess` job's Artifacts tab.

## Local usage

```bash
pip install python-chess
python chess_sqlite_trainer.py --hours 8 --depth 1 --batch-size 2000
python chess_sqlite_trainer.py --export-json chess_ai_memory.json --min-visits 3
```

## Limitations

- Uses tabular visit/reward statistics rather than a neural network, so generalization to unseen middlegame positions is limited.
- Win-rate benchmarks comparing a random baseline against 10k / 100k game checkpoints are not plotted in this repo yet.