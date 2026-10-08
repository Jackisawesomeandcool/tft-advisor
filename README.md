# TFT Advisor

Recommends which **augment** to pick and which **comp/build** to go for in Teamfight Tactics, based on the augments and items you currently have. A gradient-boosted model predicts your expected placement and top-4 probability, and the advisor ranks your options by that prediction.

## How it works

```
Riot API / synthetic lobbies  ->  feature encoding  ->  GBM (placement + top-4)  ->  advisor  ->  FastAPI + web UI
```

- **Data** (`tft_advisor/riot.py`, `synthetic.py`): one row per player per game: placement, comp (dominant trait), augments, items. The Riot ingester crawls top-ladder ranked games; the synthetic generator simulates 8-player lobbies from hidden effect sizes so the project runs without an API key.
- **Features** (`features.py`): augment multi-hot, item counts, comp one-hot, plus counts. An all-zero comp block means "undecided".
- **Model** (`model.py`): `HistGradientBoostingRegressor` for expected placement, `HistGradientBoostingClassifier` for P(top 4). **Masking augmentation** adds partial views of each board (fewer augments/items, hidden comp) so predictions are meaningful at stage 2-1, not only at end of game. Train/test split is **by game**, to prevent lobby leakage.
- **Advisor** (`advisor.py`): ranks offered augments by predicted placement, scores every comp for your current board, and explains each recommendation with leave-one-out attribution ("Critical Focus helps by 1.1 placements").
- **Service** (`app/`): FastAPI endpoints plus a single-page UI.

## Quick start

```bash
pip install -r requirements.txt
python -m tft_advisor.cli generate --games 15000     # synthetic data
python -m tft_advisor.cli train                      # prints held-out metrics, saves models/advisor.joblib
uvicorn app.main:app --reload                        # open http://localhost:8000
pytest
```

## Using real data

1. Get a free key at https://developer.riotgames.com (the dev key expires every 24h).
2. Crawl matches and retrain:

```bash
python -m tft_advisor.cli ingest --api-key RGAPI-... --platform na1 --region americas --players 50 --matches-per-player 20
python -m tft_advisor.cli train --data data/riot.jsonl
```

The vocabulary is built from the data, so no code changes are needed when a new set rotates in. Retrain each patch, since augment and item balance changes.

## Results on synthetic data

Held-out games (never seen in training), 15,000 simulated lobbies:

| View | MAE (model) | MAE (predict mean) | Top-4 AUC |
|---|---|---|---|
| Full board | 1.55 | 2.00 | 0.79 |
| Early game (1 augment, no comp, half the items) | 1.90 | 2.00 | 0.64 |

These numbers only show that the pipeline recovers the structure of the simulator. They say nothing about real TFT. Run the Riot ingestion for real metrics.

## Limitations and next steps

- Placement is heavily luck- and skill-dependent, so even a strong model has modest predictive power; the value is in relative rankings, not exact predictions.
- Predictions are **observational**. Players who pick an augment differ from those who don't (selection bias), so treat effects as correlations. Restricting to one patch and one rank tier reduces this.
- Only augments, items and comp are modeled. Next: unit-level features, level/gold timing for tempo advice (the "gameplay" side), shop and bench state, patch/set versioning, and a calibration plot for the top-4 probabilities.
- Riot's policies apply: use this as a manual-input tool, not an automated in-game overlay reading the client.
