"""Build the small, committable artefacts a deployed demo needs.

The problem this solves
-----------------------
Hugging Face Spaces deploys from a git repository, but everything the running
service needs is generated and git-ignored: a 29 MB transaction table, 63 MB of
cached features, and the model itself. A deployed clone therefore boots into
degraded mode with nothing to show.

Committing the generated files is not the answer -- 90 MB of parquet in git for a
demo is indefensible, and Spaces would need LFS for it.

What it produces instead
------------------------
Four artefacts totalling about 4.5 MB, derived from the full dataset but
carrying only what the demo actually reads:

``artifacts/demo/test_scores.parquet``
    Three columns -- label, calibrated score, amount. That is *all* the threshold
    simulator consumes; it never touches the 28 feature columns. Replaces a
    16 MB file with roughly 1 MB, and removes the startup cost of scoring
    159k rows on every boot.

``artifacts/demo/replay.parquet``
    A slice of the held-out test fold for the live stream. The demo shows real
    decisions on data the model has never seen, so this must come from test --
    not from the training period, and not from anything synthesised at boot.

``artifacts/demo/drift_reference.parquet``
    A random sample of the *training* feature distribution. PSI needs reference
    quantile edges and means, not every row -- a sample reproduces both to well
    within the precision the action bands care about, at a fraction of the 38 MB
    the full training features occupy.

``artifacts/demo/warmup.parquet``
    The transactions immediately preceding the replay slice. Folded into the
    feature store at startup so cards begin with realistic history. Without it
    every card looks brand new, velocity features read zero, and drift
    monitoring reports false alarms -- the exact failure Phase 4 fixed.

Run after ``scripts/train.py``::

    python scripts/build_demo_bundle.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from fraudlens.config import constants as C
from fraudlens.config import get_settings
from fraudlens.models.model import FraudModel

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
logger = logging.getLogger("demo-bundle")

BUNDLE_DIR = "demo"

#: Transactions in the replay slice. Enough that the stream runs for a long time
#: at demo speed without looping visibly, small enough to commit.
DEFAULT_REPLAY_ROWS = 25_000

#: Rows sampled from the training fold to serve as the drift reference. PSI bins
#: at deciles, so a few thousand rows already pin the edges tightly; 20k leaves
#: comfortable margin without bloating the repository.
DEFAULT_REFERENCE_ROWS = 20_000

#: Columns the feature pipeline needs to rebuild a TransactionEvent. Everything
#: else in the raw schema is dead weight for a replay.
REPLAY_COLUMNS: tuple[str, ...] = (
    C.TIMESTAMP_COL,
    C.CARD_COL,
    "merchant",
    "category",
    C.AMOUNT_COL,
    C.HOME_LAT_COL,
    C.HOME_LON_COL,
    C.MERCH_LAT_COL,
    C.MERCH_LON_COL,
    "city_pop",
    "dob",
    C.TRANSACTION_ID_COL,
)


def build(replay_rows: int) -> int:
    settings = get_settings()
    out = settings.artifact_dir / BUNDLE_DIR
    out.mkdir(parents=True, exist_ok=True)

    model_dir = settings.model_dir / "champion"
    if not (model_dir / "model.joblib").exists():
        logger.error("No champion model at %s. Run scripts/train.py first.", model_dir)
        return 1

    features_test = settings.processed_dir / "features_full" / "features_test.parquet"
    transactions = settings.processed_dir / "transactions.parquet"
    for path in (features_test, transactions):
        if not path.exists():
            logger.error("%s not found. Run scripts/prepare_data.py and train.py.", path)
            return 1

    model = FraudModel.load(model_dir)

    # -- 1. scored test set -------------------------------------------------
    frame = pd.read_parquet(features_test)
    scores = model.predict_proba_batch(frame[list(model.feature_names)])
    scored = pd.DataFrame(
        {
            C.TARGET_COL: frame[C.TARGET_COL].to_numpy(),
            "score": scores,
            C.AMOUNT_COL: frame[C.AMOUNT_COL].to_numpy(),
        }
    )
    scored_path = out / "test_scores.parquet"
    scored.to_parquet(scored_path, index=False, compression="zstd")
    logger.info(
        "test_scores.parquet  %6.2f MB  %s rows, %s fraud",
        scored_path.stat().st_size / 1e6,
        f"{len(scored):,}",
        f"{int(scored[C.TARGET_COL].sum()):,}",
    )

    # -- 2. replay slice ----------------------------------------------------
    raw = pd.read_parquet(transactions)
    raw = raw.sort_values(C.TIMESTAMP_COL, kind="stable")
    test_start = pd.Timestamp(C.TEST_START)

    test_rows = raw[raw[C.TIMESTAMP_COL] >= test_start]
    replay = test_rows.head(replay_rows)[list(REPLAY_COLUMNS)]
    replay_path = out / "replay.parquet"
    replay.to_parquet(replay_path, index=False, compression="zstd")
    logger.info(
        "replay.parquet       %6.2f MB  %s rows, %s to %s",
        replay_path.stat().st_size / 1e6,
        f"{len(replay):,}",
        replay[C.TIMESTAMP_COL].min().date(),
        replay[C.TIMESTAMP_COL].max().date(),
    )

    # -- 3. warm-up window --------------------------------------------------
    window_start = test_start - timedelta(days=C.MAX_LOOKBACK_DAYS)
    warmup = raw[(raw[C.TIMESTAMP_COL] >= window_start) & (raw[C.TIMESTAMP_COL] < test_start)][
        list(REPLAY_COLUMNS)
    ]
    warmup_path = out / "warmup.parquet"
    warmup.to_parquet(warmup_path, index=False, compression="zstd")
    logger.info(
        "warmup.parquet       %6.2f MB  %s rows, %s cards",
        warmup_path.stat().st_size / 1e6,
        f"{len(warmup):,}",
        f"{warmup[C.CARD_COL].nunique():,}",
    )

    # -- 4. drift reference -------------------------------------------------
    features_train = settings.processed_dir / "features_full" / "features_train.parquet"
    reference_path = out / "drift_reference.parquet"
    if features_train.exists():
        from fraudlens.monitoring.drift import CYCLICAL_FEATURES

        tracked = [f for f in model.feature_names if f not in CYCLICAL_FEATURES]
        train = pd.read_parquet(features_train, columns=tracked)
        sample = train.sample(
            n=min(DEFAULT_REFERENCE_ROWS, len(train)), random_state=42
        ).reset_index(drop=True)
        sample.to_parquet(reference_path, index=False, compression="zstd")
        logger.info(
            "drift_reference.parquet %5.2f MB  %s rows, %d features",
            reference_path.stat().st_size / 1e6,
            f"{len(sample):,}",
            len(tracked),
        )
    else:
        logger.warning("No training features at %s; drift reference skipped", features_train)

    total = sum(
        p.stat().st_size
        for p in (scored_path, replay_path, warmup_path, reference_path)
        if p.exists()
    )
    logger.info("Bundle total: %.2f MB -> %s", total / 1e6, out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-rows", type=int, default=DEFAULT_REPLAY_ROWS)
    args = parser.parse_args(argv)
    return build(args.replay_rows)


if __name__ == "__main__":
    raise SystemExit(main())
