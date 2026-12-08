"""
Generate a small synthetic transaction file for the test suite.

    python scripts/make_fixture.py

The real dataset is 97 MB and cannot be committed, but tests that only run
when someone has downloaded it are tests that never run in CI. This produces
a deterministic ~17k-row gzipped file with the same schema and the same awkward
edges as the real data - missing customer ids, cancellations, negative
quantities, zero prices, duplicate rows - so the cleaning and leakage logic
is exercised on every push.

It is synthetic. It is used for correctness tests only; no number reported
anywhere in this project comes from it.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "tests" / "fixtures" / "sample_transactions.csv.gz"

START = pd.Timestamp("2009-12-01")
END = pd.Timestamp("2011-12-09")
SEED = 7


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    n_customers = 400
    rows = []

    for customer in range(10000, 10000 + n_customers):
        # Customers differ in how often they buy and when they give up, so
        # the fixture contains genuine recency/frequency variation to model.
        cadence = rng.choice([7, 21, 60, 150], p=[0.15, 0.35, 0.35, 0.15])
        lifespan = rng.integers(30, 730)
        joined = START + pd.Timedelta(days=int(rng.integers(0, 600)))
        basket_size = rng.integers(1, 6)
        price_level = rng.gamma(2.0, 3.0) + 0.5

        date = joined
        while date < min(joined + pd.Timedelta(days=int(lifespan)), END):
            invoice = f"{rng.integers(500000, 599999)}"
            for _ in range(int(basket_size)):
                rows.append(
                    {
                        "invoice": invoice,
                        "stock_code": f"{rng.integers(10000, 99999)}",
                        "description": "SYNTHETIC TEST PRODUCT",
                        "quantity": int(rng.integers(1, 25)),
                        "invoice_date": date + pd.Timedelta(minutes=int(rng.integers(0, 600))),
                        "price": round(float(price_level * rng.uniform(0.6, 1.6)), 2),
                        "customer_id": customer,
                        "country": "United Kingdom" if rng.random() < 0.85 else "France",
                    }
                )
            # Jitter the cadence so gaps are not perfectly regular.
            date += pd.Timedelta(days=int(max(1, rng.normal(cadence, cadence * 0.35))))

    frame = pd.DataFrame(rows)

    # --- the awkward edges the cleaning step has to survive ----------------
    # Cancellations: a C-prefixed invoice with negative quantity.
    returns = frame.sample(frac=0.03, random_state=SEED).copy()
    returns["invoice"] = "C" + returns["invoice"]
    returns["quantity"] = -returns["quantity"]

    # Guest checkouts with no customer id.
    anonymous = frame.sample(frac=0.12, random_state=SEED + 1).copy()
    anonymous["customer_id"] = np.nan

    # Manual adjustments at zero price, and exact duplicate rows.
    adjustments = frame.sample(30, random_state=SEED + 2).copy()
    adjustments["price"] = 0.0
    adjustments["stock_code"] = "ADJUST"
    duplicates = frame.sample(40, random_state=SEED + 3).copy()

    out = pd.concat([frame, returns, anonymous, adjustments, duplicates],
                    ignore_index=True)
    out = out.sort_values("invoice_date").reset_index(drop=True)
    out["customer_id"] = out["customer_id"].astype("Int64")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the committed fixture matches what this script generates, "
             "without rewriting it. Compares decompressed CONTENT, not gzip "
             "bytes - the gzip container varies with the zlib build, so a byte "
             "comparison fails across Python versions for no real reason.",
    )
    args = parser.parse_args()

    out = generate()

    if args.check:
        if not TARGET.exists():
            print(f"{TARGET} is missing", file=sys.stderr)
            return 1
        committed = pd.read_csv(TARGET)
        fresh = pd.read_csv(io.BytesIO(out.to_csv(index=False,
                                                  date_format="%Y-%m-%d %H:%M:%S").encode()))
        try:
            pd.testing.assert_frame_equal(committed, fresh)
        except AssertionError as exc:
            print("fixture does not match make_fixture.py output:", file=sys.stderr)
            print(exc, file=sys.stderr)
            return 1
        print(f"fixture matches make_fixture.py output ({len(committed):,} rows)")
        return 0

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 so the gzip header carries no timestamp and the file is
    # byte-reproducible. Without it every regeneration produces different
    # bytes and the CI check that the fixture still matches would fail on
    # every run for no reason.
    out.to_csv(TARGET, index=False, date_format="%Y-%m-%d %H:%M:%S",
               compression={"method": "gzip", "mtime": 0})

    print(f"rows       : {len(out):,}")
    print(f"customers  : {out['customer_id'].nunique():,}")
    print(f"date range : {out['invoice_date'].min()} .. {out['invoice_date'].max()}")
    print(f"written to : {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
