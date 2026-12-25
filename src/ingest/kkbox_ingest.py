"""KKBox ingestion: raw Kaggle CSVs -> reproducible member sample in Parquet.

Streams the (very large) CSVs with DuckDB so nothing has to fit in RAM, keeps
only a deterministic sample of labelled members, and writes compact Parquet.

    python -m src.ingest.kkbox_ingest --raw data/raw/kkbox --out data/interim/kkbox \
        --sample 300000 --seed 42

Cohorts (labels come straight from the competition files):
    cohort1 = train.csv     (+ transactions.csv, user_logs.csv)
    cohort2 = train_v2.csv  (+ transactions_v2.csv, user_logs_v2.csv)
Cohort1 is the natural training period, cohort2 the out-of-time test period.
Sampling is by a hash of (msno, seed), so the same members are chosen on every
run and a member present in both cohorts is kept in both.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

REQUIRED = {
    "members_v3.csv": ["msno", "city", "bd", "gender", "registered_via", "registration_init_time"],
    "train.csv": ["msno", "is_churn"],
    "train_v2.csv": ["msno", "is_churn"],
    "transactions.csv": ["msno", "payment_method_id", "payment_plan_days", "plan_list_price",
                         "actual_amount_paid", "is_auto_renew", "transaction_date",
                         "membership_expire_date", "is_cancel"],
    "transactions_v2.csv": ["msno", "payment_method_id", "payment_plan_days", "plan_list_price",
                            "actual_amount_paid", "is_auto_renew", "transaction_date",
                            "membership_expire_date", "is_cancel"],
    "user_logs.csv": ["msno", "date", "num_25", "num_50", "num_75", "num_985", "num_100",
                      "num_unq", "total_secs"],
    "user_logs_v2.csv": ["msno", "date", "num_25", "num_50", "num_75", "num_985", "num_100",
                         "num_unq", "total_secs"],
}


def resolve(raw: Path, name: str) -> Path:
    """Find a CSV, tolerating 7-Zip's habit of extracting `x.csv` into a folder `x.csv/`."""
    p = raw / name
    if p.is_file():
        return p
    if p.is_dir() and (p / name).is_file():
        return p / name
    raise FileNotFoundError(f"{name} not found in {raw} (extract the .7z so the .csv sits there)")


def _q(path: Path) -> str:
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


# Explicit types: avoids a full extra pass over the 30 GB log file just to guess them.
_INT = ("city", "bd", "registered_via", "registration_init_time", "is_churn", "payment_method_id",
        "payment_plan_days", "plan_list_price", "actual_amount_paid", "is_auto_renew", "transaction_date",
        "membership_expire_date", "is_cancel", "date", "num_25", "num_50", "num_75", "num_985", "num_100",
        "num_unq")
_TYPES = {**{c: "BIGINT" for c in _INT}, "total_secs": "DOUBLE", "msno": "VARCHAR", "gender": "VARCHAR"}


def _csv(path: Path) -> str:
    cols = REQUIRED.get(path.name, [])
    types = ", ".join(f"'{c}': '{_TYPES[c]}'" for c in cols)
    return f"read_csv({_q(path)}, header=true, types={{{types}}})"


def check_headers(con, files: dict[str, Path]) -> None:
    for name, path in files.items():
        plain = f"read_csv({_q(path)}, header=true)"  # no type map: headers may be wrong here
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {plain} LIMIT 1").fetchall()]
        missing = [c for c in REQUIRED[name] if c not in cols]
        if missing:
            raise ValueError(f"{name}: missing columns {missing}; found {cols}")


def _date(col: str) -> str:
    return f"try_strptime(CAST({col} AS VARCHAR), '%Y%m%d')::DATE"


def ingest(raw: Path, out: Path, sample: int, seed: int, memory_limit: str = "4GB",
           threads: int = 4, tmp: Path | None = None) -> dict:
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {n: resolve(raw, n) for n in REQUIRED}
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={int(threads)}")
    con.execute(f"SET temp_directory={_q(tmp or out / 'duckdb_tmp')}")
    check_headers(con, files)

    # 1. Deterministic member sample among everyone who has a label.
    con.execute(f"""
        CREATE TABLE labelled AS
        SELECT msno FROM {_csv(files['train.csv'])}
        UNION SELECT msno FROM {_csv(files['train_v2.csv'])}""")
    total = con.execute("SELECT count(*) FROM labelled").fetchone()[0]
    p = min(1.0, sample / total) if total else 1.0
    con.execute(f"""
        CREATE TABLE sample AS
        SELECT msno FROM labelled
        WHERE md5_number_lower(msno || '|{int(seed)}') / 18446744073709551615.0 < {p}""")
    n_sample = con.execute("SELECT count(*) FROM sample").fetchone()[0]

    def copy(query: str, name: str) -> int:
        target = out / name
        con.execute(f"COPY ({query}) TO {_q(target)} (FORMAT PARQUET, COMPRESSION ZSTD)")
        return con.execute(f"SELECT count(*) FROM read_parquet({_q(target)})").fetchone()[0]

    rows = {}
    rows["members"] = copy(f"""
        SELECT m.msno, m.city, m.bd, m.gender, m.registered_via,
               {_date('m.registration_init_time')} AS registration_date
        FROM {_csv(files['members_v3.csv'])} m SEMI JOIN sample s ON m.msno = s.msno""", "members.parquet")
    for cohort, name in (("cohort1", "train.csv"), ("cohort2", "train_v2.csv")):
        rows[f"labels_{cohort}"] = copy(f"""
            SELECT l.msno, CAST(l.is_churn AS TINYINT) AS is_churn
            FROM {_csv(files[name])} l SEMI JOIN sample s ON l.msno = s.msno""", f"labels_{cohort}.parquet")

    tx = " UNION ".join(f"""
        SELECT t.msno, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid,
               CAST(is_auto_renew AS TINYINT) AS is_auto_renew,
               {_date('transaction_date')} AS transaction_date,
               {_date('membership_expire_date')} AS membership_expire_date,
               CAST(is_cancel AS TINYINT) AS is_cancel
        FROM {_csv(files[n])} t SEMI JOIN sample s ON t.msno = s.msno""" for n in ("transactions.csv", "transactions_v2.csv"))
    rows["transactions"] = copy(tx, "transactions.parquet")

    logs = " UNION ".join(f"""
        SELECT u.msno, {_date('u."date"')} AS log_date, num_25, num_50, num_75, num_985, num_100,
               num_unq, total_secs
        FROM {_csv(files[n])} u SEMI JOIN sample s ON u.msno = s.msno""" for n in ("user_logs.csv", "user_logs_v2.csv"))
    rows["user_logs"] = copy(logs, "user_logs.parquet")

    stats = {}
    for cohort in ("cohort1", "cohort2"):
        r = con.execute(f"SELECT count(*), avg(is_churn) FROM read_parquet({_q(out / f'labels_{cohort}.parquet')})").fetchone()
        stats[cohort] = {"members": r[0], "churn_rate": None if r[1] is None else round(float(r[1]), 5)}
    rng = {
        "transactions": con.execute(f"SELECT min(transaction_date), max(transaction_date) FROM read_parquet({_q(out / 'transactions.parquet')})").fetchone(),
        "user_logs": con.execute(f"SELECT min(log_date), max(log_date) FROM read_parquet({_q(out / 'user_logs.parquet')})").fetchone(),
    }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "requested_sample": sample, "labelled_members_total": total,
        "sampled_members": n_sample, "sampling_fraction": round(p, 6),
        "rows": rows, "cohorts": stats,
        "date_ranges": {k: [str(v[0]), str(v[1])] for k, v in rng.items()},
        "sources": {n: {"path": str(pth), "bytes": pth.stat().st_size} for n, pth in files.items()},
        "duckdb_version": duckdb.__version__,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    con.close()
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/kkbox")
    ap.add_argument("--out", default="data/interim/kkbox")
    ap.add_argument("--sample", type=int, default=300_000, help="approx. number of members to keep")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--memory-limit", default="4GB")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    m = ingest(Path(a.raw), Path(a.out), a.sample, a.seed, a.memory_limit, a.threads)
    print(json.dumps({k: m[k] for k in ("labelled_members_total", "sampled_members", "rows", "cohorts", "date_ranges")}, indent=2))
    print(f"Wrote Parquet + manifest.json to {a.out}")


if __name__ == "__main__":
    main()
