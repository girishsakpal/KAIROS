"""Ingestion test on tiny fake files that mirror the real KKBox column layout."""
import json

import pytest

pytest.importorskip("duckdb")
import duckdb  # noqa: E402

from src.ingest.kkbox_ingest import ingest, resolve  # noqa: E402

TX = "msno,payment_method_id,payment_plan_days,plan_list_price,actual_amount_paid,is_auto_renew,transaction_date,membership_expire_date,is_cancel\n"
LG = "msno,date,num_25,num_50,num_75,num_985,num_100,num_unq,total_secs\n"


def make_raw(tmp_path, n=50):
    raw = tmp_path / "raw"
    raw.mkdir()
    ids = [f"M{i:03d}=" for i in range(n)]
    (raw / "members_v3.csv").write_text(
        "msno,city,bd,gender,registered_via,registration_init_time\n"
        + "".join(f"{m},1,0,,7,2011091{i % 9}\n" for i, m in enumerate(ids)))
    (raw / "train.csv").write_text("msno,is_churn\n" + "".join(f"{m},{i % 5 == 0:d}\n" for i, m in enumerate(ids)))
    (raw / "train_v2.csv").write_text("msno,is_churn\n" + "".join(f"{m},{i % 4 == 0:d}\n" for i, m in enumerate(ids[:30])))
    row = "{m},41,30,129,129,1,2017020{d},2017030{d},0\n"
    (raw / "transactions.csv").write_text(TX + "".join(row.format(m=m, d=1) for m in ids) + row.format(m=ids[0], d=1))  # dup row
    (raw / "transactions_v2.csv").write_text(TX + "".join(row.format(m=m, d=2) for m in ids[:30]) + row.format(m="OTHER=", d=2))
    lg = "{m},2017020{d},8,4,0,1,21,18,6309.27\n"
    (raw / "user_logs.csv").write_text(LG + "".join(lg.format(m=m, d=1) for m in ids))
    # simulate 7-Zip extracting into a folder named like the file
    d = raw / "user_logs_v2.csv"
    d.mkdir()
    (d / "user_logs_v2.csv").write_text(LG + "".join(lg.format(m=m, d=2) for m in ids[:30]))
    return raw


def test_ingest_full_sample_and_dedupe(tmp_path):
    raw = make_raw(tmp_path)
    out = tmp_path / "out"
    m = ingest(raw, out, sample=10_000, seed=1)
    assert m["sampled_members"] == 50
    assert m["rows"]["members"] == 50
    assert m["rows"]["labels_cohort2"] == 30
    assert m["rows"]["transactions"] == 50 + 30  # duplicate row removed, non-sampled member excluded
    assert m["rows"]["user_logs"] == 50 + 30
    assert m["cohorts"]["cohort1"]["churn_rate"] == pytest.approx(0.2)
    assert m["date_ranges"]["user_logs"] == ["2017-02-01", "2017-02-02"]
    assert json.loads((out / "manifest.json").read_text())["seed"] == 1
    assert duckdb.sql(f"SELECT count(*) FROM '{out / 'members.parquet'}' WHERE gender IS NULL").fetchall()[0][0] == 50


def test_sample_is_deterministic_and_seed_sensitive(tmp_path):
    raw = make_raw(tmp_path, n=400)

    def ids(seed, name):
        out = tmp_path / name
        ingest(raw, out, sample=100, seed=seed)
        return set(r[0] for r in duckdb.sql(f"SELECT msno FROM '{out / 'members.parquet'}'").fetchall())

    a, b, c = ids(7, "a"), ids(7, "b"), ids(8, "c")
    assert a == b and a != c
    assert 50 <= len(a) <= 160


def test_missing_file_and_bad_header(tmp_path):
    raw = make_raw(tmp_path)
    assert resolve(raw, "user_logs_v2.csv").is_file()
    (raw / "train.csv").write_text("msno,wrong\nM000=,1\n")
    with pytest.raises(ValueError, match="missing columns"):
        ingest(raw, tmp_path / "o", sample=10, seed=1)
    (raw / "members_v3.csv").unlink()
    with pytest.raises(FileNotFoundError):
        ingest(raw, tmp_path / "o2", sample=10, seed=1)
