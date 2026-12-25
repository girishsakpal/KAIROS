"""Force the CSV backend for every test run.

A developer's .env may point KAIROS_REPOSITORY / DATABASE_URL at the real
Supabase database; tests must never touch it (plan, section 15.3).
"""
import os

os.environ["KAIROS_REPOSITORY"] = "csv"
os.environ.pop("DATABASE_URL", None)
