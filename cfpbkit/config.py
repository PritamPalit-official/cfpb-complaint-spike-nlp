"""Configuration and constants for the CFPB NLP spike detection pipeline."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DUCKDB_PATH = DATA_DIR / "cfpb_warehouse.duckdb"
SQL_PATH = ROOT_DIR / "sql" / "cfpb_warehouse.sql"
IMAGES_DIR = ROOT_DIR / "images"
ASSETS_DIR = ROOT_DIR / "assets"
SNAPSHOT_PATH = ASSETS_DIR / "readout_snapshot.json"

SEED = 42
DEFAULT_N_ROWS = 50_000
N_WEEKS = 26
BASE_START_DATE = "2026-01-05"  # Monday of Week 1

PRODUCTS = (
    "Credit card",
    "Digital lending / BNPL",
    "Checking or savings",
    "UPI / Money transfer",
)

PRODUCT_WEIGHTS = (0.32, 0.24, 0.26, 0.18)

CHANNELS = ("Web", "Referral", "Phone", "Postal mail", "Fax")
CHANNEL_WEIGHTS = (0.64, 0.19, 0.12, 0.04, 0.01)

US_STATES = ("CA", "TX", "FL", "NY", "IL", "PA", "OH", "GA", "NC", "NJ", "WA", "AZ")

SURGE_Z_THRESHOLD = 2.5
BASELINE_MAX_WEEK = 17  # Weeks 1-17 form the clean pre-outage baseline
TRAIN_MAX_WEEK = 20     # Chronological holdout: Train Weeks 1-20, Test Weeks 21-26
