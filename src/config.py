"""Central settings. Every other module reads paths, constants and MQTT details from here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "city_day.csv"
PROC_DIR = ROOT / "data" / "processed"
ALL_FEATURES_CSV = PROC_DIR / "all_cities_features.csv"
BLR_FEATURES_CSV = PROC_DIR / "bengaluru_features.csv"
LIVE_DIR = ROOT / "data" / "live"
MODEL_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "report" / "assets"

CITY = "Bengaluru"
RANDOM_STATE = 42

# Pollutant columns we keep. Benzene, Toluene and Xylene are dropped: they are
# sparse (Xylene is 62% missing overall and 100% missing for Bengaluru), and
# forward-filling that much would invent data. AQI_Bucket is dropped because it
# is just a label made from AQI (keeping it would leak the answer).
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]
FFILL_LIMIT = 3          # never carry a stale pollutant value more than 3 readings (rows, not calendar days)

# Chronological split: the latest 20% of dates are the final hold-out test set.
TEST_FRACTION = 0.20

# ---- MQTT (all overridable by environment variables, so a hosted broker works unchanged) ----
MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_TLS = os.environ.get("MQTT_TLS", "0") == "1"
MQTT_USER = os.environ.get("MQTT_USER")
MQTT_PASS = os.environ.get("MQTT_PASS")
QOS = 1


def topic(city, kind):
    """Topic name, e.g. topic("Bengaluru", "raw") -> "aqi/bengaluru/raw"."""
    return f"aqi/{city.lower()}/{kind}"
