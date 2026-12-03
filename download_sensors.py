import os
import requests
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SENSOR_DIR = os.path.join(BASE_DIR, "data", "events", "sensors")

def fetch_usgs_earthquakes():
    url = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=2025-01-01&minmagnitude=4.5&limit=5000"
    print("Fetching USGS Earthquakes (M4.5+)...")
    r = requests.get(url, timeout=30).json()
    rows = []
    for feat in r.get("features", []):
        p = feat.get("properties", {})
        g = feat.get("geometry", {}).get("coordinates", [None, None, None])
        rows.append({
            "time_ms": p.get("time"),
            "mag": p.get("mag"),
            "place": p.get("place"),
            "lon": g[0], "lat": g[1], "depth_km": g[2],
        })
    df = pd.DataFrame(rows)
    out = os.path.join(SENSOR_DIR, "usgs_earthquakes.csv")
    df.to_csv(out, index=False)
    print(f"  Saved {len(df)} earthquakes to {out}")

def fetch_usgs_water():
    # Mississippi River at Vicksburg, MS (07289000) & Columbia River (14105700)
    url = "https://waterservices.usgs.gov/nwis/iv/?format=json&sites=07289000,14105700&parameterCd=00060,00065&period=P30D"
    print("Fetching USGS Water/Hydrology (30-day instantaneous)...")
    r = requests.get(url, timeout=30).json()
    rows = []
    for ts in r.get("value", {}).get("timeSeries", []):
        site = ts["sourceInfo"]["siteCode"][0]["value"]
        param = ts["variable"]["variableCode"][0]["value"]
        for v in ts["values"][0]["value"]:
            rows.append({"site": site, "param": param, "dateTime": v["dateTime"], "value": v["value"]})
    df = pd.DataFrame(rows)
    out = os.path.join(SENSOR_DIR, "usgs_water_nwis.csv")
    df.to_csv(out, index=False)
    print(f"  Saved {len(df)} hydrology readings to {out}")

def fetch_noaa_ndbc_buoys():
    # Station 42001 (Mid Gulf of Mexico - Energy/Hurricane corridor)
    url = "https://www.ndbc.noaa.gov/data/realtime2/42001.txt"
    print("Fetching NOAA NDBC Buoy 42001 (Gulf of Mexico)...")
    r = requests.get(url, timeout=30)
    out = os.path.join(SENSOR_DIR, "noaa_ndbc_42001.txt")
    with open(out, "w") as f:
        f.write(r.text)
    print(f"  Saved {len(r.text.splitlines())} buoy rows to {out}")

def fetch_sensor_community():
    url = "https://data.sensor.community/static/v2/data.json"
    print("Fetching Sensor.Community global IoT air quality snapshot...")
    r = requests.get(url, timeout=30).json()
    rows = []
    for item in r[:2000]:
        loc = item.get("location", {})
        for sv in item.get("sensordatavalues", []):
            rows.append({
                "sensor_id": item.get("sensor", {}).get("id"),
                "lat": loc.get("latitude"),
                "lon": loc.get("longitude"),
                "country": loc.get("country"),
                "value_type": sv.get("value_type"),
                "value": sv.get("value"),
            })
    df = pd.DataFrame(rows)
    out = os.path.join(SENSOR_DIR, "sensor_community_iot.csv")
    df.to_csv(out, index=False)
    print(f"  Saved {len(df)} IoT sensor readings to {out}")

def main():
    os.makedirs(SENSOR_DIR, exist_ok=True)
    for fn in [fetch_usgs_earthquakes, fetch_usgs_water, fetch_noaa_ndbc_buoys, fetch_sensor_community]:
        try:
            fn()
        except Exception as e:
            print(f"  Skipped {fn.__name__}: {e}")

if __name__ == "__main__":
    main()
