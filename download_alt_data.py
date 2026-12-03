import os
import json
import requests
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALT_DIR = os.path.join(BASE_DIR, "data", "events", "alt")

def fetch_open_meteo_weather():
    """Fetch 2023-2026 daily weather for key global economic/energy/shipping hubs."""
    hubs = {
        "Houston_Energy": (29.76, -95.37),
        "Rotterdam_Port": (51.92, 4.48),
        "Singapore_Port": (1.29, 103.85),
        "Iowa_Agri": (41.88, -93.10),
    }
    frames = {}
    for name, (lat, lon) in hubs.items():
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={lat}&longitude={lon}&start_date=2023-01-01&end_date=2026-11-30"
            f"&daily=temperature_2m_mean,precipitation_sum,wind_speed_10m_max&timezone=UTC"
        )
        print(f"Fetching Open-Meteo Weather for {name}...")
        r = requests.get(url, timeout=30).json()
        d = r.get("daily", {})
        if "time" in d:
            df = pd.DataFrame({
                "Date": pd.to_datetime(d["time"]),
                f"{name}_Temp": d["temperature_2m_mean"],
                f"{name}_Precip": d["precipitation_sum"],
                f"{name}_WindMax": d["wind_speed_10m_max"],
            }).set_index("Date")
            frames[name] = df
    weather_df = pd.concat(frames.values(), axis=1).sort_index()
    out = os.path.join(ALT_DIR, "weather_global_hubs.csv")
    weather_df.to_csv(out)
    print(f"Saved Weather ({len(weather_df)} days) to {out}")
    return weather_df

def fetch_marine_vessel_conditions():
    """Fetch 2023-2026 daily marine wave height at major maritime chokepoints (vessel movement proxy)."""
    chokepoints = {
        "Suez_Canal": (30.58, 32.27),
        "Malacca_Strait": (2.50, 101.20),
        "Panama_Canal": (9.08, -79.68),
    }
    frames = {}
    for name, (lat, lon) in chokepoints.items():
        url = (
            f"https://marine-api.open-meteo.com/v1/marine?"
            f"latitude={lat}&longitude={lon}&start_date=2023-01-01&end_date=2026-11-30"
            f"&daily=wave_height_max&timezone=UTC"
        )
        print(f"Fetching Open-Meteo Marine (Vessel/Chokepoint) for {name}...")
        r = requests.get(url, timeout=30).json()
        d = r.get("daily", {})
        if "time" in d:
            df = pd.DataFrame({
                "Date": pd.to_datetime(d["time"]),
                f"{name}_WaveMax": d["wave_height_max"],
            }).set_index("Date")
            frames[name] = df
    marine_df = pd.concat(frames.values(), axis=1).sort_index()
    out = os.path.join(ALT_DIR, "marine_chokepoints.csv")
    marine_df.to_csv(out)
    print(f"Saved Marine/Vessel Chokepoints ({len(marine_df)} days) to {out}")
    return marine_df

def fetch_nasa_eonet_satellite():
    """Fetch NASA EONET satellite-detected natural events (wildfires, storms, floods)."""
    url = "https://eonet.gsfc.nasa.gov/api/v3/events?limit=500&status=all"
    print("Fetching NASA EONET Satellite Natural Events...")
    try:
        r = requests.get(url, timeout=30).json()
        events = r.get("events", [])
        rows = []
        for ev in events:
            cats = [c["title"] for c in ev.get("categories", [])]
            geom = ev.get("geometry", [])
            if geom:
                dt = geom[0].get("date", "")[:10]
                rows.append({"Date": dt, "Title": ev.get("title"), "Category": ",".join(cats)})
        df = pd.DataFrame(rows)
        out = os.path.join(ALT_DIR, "nasa_eonet_satellite_events.csv")
        df.to_csv(out, index=False)
        print(f"Saved {len(df)} NASA EONET satellite events to {out}")
        return df
    except Exception as e:
        print(f"NASA EONET skipped: {e}")
        return pd.DataFrame()

def fetch_opensky_planes():
    """Fetch live OpenSky Network global aircraft movement snapshot."""
    url = "https://opensky-network.org/api/states/all"
    print("Fetching OpenSky Network live plane movements...")
    try:
        r = requests.get(url, timeout=20).json()
        states = r.get("states", []) or []
        df = pd.DataFrame(states, columns=[
            "icao24", "callsign", "origin_country", "time_position", "last_contact",
            "longitude", "latitude", "baro_altitude", "on_ground", "velocity",
            "true_track", "vertical_rate", "sensors", "geo_altitude", "squawk",
            "spi", "position_source"
        ])
        out = os.path.join(ALT_DIR, "opensky_live_planes.csv")
        df.to_csv(out, index=False)
        print(f"Saved {len(df)} live aircraft states to {out}")
    except Exception as e:
        print(f"OpenSky snapshot skipped: {e}")

def main():
    os.makedirs(ALT_DIR, exist_ok=True)
    w_df = fetch_open_meteo_weather()
    m_df = fetch_marine_vessel_conditions()
    fetch_nasa_eonet_satellite()
    fetch_opensky_planes()

    # Combine daily weather + marine into alt_events_daily.csv
    alt = w_df.join(m_df, how="outer").sort_index().ffill()
    alt_out = os.path.join(BASE_DIR, "data", "events", "alt_events_daily.csv")
    alt.to_csv(alt_out)
    print(f"\nSaved combined daily Alt-Data ({len(alt)} days, {alt.shape[1]} features) to {alt_out}")

if __name__ == "__main__":
    main()
