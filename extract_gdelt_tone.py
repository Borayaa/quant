import os
import glob
import zipfile
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GDELT_DIR = os.path.join(BASE_DIR, "data", "events", "gdelt")
OUT_CSV = os.path.join(BASE_DIR, "data", "events", "gdelt_daily_tone.csv")

def parse_one_zip(zpath):
    fname = os.path.basename(zpath)
    date_str = fname[:8]  # YYYYMMDD
    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                # GKG col 15 is V2Tone (comma-separated: Tone,Pos,Neg,Polarity,ActivityRef,SelfRef,WordCount)
                df = pd.read_csv(f, sep="\t", header=None, usecols=[15], on_bad_lines="skip", encoding="utf-8", encoding_errors="ignore")
                tones = df[15].dropna().astype(str).str.split(",", n=1, expand=True)[0]
                tones = pd.to_numeric(tones, errors="coerce").dropna()
                if len(tones) > 0:
                    return (date_str, float(tones.mean()), int(len(tones)))
    except Exception:
        pass
    return None

def main():
    zfiles = sorted(glob.glob(os.path.join(GDELT_DIR, "*.gkg.csv.zip")))
    # Sample 1 file per 4 hours (~6 per day) for fast daily tone aggregation
    sampled = zfiles[::16]
    print(f"Found {len(zfiles)} GDELT GKG files. Sampling {len(sampled)} files across 2025-2026 for daily tone...")

    daily = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(parse_one_zip, p) for p in sampled]
        for f in as_completed(futs):
            res = f.result()
            if res is not None:
                d, t, cnt = res
                if d not in daily:
                    daily[d] = [0.0, 0]
                daily[d][0] += t * cnt
                daily[d][1] += cnt

    rows = []
    for d, (sum_t, cnt) in sorted(daily.items()):
        rows.append({"Date": pd.to_datetime(d, format="%Y%m%d"), "GDELT_TONE": sum_t / max(cnt, 1), "GDELT_ARTICLES": cnt})

    out_df = pd.DataFrame(rows).set_index("Date").sort_index()
    out_df.to_csv(OUT_CSV)
    print(f"Saved {len(out_df)} daily GDELT tone rows to {OUT_CSV}")

if __name__ == "__main__":
    main()
