"""Real ATL weather reports (METAR) for 2024 -> ../atc_godot/data/metar_atl_2024.json, for the Godot renderer.

Run from atc_sim/:  python scripts/build_atl_metar.py
Source: Iowa Environmental Mesonet ASOS archive (routine hourly METARs), local time America/New_York.
Each record: t (local time), wx (present-weather codes, e.g. "-RA BR", "+TSRA"), vis_m, cover (0 clear .. 1 overcast),
base_m (lowest cloud base), wind_kt, wind_dir.
"""
import io
import json
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parents[2] / "atc_godot" / "data" / "metar_atl_2024.json"
URL = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=ATL"
       "&data=wxcodes&data=vsby&data=skyc1&data=skyc2&data=skyc3&data=skyl1&data=sknt&data=drct"
       "&year1=2024&month1=1&day1=1&year2=2025&month2=1&day2=1&tz=America/New_York"
       "&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3")
COVER = {"CLR": 0.0, "SKC": 0.0, "NSC": 0.0, "FEW": 0.2, "SCT": 0.45, "BKN": 0.75, "OVC": 1.0, "VV": 1.0}


def main():
    r = requests.get(URL, headers={"User-Agent": "atc-sim-student-project"}, timeout=300)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), na_values=["M"], keep_default_na=False)
    cover = d[["skyc1", "skyc2", "skyc3"]].apply(lambda col: col.map(COVER)).max(axis=1).fillna(0.0)
    recs = [{"t": row.valid, "wx": "" if pd.isna(row.wxcodes) else str(row.wxcodes),
             "vis_m": round(float(row.vsby if pd.notna(row.vsby) else 10.0) * 1609.34),
             "cover": float(c), "base_m": round(float(row.skyl1) * 0.3048) if pd.notna(row.skyl1) else 3000,
             "wind_kt": int(row.sknt) if pd.notna(row.sknt) else 0, "wind_dir": int(row.drct) if pd.notna(row.drct) else 0}
            for row, c in zip(d.itertuples(), cover)]
    OUT.write_text(json.dumps(recs, separators=(",", ":")), encoding="utf-8")
    wx = pd.Series([x["wx"] for x in recs])
    print(f"{len(recs)} METARs -> {OUT.name}: rain {wx.str.contains('RA|DZ').sum()}, thunder {wx.str.contains('TS').sum()}, "
          f"fog/mist {wx.str.contains('FG|BR').sum()}, overcast {sum(x['cover'] >= 1 for x in recs)}")


if __name__ == "__main__":
    main()
