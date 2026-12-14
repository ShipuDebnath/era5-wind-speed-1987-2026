"""Current anemometer height of each NDBC buoy, from its NDBC station page."""
import re, subprocess, time, pandas as pd
ids = pd.read_csv("outputs/tables/E_ndbc_validation.csv", dtype={"id": str}).id.tolist()
rows = []
for sid in ids:
    h = None
    for _ in range(3):
        r = subprocess.run(["curl", "-s", "--max-time", "60", f"https://www.ndbc.noaa.gov/station_page.php?station={sid.lower()}"],
                           capture_output=True, text=True, errors="ignore")
        m = re.search(r"Anemometer height:</b>\s*([\d.]+)\s*m", r.stdout)
        if m: h = float(m.group(1)); break
        if r.stdout: break
        time.sleep(5)
    rows.append({"id": sid, "anemometer_height_m": h}); time.sleep(1)
pd.DataFrame(rows).to_csv("data/validation/ndbc_anemometer_heights.csv", index=False)
print(pd.DataFrame(rows).anemometer_height_m.describe())
