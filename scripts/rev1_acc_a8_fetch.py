"""Download hourly SYNOP reports from the public OGIMET archive (one request per station and month, with pauses).
Usage: python -I rev1_acc_a8_fetch.py <out_dir>"""
import sys, time, urllib.request, calendar
from pathlib import Path
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
for st in ("47156", "47174"):
    for m in (8, 9, 10, 11, 12):
        f = OUT / f"{st}_2025{m:02d}.csv"
        if f.exists() and f.stat().st_size > 20000: print(f.name, "kept"); continue
        url = f"https://www.ogimet.com/cgi-bin/getsynop?block={st}&begin=2025{m:02d}010000&end=2025{m:02d}{calendar.monthrange(2025, m)[1]:02d}2300"
        for attempt in range(4):
            try:
                txt = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data client)"}), timeout=120).read().decode("ascii", "replace")
            except Exception as e: txt = f"ERROR {type(e).__name__}"
            n = sum(1 for l in txt.splitlines() if l.startswith(st + ","))
            if n > 400: f.write_text(txt); print(f.name, n, "reports", flush=True); break
            print(f.name, "attempt", attempt + 1, "->", n, "reports;", txt[:80].replace("\n", " "), flush=True); time.sleep(60)
        time.sleep(20)
