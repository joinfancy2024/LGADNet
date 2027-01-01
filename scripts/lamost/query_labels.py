#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Query LAMOST DR12 v1.0 LRS AFGK stellar parameters for MP sources by uid.

MP set: merged sources_uid with FE_H < -1 (is_mp).
Only these candidate uids are sent to the LAMOST web query endpoint.
"""
from __future__ import annotations
import argparse
import io
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import LAMOST_LRS_DIR, MERGED_UID_DIR  # noqa: E402

URL = "https://www.lamost.org/dr12/v1.0/table/stellar"
OUTDIR = LAMOST_LRS_DIR
OUT = OUTDIR / "lamost_lrs_stellar_by_mp_uid.csv.gz"
COLS = [
    "stellar.obsid", "stellar.uid", "stellar.ra", "stellar.dec",
    "stellar.teff", "stellar.logg", "stellar.feh", "stellar.snrg",
    "stellar.subclass",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=2000)
    ap.add_argument("--sleep", type=float, default=0.05)
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    src = pd.read_csv(MERGED_UID_DIR / "sources_uid.csv.gz",
                      usecols=["uid", "is_mp"], dtype={"uid": str})
    uids = src.loc[src["is_mp"].astype(bool), "uid"].dropna().drop_duplicates().tolist()
    print(f"MP candidate uids: {len(uids):,}", flush=True)

    sess = requests.Session()
    h = sess.get(URL, timeout=30).text
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', h).group(1)
    frames = []
    t0 = time.time()
    for i in range(0, len(uids), args.batch_size):
        block = uids[i:i + args.batch_size]
        data = [
            ("csrf_token", csrf), ("pos.type", "none"), ("output.fmt", "csv"),
            ("stellar.uid.operation", "in"), ("stellar.uid.textarea", "\n".join(block)),
        ] + [("showcol", c) for c in COLS]
        last = None
        for k in range(3):
            try:
                r = sess.post(URL + "/q", data=data, timeout=180)
                r.raise_for_status()
                last = None
                break
            except Exception as e:
                last = e
                time.sleep(2 * (k + 1))
        if last is not None:
            raise last
        txt = r.text.lstrip("\ufeff")
        if len(txt.splitlines()) > 1:
            frames.append(pd.read_csv(io.StringIO(txt), dtype={"uid": str, "obsid": str}))
        if (i // args.batch_size) % 20 == 0 or i + args.batch_size >= len(uids):
            print(f"  {min(i + args.batch_size, len(uids)):,}/{len(uids):,} "
                  f"rows={sum(len(x) for x in frames):,} elapsed={time.time()-t0:.1f}s", flush=True)
        time.sleep(args.sleep)

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)
    out.to_csv(OUT, index=False, compression="gzip")
    print("saved", OUT, "rows", len(out), "unique uid", out.uid.nunique(),
          "unique obsid", out.obsid.nunique(), "feh nonnull", int(out.feh.notna().sum()),
          flush=True)


if __name__ == "__main__":
    main()
