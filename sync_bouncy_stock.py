#!/usr/bin/env python3
"""
Pair 2 Bouncy Live Stock & Health Reconciler (Hand #7)
- Lists ACTUAL live MP4 files in Pair 2's Google Drive folder (BOUNCY_DRIVE_FOLDER_ID)
- Optionally deletes a corrupted/rejected Drive file when `trash_file_id` is passed
- Checks Pair 2 Drive auth health
- Reports exact live Drive file list back to Cloudflare Worker /callback so Worker reconciles
  bouncy_history.json atomically with ZERO KV race conditions!
"""
import argparse
import datetime
import json
import os
import requests

from gdrive_connector import check_stockpile, delete_file


def post_callback(payload: dict) -> None:
    worker_url = os.environ.get("WORKER_URL", "").strip().rstrip("/")
    secret = (os.environ.get("PRAVAAH_CALLBACK_SECRET") or os.environ.get("WORKER_SECRET") or "").strip()
    if not worker_url:
        print("[BouncyStockSync] WORKER_URL not configured; skipping callback.")
        return
    headers = {"Content-Type": "application/json"}
    if secret:
        headers["X-Pravaah-Secret"] = secret
        headers["Authorization"] = f"Bearer {secret}"
    r = requests.post(f"{worker_url}/callback", headers=headers, json=payload, timeout=65)
    print(f"[BouncyStockSync] Callback status={r.status_code} body={r.text[:260]}")
    if r.status_code >= 400:
        raise RuntimeError(f"Worker callback rejected ({r.status_code}): {r.text[:200]}")


def main():
    ap = argparse.ArgumentParser(description="Pair 2 Bouncy Google Drive Stock Reconciler")
    ap.add_argument("--trash-file-id", default=os.environ.get("INPUT_TRASH_FILE_ID", "").strip())
    ap.add_argument("--note", default=os.environ.get("INPUT_NOTE", "").strip())
    args = ap.parse_args()

    folder_id = os.environ.get("BOUNCY_DRIVE_FOLDER_ID", "").strip()
    trashed_id = ""
    drive_ok = False
    drive_error = ""
    live_files = []

    try:
        if args.trash_file_id:
            delete_file(args.trash_file_id)
            trashed_id = args.trash_file_id
            print(f"[BouncyStockSync] Deleted Drive file: {trashed_id}")

        stock = check_stockpile(folder_id)
        drive_ok = True
        for f in stock.get("files") or []:
            live_files.append({
                "drive_file_id": f.get("id", ""),
                "name": f.get("name", ""),
                "created_time": f.get("createdTime", ""),
                "web_view_link": f.get("webViewLink", ""),
            })
        print(f"[BouncyStockSync] Verified live Pair 2 Drive stockpile: {len(live_files)} MP4(s)")
    except Exception as exc:
        drive_error = str(exc)[:260]
        print(f"[BouncyStockSync ERROR] {drive_error}")

    payload = {
        "source": "bouncy-stock-sync",
        "hand": "bouncy_stock_sync",
        "pair": "pair2",
        "status": "ok" if drive_ok else "failed",
        "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stockpile_count": len(live_files),
        "drive_live_files": live_files,
        "trashed_file_id": trashed_id,
        "drive_ok": drive_ok,
        "error": drive_error,
        "note": args.note,
    }
    with open("bouncy_stock_sync.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    post_callback(payload)
    if not drive_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
