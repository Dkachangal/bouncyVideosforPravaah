#!/usr/bin/env python3
import datetime
import json
import os
import requests
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build


def sync_views() -> dict:
    cf_base = (
        f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CF_ACCOUNT_ID']}"
        f"/storage/kv/namespaces/{os.environ['CF_KV_NAMESPACE_ID']}/values/bouncy_history.json"
    )
    cf_headers = {"Authorization": f"Bearer {os.environ['CF_API_TOKEN']}"}
    r = requests.get(cf_base, headers=cf_headers, timeout=20)
    history = r.json() if r.status_code == 200 and r.text.strip() else []
    if not history:
        return {"updated": 0, "history": []}

    # 1. Batch-fetch YouTube Shorts views
    yt_ids = [item["yt_video_id"] for item in history if item.get("yt_video_id")]
    yt_stats = {}
    if yt_ids and os.environ.get("PAIR2_YT_REFRESH_TOKEN"):
        creds = Credentials(
            token=None,
            refresh_token=os.environ["PAIR2_YT_REFRESH_TOKEN"],
            token_uri="https://oauth2.googleapis.com/token",
            client_id=os.environ["PAIR2_YT_CLIENT_ID"],
            client_secret=os.environ["PAIR2_YT_CLIENT_SECRET"],
            scopes=["https://www.googleapis.com/auth/youtube.readonly"],
        )
        yt = build("youtube", "v3", credentials=creds)
        for i in range(0, len(yt_ids), 50):
            resp = yt.videos().list(part="statistics", id=",".join(yt_ids[i : i + 50])).execute()
            for v in resp.get("items", []):
                st = v.get("statistics", {})
                yt_stats[v["id"]] = {
                    "views": int(st.get("viewCount", 0)),
                    "likes": int(st.get("likeCount", 0)),
                }

    # 2. Fetch Instagram Reels plays/views
    ig_token = os.environ.get("PAIR2_IG_ACCESS_TOKEN", "")
    updated_count = 0
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for item in history:
        yid = item.get("yt_video_id")
        if yid and yid in yt_stats:
            item["yt_views"] = yt_stats[yid]["views"]
            item["yt_likes"] = yt_stats[yid]["likes"]

        ig_id = item.get("ig_media_id")
        if ig_id and ig_token:
            ig_res = requests.get(
                f"https://graph.facebook.com/v21.0/{ig_id}/insights",
                params={"metric": "plays,likes,comments,shares", "access_token": ig_token},
                timeout=20,
            ).json()
            for metric in ig_res.get("data", []):
                if metric.get("name") == "plays":
                    vals = metric.get("values", [])
                    if vals:
                        item["ig_views"] = int(vals[0].get("value", 0))

        item["total_views"] = int(item.get("yt_views", 0)) + int(item.get("ig_views", 0))
        if yid or ig_id:
            item["last_synced_utc"] = now_utc
            updated_count += 1

    requests.put(
        cf_base,
        headers={**cf_headers, "Content-Type": "text/plain"},
        data=json.dumps(history, ensure_ascii=True, indent=2),
        timeout=20,
    ).raise_for_status()

    return {"updated": updated_count, "history": history}


if __name__ == "__main__":
    print(json.dumps(sync_views(), indent=2))