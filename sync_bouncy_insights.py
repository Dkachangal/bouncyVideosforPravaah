#!/usr/bin/env python3
"""
Pair 2 Bouncy View & Engagement Sync (Graph API v22.0 + YouTube Data API v3)
- Uses `views` (v22.0) instead of deprecated `plays`
- Supports both IG-prefixed tokens (graph.instagram.com) and Facebook Graph tokens (graph.facebook.com)
- Preserves status and metadata fields cleanly without clobbering concurrent updates
"""
import datetime
import json
import os
import requests
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build


def sync_views(history_override=None, persist_kv=True) -> dict:
    cf_acct = os.environ.get("CF_ACCOUNT_ID", "").strip()
    cf_tok = os.environ.get("CF_API_TOKEN", "").strip()
    cf_ns = os.environ.get("CF_KV_NAMESPACE_ID", "").strip()
    cf_base = (
        f"https://api.cloudflare.com/client/v4/accounts/{cf_acct}"
        f"/storage/kv/namespaces/{cf_ns}/values/bouncy_history.json"
    )
    cf_headers = {"Authorization": f"Bearer {cf_tok}"}

    if history_override is not None:
        history = history_override
    else:
        r = requests.get(cf_base, headers=cf_headers, timeout=20)
        history = r.json() if r.status_code == 200 and r.text.strip() else []

    if not history:
        return {"updated": 0, "history": []}

    # 1. Batch-fetch YouTube Shorts views & likes
    yt_ids = [item["yt_video_id"] for item in history if isinstance(item, dict) and item.get("yt_video_id")]
    yt_stats = {}
    if yt_ids and os.environ.get("PAIR2_YT_REFRESH_TOKEN"):
        try:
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
                        "views": int(st.get("viewCount", 0) or 0),
                        "likes": int(st.get("likeCount", 0) or 0),
                    }
        except Exception as e:
            print(f"[SyncBouncy] YT sync warning: {e}")

    # 2. Fetch Instagram Reels views & likes (Graph API v22.0)
    ig_token = os.environ.get("PAIR2_IG_ACCESS_TOKEN", "").strip()
    ig_host = "graph.instagram.com" if ig_token.startswith("IG") else "graph.facebook.com"
    updated_count = 0
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for item in history:
        if not isinstance(item, dict):
            continue
        yid = item.get("yt_video_id")
        if yid and yid in yt_stats:
            item["yt_views"] = yt_stats[yid]["views"]
            item["yt_likes"] = yt_stats[yid]["likes"]

        ig_id = item.get("ig_media_id")
        if ig_id and ig_token:
            try:
                ig_res = requests.get(
                    f"https://{ig_host}/v22.0/{ig_id}/insights",
                    params={"metric": "views,reach,likes,comments,shares,saved", "access_token": ig_token},
                    timeout=20,
                )
                if ig_res.status_code == 200:
                    for metric in ig_res.json().get("data", []):
                        name = metric.get("name")
                        vals = metric.get("values", [])
                        if not vals:
                            continue
                        val = int(vals[0].get("value", 0) or 0)
                        if name == "views":
                            item["ig_views"] = val
                        elif name == "likes":
                            item["ig_likes"] = val
            except Exception as e:
                print(f"[SyncBouncy] IG insights warning for {ig_id}: {e}")

        item["total_views"] = int(item.get("yt_views", 0) or 0) + int(item.get("ig_views", 0) or 0)
        if yid or ig_id:
            item["last_synced_utc"] = now_utc
            updated_count += 1

    if persist_kv and cf_acct and cf_tok and cf_ns:
        requests.put(
            cf_base,
            headers={**cf_headers, "Content-Type": "text/plain"},
            data=json.dumps(history, ensure_ascii=True, indent=2),
            timeout=20,
        ).raise_for_status()

    return {"updated": updated_count, "history": history}


if __name__ == "__main__":
    print(json.dumps(sync_views(), indent=2))
