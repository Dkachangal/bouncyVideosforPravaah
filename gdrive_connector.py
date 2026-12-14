#!/usr/bin/env python3
import argparse
import io
import json
import os
import sys
from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive"]


def get_drive_service():
    sa_json = os.environ.get("GDRIVE_SERVICE_ACCOUNT_JSON")
    if sa_json:
        info = json.loads(sa_json)
        creds = service_account.Credentials.from_service_account_info(info, scopes=SCOPES)
        return build("drive", "v3", credentials=creds)

    creds = Credentials(
        token=None,
        refresh_token=os.environ["GDRIVE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["GDRIVE_CLIENT_ID"],
        client_secret=os.environ["GDRIVE_CLIENT_SECRET"],
        scopes=SCOPES,
    )
    return build("drive", "v3", credentials=creds)


def upload_video(file_path: str, folder_id: str, remote_name: str | None = None) -> dict:
    service = get_drive_service()
    name = remote_name or os.path.basename(file_path)
    metadata = {"name": name, "parents": [folder_id]}
    media = MediaFileUpload(file_path, mimetype="video/mp4", resumable=True)
    return (
        service.files()
        .create(body=metadata, media_body=media, fields="id, name, webViewLink, size")
        .execute()
    )


def check_stockpile(folder_id: str, prefix: str = "bouncy_") -> dict:
    service = get_drive_service()
    query = (
        f"'{folder_id}' in parents and trashed = false "
        f"and mimeType = 'video/mp4' and name contains '{prefix}'"
    )
    res = (
        service.files()
        .list(
            q=query,
            fields="files(id, name, createdTime, size)",
            orderBy="createdTime asc",
            pageSize=100,
        )
        .execute()
    )
    files = res.get("files", [])
    for f in files:
        if "size" in f:
            f["size_mb"] = round(int(f["size"]) / (1024 * 1024), 2)
    return {"count": len(files), "files": files}


def download_video(file_id: str, out_path: str) -> dict:
    service = get_drive_service()
    meta = service.files().get(fileId=file_id, fields="id, name, size").execute()
    request = service.files().get_media(fileId=file_id)
    with io.FileIO(out_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    return {"id": meta["id"], "name": meta["name"], "saved_to": out_path}


def make_public_temp_url(file_id: str) -> str:
    """Grants temporary reader permission so Instagram Graph API can pull video_url."""
    service = get_drive_service()
    service.permissions().create(
        fileId=file_id,
        body={"type": "anyone", "role": "reader"},
    ).execute()
    return f"https://drive.google.com/uc?export=download&id={file_id}"


def delete_file(file_id: str) -> None:
    service = get_drive_service()
    service.files().delete(fileId=file_id).execute()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Google Drive connector for Bouncy Store Room")
    sub = ap.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("upload")
    up.add_argument("--file", required=True)
    up.add_argument("--name", default=None)
    up.add_argument("--folder", default=os.environ.get("BOUNCY_DRIVE_FOLDER_ID"))

    chk = sub.add_parser("check")
    chk.add_argument("--folder", default=os.environ.get("BOUNCY_DRIVE_FOLDER_ID"))
    chk.add_argument("--prefix", default="bouncy_")

    dl = sub.add_parser("download")
    dl.add_argument("--file-id", default=None, help="Omit to download oldest bouncy_*.mp4")
    dl.add_argument("--folder", default=os.environ.get("BOUNCY_DRIVE_FOLDER_ID"))
    dl.add_argument("--out", required=True)

    pub = sub.add_parser("public-url")
    pub.add_argument("--file-id", required=True)

    rm = sub.add_parser("delete")
    rm.add_argument("--file-id", required=True)

    args = ap.parse_args()
    if args.cmd == "upload":
        if not args.folder:
            sys.exit("Missing --folder or BOUNCY_DRIVE_FOLDER_ID")
        print(json.dumps(upload_video(args.file, args.folder, args.name), indent=2))
    elif args.cmd == "check":
        if not args.folder:
            sys.exit("Missing --folder or BOUNCY_DRIVE_FOLDER_ID")
        print(json.dumps(check_stockpile(args.folder, args.prefix), indent=2))
    elif args.cmd == "download":
        fid = args.file_id
        if not fid:
            if not args.folder:
                sys.exit("Missing --file-id or BOUNCY_DRIVE_FOLDER_ID")
            stock = check_stockpile(args.folder)
            if not stock["files"]:
                sys.exit("No bouncy_*.mp4 videos available in Drive Store Room")
            fid = stock["files"][0]["id"]
        print(json.dumps(download_video(fid, args.out), indent=2))
    elif args.cmd == "public-url":
        print(json.dumps({"file_id": args.file_id, "url": make_public_temp_url(args.file_id)}))
    elif args.cmd == "delete":
        delete_file(args.file_id)
        print(json.dumps({"deleted": args.file_id}))