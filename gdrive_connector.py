import json
import os
from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive"]


def _load_local_dotenv():
    env_path = Path(".env")
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def get_drive_service():
    _load_local_dotenv()

    token_json_raw = os.environ.get("GDRIVE_TOKEN_JSON", "").strip()
    if token_json_raw:
        creds = Credentials.from_authorized_user_info(json.loads(token_json_raw), SCOPES)
    else:
        client_id = os.environ.get("GDRIVE_CLIENT_ID", "").strip()
        client_secret = os.environ.get("GDRIVE_CLIENT_SECRET", "").strip()
        refresh_token = os.environ.get("GDRIVE_REFRESH_TOKEN", "").strip()

        if not (client_id and client_secret and refresh_token):
            raise RuntimeError(
                "Missing OAuth credentials. Set GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET, and GDRIVE_REFRESH_TOKEN."
            )

        creds = Credentials(
            token=None,
            refresh_token=refresh_token,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=client_id,
            client_secret=client_secret,
            scopes=SCOPES,
        )

    if not creds.valid:
        creds.refresh(Request())

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def upload_video(file_path: str, folder_id: str, file_name: str | None = None) -> dict:
    service = get_drive_service()
    target_name = file_name or os.path.basename(file_path)

    metadata = {
        "name": target_name,
        "parents": [folder_id.strip()],
    }
    media = MediaFileUpload(file_path, mimetype="video/mp4", resumable=True)

    created = (
        service.files()
        .create(
            body=metadata,
            media_body=media,
            fields="id, name, webViewLink, createdTime",
        )
        .execute()
    )
    return created


def check_stockpile(folder_id: str) -> dict:
    service = get_drive_service()
    query = (
        f"'{folder_id.strip()}' in parents "
        "and mimeType = 'video/mp4' "
        "and trashed = false"
    )
    resp = (
        service.files()
        .list(
            q=query,
            orderBy="createdTime asc",
            pageSize=100,
            fields="files(id, name, createdTime, webViewLink)",
        )
        .execute()
    )
    files = resp.get("files", [])
    return {
        "count": len(files),
        "files": files,
    }


def download_video(file_id: str, dest_path: str) -> str:
    service = get_drive_service()
    request = service.files().get_media(fileId=file_id.strip())
    with open(dest_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    return dest_path


def delete_file(file_id: str) -> bool:
    service = get_drive_service()
    service.files().delete(fileId=file_id.strip()).execute()
    return True