import json
import os
from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive"]
FALLBACK_FOLDER_NAME = "Pravaah_Bouncy_Store"
_ID_ALIAS: dict[str, str] = {}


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
                "Missing OAuth secrets. Set GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET, and GDRIVE_REFRESH_TOKEN."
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


def resolve_target_folder(service, folder_id: str) -> str:
    clean_id = (folder_id or "").strip()
    if clean_id:
        try:
            meta = (
                service.files()
                .get(fileId=clean_id, fields="id, name, trashed, capabilities(canAddChildren)")
                .execute()
            )
            if not meta.get("trashed") and meta.get("capabilities", {}).get("canAddChildren", True):
                return clean_id
            print(f"[Drive] Folder {clean_id} is trashed or not writable; switching to fallback folder.")
        except HttpError as err:
            print(f"[Drive] Cannot access BOUNCY_DRIVE_FOLDER_ID '{clean_id}' ({err.resp.status}); using fallback folder.")

    query = (
        f"name = '{FALLBACK_FOLDER_NAME}' "
        "and mimeType = 'application/vnd.google-apps.folder' "
        "and trashed = false"
    )
    existing = service.files().list(q=query, pageSize=5, fields="files(id, name)").execute().get("files", [])
    if existing:
        chosen = existing[0]["id"]
        print(f"[Drive] Using existing fallback folder '{FALLBACK_FOLDER_NAME}' ({chosen}).")
        return chosen

    created = (
        service.files()
        .create(
            body={"name": FALLBACK_FOLDER_NAME, "mimeType": "application/vnd.google-apps.folder"},
            fields="id, name",
        )
        .execute()
    )
    chosen = created["id"]
    print(f"[Drive] Created folder '{FALLBACK_FOLDER_NAME}' with ID: {chosen} (save this as BOUNCY_DRIVE_FOLDER_ID).")
    return chosen


def upload_video(file_path: str, folder_id: str, file_name: str | None = None) -> dict:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Rendered video not found on disk: {file_path}")

    service = get_drive_service()
    target_folder = resolve_target_folder(service, folder_id)
    target_name = file_name or os.path.basename(file_path)
    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print(f"[Drive] Uploading '{target_name}' ({size_mb:.2f} MB) to folder '{target_folder}'...")

    metadata = {
        "name": target_name,
        "parents": [target_folder],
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
    print(f"[Drive] Upload complete -> file_id={created.get('id')}, link={created.get('webViewLink')}")
    return created


def check_stockpile(folder_id: str) -> dict:
    service = get_drive_service()
    target_folder = resolve_target_folder(service, folder_id)
    query = (
        f"'{target_folder}' in parents "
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


def _stream_to_disk(service, target_id: str, dest_path: str) -> str:
    request = service.files().get_media(fileId=target_id)
    with open(dest_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    return dest_path


def download_video(file_id: str, dest_path: str) -> str:
    service = get_drive_service()
    raw_id = (file_id or "").strip()
    clean_id = _ID_ALIAS.get(raw_id, raw_id)

    if clean_id:
        try:
            return _stream_to_disk(service, clean_id, dest_path)
        except HttpError as err:
            if err.resp.status != 404:
                raise
            print(f"[Drive] file_id '{clean_id}' returned 404; searching by video filename...")

    env_vid = os.environ.get("INPUT_VIDEO_ID", "").strip()
    if env_vid:
        inferred_name = env_vid if env_vid.endswith(".mp4") else f"{env_vid}.mp4"
    else:
        base = os.path.basename(dest_path or "")
        inferred_name = base if base.endswith(".mp4") else ""

    if inferred_name:
        target_folder = resolve_target_folder(service, os.environ.get("BOUNCY_DRIVE_FOLDER_ID", ""))
        safe_name = inferred_name.replace("'", "\\'")
        query = (
            f"'{target_folder}' in parents "
            f"and name = '{safe_name}' "
            "and mimeType = 'video/mp4' "
            "and trashed = false"
        )
        matches = (
            service.files()
            .list(q=query, orderBy="createdTime desc", pageSize=5, fields="files(id, name)")
            .execute()
            .get("files", [])
        )
        if matches:
            resolved_id = matches[0]["id"]
            if raw_id:
                _ID_ALIAS[raw_id] = resolved_id
            print(f"[Drive] Resolved '{inferred_name}' -> file_id={resolved_id}")
            return _stream_to_disk(service, resolved_id, dest_path)

    raise FileNotFoundError(
        f"Video not found on Drive (file_id='{clean_id}', inferred_name='{inferred_name}')"
    )


def make_public_temp_url(file_id: str) -> str:
    service = get_drive_service()
    raw_id = file_id.strip()
    clean_id = _ID_ALIAS.get(raw_id, raw_id)
    service.permissions().create(
        fileId=clean_id,
        body={"type": "anyone", "role": "reader"},
        fields="id",
    ).execute()
    return f"https://drive.google.com/uc?export=download&id={clean_id}"


def revoke_public_temp_url(file_id: str) -> bool:
    service = get_drive_service()
    raw_id = file_id.strip()
    clean_id = _ID_ALIAS.get(raw_id, raw_id)
    perms = service.permissions().list(fileId=clean_id, fields="permissions(id, type)").execute().get("permissions", [])
    for perm in perms:
        if perm.get("type") == "anyone":
            service.permissions().delete(fileId=clean_id, permissionId=perm["id"]).execute()
    return True


def delete_file(file_id: str) -> bool:
    service = get_drive_service()
    raw_id = file_id.strip()
    clean_id = _ID_ALIAS.get(raw_id, raw_id)
    service.files().delete(fileId=clean_id).execute()
    return True