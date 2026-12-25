"""Keeps a Colab run's replaced checkpoints from filling Google Drive through its trash.

Files deleted through Colab's mounted Drive are moved to Drive's trash, and the trash counts against the quota until
it is emptied (by hand, or 30 days later). The trainer replaces a 4B checkpoint, about 25 GB, at every save, so a run
that deletes only through the mount leaves over 300 GB there. `purge` deletes for good the trashed items whose
parent is the run's checkpoint folder or one of its folders, and nothing else; `start` asks once for access to the
Drive API (Colab's prompt) and runs `purge` every few minutes in a background thread. If the API cannot be used it
says so and the run goes on, with the trash to be emptied by hand.
"""
from __future__ import annotations

import threading
import time

FOLDER = "application/vnd.google-apps.folder"


def _list(service, q):
    items, token = [], None
    while True:
        r = service.files().list(q=q, fields="nextPageToken, files(id, name, mimeType)", pageSize=1000,
                                 pageToken=token).execute()
        items += r.get("files", [])
        token = r.get("nextPageToken")
        if not token:
            return items


def folder_ids(service, path):
    """The Drive ids of the folders at `path` under My Drive (e.g. "meiteilon4b_ckpt"): none while a folder made
    through the mount has not reached Drive yet, and more than one if a name is repeated."""
    ids = ["root"]
    for name in path.strip("/").split("/"):
        ids = [h["id"] for p in ids
               for h in _list(service, f"name = '{name}' and '{p}' in parents and mimeType = '{FOLDER}' and trashed = false")]
    return ids


def purge(service, root_id):
    """Deletes for good every trashed item whose parent is root_id or a folder under it that is not in the trash,
    with what is inside it. Returns the number of items deleted."""
    n, todo = 0, [root_id]
    while todo:
        f = todo.pop()
        for it in _list(service, f"'{f}' in parents and trashed = true"):
            service.files().delete(fileId=it["id"]).execute()
            n += 1
        todo += [it["id"] for it in _list(service, f"'{f}' in parents and mimeType = '{FOLDER}' and trashed = false")]
    return n


_running = []


def start(path, every=600, log=print):
    """In Colab: purge the folder at `path` (under My Drive) now and then every `every` seconds. True if running."""
    if _running:   # the cell run again in the same runtime: one purging thread is enough
        return True
    try:
        from google.colab import auth

        auth.authenticate_user()
        from googleapiclient.discovery import build

        service = build("drive", "v3", cache_discovery=False)
        folder_ids(service, path)   # an API that cannot be used fails here, before the run starts
    except Exception as e:
        log(f"WARNING: the replaced checkpoints cannot be emptied from Drive's trash here ({e}). They take about 25 GB "
            "each: empty the trash during the run (drive.google.com, Trash), or have about 350 GB free.")
        return False

    def loop():
        told = False
        while True:
            try:
                roots = folder_ids(service, path)
                if not roots and not told:
                    log(f"[Drive trash: {path} is not on Drive yet; looking again every {every // 60} min]")
                    told = True
                n = sum(purge(service, r) for r in roots)
                if n:
                    log(f"[Drive trash: {n} replaced checkpoint item(s) deleted for good]")
            except Exception as e:   # the API failing must never stop the run
                log(f"[Drive trash: {e}]")
            time.sleep(every)

    _running.append(threading.Thread(target=loop, daemon=True))
    _running[0].start()
    return True
