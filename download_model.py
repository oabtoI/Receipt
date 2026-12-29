"""Gets the trained model while Vercel builds the online demo. You don't need this on your own computer.

The model is too big for GitHub, so it is uploaded once to a private Vercel Blob store, as risk.onnx.
Vercel fills in both environment variables when that store is connected to the project.
https://vercel.com/docs/vercel-blob/private-storage#accessing-without-the-sdk
"""

import os
import shutil
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MODEL_FILE = Path("models/risk.onnx")  # where app/risk.py looks for it


def main():
    store = os.environ.get("BLOB_STORE_ID")
    token = os.environ.get("VERCEL_OIDC_TOKEN")
    if not store or not token:
        sys.exit("No model yet: connect a private Blob store with risk.onnx in it to this project.")
    address = f"https://{store.removeprefix('store_').lower()}.private.blob.vercel-storage.com/risk.onnx"
    MODEL_FILE.parent.mkdir(exist_ok=True)
    try:
        with urlopen(Request(address, headers={"Authorization": f"Bearer {token}"})) as response:
            with MODEL_FILE.open("wb") as file:
                shutil.copyfileobj(response, file)
            expected = int(response.headers["Content-Length"])
    except HTTPError as error:
        sys.exit(f"Could not download risk.onnx from the Blob store: {error}")
    if MODEL_FILE.stat().st_size != expected:
        sys.exit("The download of risk.onnx stopped early. Deploy again.")
    print(f"Downloaded {MODEL_FILE} ({expected / 1_000_000:.0f} MB)")


if __name__ == "__main__":
    main()
