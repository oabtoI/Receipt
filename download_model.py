"""Gets the trained model while Vercel builds the online demo. You don't need this on your own computer.

The model is too big for GitHub, so it is uploaded once to a private Vercel Blob store, as risk.onnx.
Vercel fills in both environment variables when that store is connected to the project.
https://vercel.com/docs/vercel-blob/private-storage#accessing-without-the-sdk

On the free plan our own files must fit in 225 MB, and the model is 500 MB. So this also shrinks it to
about 140 MB: the weights are stored in 8 bits instead of 32, and app/risk.py turns them back when the
app starts. That rounds them a little, so scores can differ slightly from the model on your computer.
"""

import os
import shutil
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

MODEL_FILE = Path("models/risk.onnx")
# Where app/risk.py looks for the small version: the network without its weights, and the weights.
SMALL_MODEL_FILE = Path("models/risk-small.onnx")
SMALL_WEIGHTS_FILE = Path("models/risk-small.npz")
BLOCK = 16  # every 16 weights share one scale


def shrink() -> None:
    """Replace the model by its small version."""
    model = onnx.load(MODEL_FILE)
    small = {}
    for tensor in model.graph.initializer:
        # The big tables of weights. The rest is small, so it stays in the model unchanged.
        if tensor.data_type != TensorProto.FLOAT or len(tensor.dims) != 2 or tensor.dims[1] % BLOCK:
            continue
        weights = numpy_helper.to_array(tensor)
        blocks = weights.reshape(len(weights), -1, BLOCK)
        # The largest weight of a block becomes 127 or -127, and the others are rounded to fit.
        scales = (abs(blocks).max(axis=2, keepdims=True) / 127).astype(np.float16)
        scales[scales == 0] = 1e-7  # so a block of zeros doesn't divide by zero
        small[f"{tensor.name}/values"] = (blocks / scales.astype(np.float32)).round().clip(-127, 127).astype(np.int8)
        small[f"{tensor.name}/scales"] = scales
        # Tell the network that these weights come from somewhere else.
        tensor.ClearField("raw_data")
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in {"location": "app/risk.py", "offset": "0", "length": str(weights.nbytes)}.items():
            tensor.external_data.add(key=key, value=value)
    onnx.save(model, SMALL_MODEL_FILE)
    np.savez(SMALL_WEIGHTS_FILE, **small)
    MODEL_FILE.unlink()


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
    shrink()
    print(f"Shrunk it to {SMALL_WEIGHTS_FILE.stat().st_size / 1_000_000:.0f} MB")


if __name__ == "__main__":
    main()
