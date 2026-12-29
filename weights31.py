"""Reconstruct the trained checkpoint from the Git checkout."""
import base64, hashlib, json
from pathlib import Path

root = Path(__file__).resolve().parent
data = base64.b64decode((root / "weights31.txt").read_bytes())
meta = json.loads((root / "31.json").read_text())
if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
    raise ValueError("checkpoint integrity check failed")
(root / "31.bin").write_bytes(data)
