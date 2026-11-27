"""Locate pinned local assets without contacting a model registry."""
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
import os
from pathlib import Path

ASSETS = Path(__file__).with_name("assets")
PINS = {
    "v7": "33ec12003f47a02a5366d7489d02cfc383afa41248b02dc7da1c7d546d54bdd9",
    "v5": "800f0cfe1cd4c0841b8aa6a9950f2f2a333e091725144c788e15a3233e58c839",
}
SNAPSHOTS = {
    "0.8B": "da28692b5f139cb0ec58a356b437486b7dac7462",
    "2B": "674aaa7240b91e8012fcad5d791b7dfe5ba90207",
}


def backbone(size):
    override = os.getenv("AFFECT_HEART_BACKBONE" if size == "0.8B" else "AFFECT_HEART_GENERATOR")
    hub = Path(os.getenv("HF_HUB_CACHE", Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface"))/"hub"))
    path = Path(override).expanduser() if override else hub/f"models--mlx-community--Qwen3.5-{size}-4bit"/"snapshots"/SNAPSHOTS[size]
    if not (path/"model.safetensors").is_file():
        raise FileNotFoundError(f"Local Qwen3.5-{size}-4bit snapshot required: {path}")
    return path


@dataclass(frozen=True)
class Release:
    version: str
    weights: Path
    results: Path
    skipped: tuple

    def load(self):
        path = backbone("0.8B")
        module = import_module(f"._{self.version}", __package__)
        data = self.weights.read_bytes()
        if sha256(data).hexdigest() != PINS[self.version]:
            raise ValueError("weights changed after discovery")
        return module.Heart(BytesIO(data), path)


def discover(venture=None):
    explicit = venture or os.getenv("AFFECT_HEART_VENTURE")
    root = Path(explicit).expanduser() if explicit else Path(__file__).resolve().parents[3]
    checkout = explicit or any((root/f"heart_mini_{v}").is_dir() for v in PINS)
    skipped = []
    for version, pin in PINS.items():
        directory = root/f"heart_mini_{version}" if checkout else ASSETS/version
        weights = directory/"weights" if checkout else directory
        results = directory/"output" if checkout else directory
        try:
            config = json.loads((weights/"config.json").read_bytes())
            acceptance = json.loads((results/"acceptance.json").read_bytes())
            file = weights/"heads.npz"
            if not (config["weights_sha256"] == acceptance["weight_sha256"] == sha256(file.read_bytes()).hexdigest() == pin
                    and acceptance["checks"]["false_allow_zero"] is True):
                raise ValueError("unverified weights or false allows")
            return Release(version, file, results, tuple(skipped))
        except (OSError, ValueError, KeyError) as exc:
            skipped.append(f"{version}: {exc}")
    raise ValueError("No verified HEART release: " + " | ".join(skipped))
