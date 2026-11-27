"""Bundled HAAP wire schemas."""
from importlib.resources import files
import json


def load_schema(name):
    if name not in ("affection_token", "conflict_dag", "agentrank_receipt"):
        raise ValueError("Unknown HAAP schema")
    return json.loads(files(__package__).joinpath(name+".schema.json").read_text(encoding="utf-8"))
