"""Checkpoint and manifest manager for Option A (legacy) and Option B (PopSAN+MAPPO) weights."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


INDEX_FILENAME = "index.json"


def _ensure_weights_dir(weights_dir: str | Path) -> Path:
    path = Path(weights_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _index_path(weights_dir: str | Path) -> Path:
    return Path(weights_dir) / INDEX_FILENAME


def _save_index(entries: List[Dict[str, Any]], weights_dir: str | Path) -> None:
    wdir = _ensure_weights_dir(weights_dir)
    with (_index_path(wdir)).open("w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


def load_index(weights_dir: str | Path = "weights") -> List[Dict[str, Any]]:
    """Load the weights/index.json manifest, returning an empty list if missing."""
    wdir = _ensure_weights_dir(weights_dir)
    idx_file = _index_path(wdir)
    if not idx_file.exists():
        return []
    with idx_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {idx_file}, got {type(data).__name__}")
    return data


def migrate_legacy_option_a(
    src_path: str | Path = "best_snn_weights.pt",
    weights_dir: str | Path = "weights",
) -> Optional[Dict[str, Any]]:
    """Copy legacy Option A weights into weights/ without deleting the source, and index as version 0."""
    src = Path(src_path)
    if not src.exists():
        return None

    wdir = _ensure_weights_dir(weights_dir)
    entries = load_index(wdir)

    for entry in entries:
        if entry.get("stage") == "option_a_legacy" and entry.get("version") == 0:
            return entry

    now = datetime.now()
    ts_slug = now.strftime("%Y%m%d_%H%M%S")
    ts_iso = now.isoformat(timespec="seconds")
    dst = wdir / f"option_a_legacy_{ts_slug}.pt"
    shutil.copy2(src, dst)

    fitness: Optional[float] = None
    try:
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "best_fitness" in ckpt:
            fitness = float(ckpt["best_fitness"])
    except Exception:
        fitness = None

    entry: Dict[str, Any] = {
        "version": 0,
        "timestamp": ts_iso,
        "stage": "option_a_legacy",
        "fitness": fitness,
        "unseen_deliv_rate": None,
        "unseen_collisions": None,
        "path": str(dst),
        "notes": f"Migrated from {src}",
    }
    entries.append(entry)
    _save_index(entries, wdir)
    return entry


def save_option_b_checkpoint(
    actor: Optional[torch.nn.Module],
    critic: Optional[torch.nn.Module],
    config: Any,
    stage: str,
    fitness: Optional[float],
    unseen_deliv_rate: Optional[float],
    unseen_collisions: Optional[int],
    notes: str = "",
    weights_dir: str | Path = "weights",
) -> Dict[str, Any]:
    """Save an Option B checkpoint with auto-incrementing version and update weights/index.json."""
    wdir = _ensure_weights_dir(weights_dir)
    entries = load_index(wdir)

    existing_versions = [
        int(e["version"]) for e in entries if isinstance(e.get("version"), int) and e["version"] >= 1
    ]
    version = (max(existing_versions) + 1) if existing_versions else 1

    now = datetime.now()
    ts_slug = now.strftime("%Y%m%d_%H%M%S")
    ts_iso = now.isoformat(timespec="seconds")
    dst = wdir / f"option_b_v{version}_{ts_slug}.pt"

    if is_dataclass(config) and not isinstance(config, type):
        serialized_config: Any = asdict(config)
    else:
        serialized_config = config

    payload = {
        "version": version,
        "timestamp": ts_iso,
        "stage": stage,
        "fitness": fitness,
        "unseen_deliv_rate": unseen_deliv_rate,
        "unseen_collisions": unseen_collisions,
        "notes": notes,
        "config": serialized_config,
        "actor_state_dict": actor.state_dict() if actor is not None else None,
        "critic_state_dict": critic.state_dict() if critic is not None else None,
    }
    torch.save(payload, dst)

    entry: Dict[str, Any] = {
        "version": version,
        "timestamp": ts_iso,
        "stage": stage,
        "fitness": fitness,
        "unseen_deliv_rate": unseen_deliv_rate,
        "unseen_collisions": unseen_collisions,
        "path": str(dst),
        "notes": notes,
    }
    entries.append(entry)
    _save_index(entries, wdir)
    return entry


def get_latest_option_b(weights_dir: str | Path = "weights") -> Optional[Dict[str, Any]]:
    """Return the index entry for the highest-version Option B checkpoint, or None."""
    entries = load_index(weights_dir)
    option_b = [
        e
        for e in entries
        if e.get("stage") != "option_a_legacy" and isinstance(e.get("version"), int) and e["version"] >= 1
    ]
    if not option_b:
        return None
    return max(option_b, key=lambda e: int(e["version"]))


def load_checkpoint(path: str | Path, device: str = "cuda") -> Dict[str, Any]:
    """Load a saved checkpoint onto the requested device (falling back to cpu if CUDA unavailable)."""
    target = "cpu" if (str(device).startswith("cuda") and not torch.cuda.is_available()) else device
    return torch.load(path, map_location=target, weights_only=False)
