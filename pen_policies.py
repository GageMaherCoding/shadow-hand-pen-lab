"""Locate and validate the saved policies reused across benchmarks."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


REPLICATION = Path(__file__).resolve().parent / "eureka-comparison" / "multi-seed"


@dataclass(frozen=True)
class Policy:
    seed: int
    treatment: str
    path: Path


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def replication_policies() -> list[Policy]:
    manifest = json.loads((REPLICATION / "checkpoint-hashes.json").read_text(encoding="utf-8"))
    policies = []
    for checkpoint in manifest["selected_checkpoints"]:
        seed = checkpoint["training_seed"]
        treatment = checkpoint["reward"]
        path = REPLICATION / "checkpoints" / f"seed-{seed}" / f"{treatment}.zip"
        if digest(path) != checkpoint["sha256"]:
            raise ValueError(f"{path} differs from the frozen replication checkpoint.")
        policies.append(Policy(seed, treatment, path))
    return policies
