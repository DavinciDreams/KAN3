"""Generate a JSON manifest for browser-based artifact viewing."""

from __future__ import annotations

import json
from datetime import datetime, UTC
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
MANIFEST = OUTPUTS / "artifact_manifest.json"


def classify_artifact(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "image"
    if suffix == ".gif":
        return "animation"
    if suffix == ".pt":
        return "checkpoint"
    if suffix == ".csv":
        return "data"
    return "other"


def describe_group(name: str) -> str:
    if name.startswith("kan_"):
        return "KAN demo artifacts"
    if name.startswith("kuramoto_kan_"):
        return "KAN trained on Kuramoto data"
    if name.startswith("kuramoto"):
        return "Kuramoto simulator artifacts"
    return "Generated artifact"


def build_manifest() -> dict:
    artifacts = []
    for path in sorted(OUTPUTS.glob("*")):
      if not path.is_file() or path.name == MANIFEST.name:
            continue
      stat = path.stat()
      artifacts.append(
            {
                "name": path.name,
                "path": f"outputs/{path.name}",
                "type": classify_artifact(path),
                "group": describe_group(path.stem),
                "size_bytes": stat.st_size,
                "modified_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
            }
        )

    return {
        "generated_utc": datetime.now(UTC).isoformat(),
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
