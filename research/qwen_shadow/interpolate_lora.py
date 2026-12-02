"""Create a versioned linear interpolation between two compatible LoRA adapters."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-adapter", type=Path, required=True)
    parser.add_argument("--candidate-adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    args = parser.parse_args()
    if not 0.0 < args.alpha < 1.0:
        parser.error("--alpha must be strictly between 0 and 1")
    if args.output.exists():
        parser.error("--output must not already exist")

    from safetensors.torch import load_file, save_file

    base_model = args.base_adapter / "adapter_model.safetensors"
    candidate_model = args.candidate_adapter / "adapter_model.safetensors"
    base = load_file(base_model, device="cpu")
    candidate = load_file(candidate_model, device="cpu")
    if set(base) != set(candidate):
        raise ValueError("adapter tensor keys differ")
    interpolated = {}
    for key in base:
        if base[key].shape != candidate[key].shape:
            raise ValueError(f"adapter tensor shape differs for {key}")
        dtype = base[key].dtype
        interpolated[key] = (
            base[key].float()
            + args.alpha * (candidate[key].float() - base[key].float())
        ).to(dtype)

    adapter_dir = args.output / "adapter"
    adapter_dir.mkdir(parents=True)
    for source in args.base_adapter.iterdir():
        if source.name == "adapter_model.safetensors" or not source.is_file():
            continue
        shutil.copy2(source, adapter_dir / source.name)
    output_model = adapter_dir / "adapter_model.safetensors"
    save_file(interpolated, output_model, metadata={"format": "pt"})

    base_manifest_path = args.base_adapter.parent / "manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": base_manifest["schema_version"],
        "status": "candidate",
        "horizon": base_manifest["horizon"],
        "teacher_model_sha256": base_manifest["teacher_model_sha256"],
        "base_adapter": str(args.base_adapter.resolve()),
        "base_adapter_sha256": _sha256(base_model),
        "candidate_adapter": str(args.candidate_adapter.resolve()),
        "candidate_adapter_sha256": _sha256(candidate_model),
        "alpha": args.alpha,
        "adapter_sha256": _sha256(output_model),
        "limitations": [
            "weight interpolation is an offline candidate and not deployment evidence",
            "promotion requires held-out and native closed-loop evaluation",
        ],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
