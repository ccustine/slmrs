#!/usr/bin/env python3
"""Convert BAAI/bge-reranker-v2-m3 from SafeTensors to ONNX format.

Exports the reranker model using Hugging Face optimum, then copies the
tokenizer.json into the output directory so slmrs can load both at runtime.

Output: ~/.slmrs/models/bge-reranker-v2-m3/
  - model.onnx       (the exported ONNX graph)
  - tokenizer.json   (fast tokenizer for the reranker)

Usage:
    pip install optimum[exporters] onnx
    python scripts/convert_reranker.py
"""

import os
import shutil
import sys
from pathlib import Path


def check_dependencies():
    """Verify that optimum and its ONNX exporters are installed."""
    try:
        import optimum  # noqa: F401
        from optimum.exporters.onnx import main_export  # noqa: F401
    except ImportError:
        print("ERROR: optimum with ONNX exporters is not installed.")
        print()
        print("Install it with:")
        print("  pip install optimum[exporters] onnx")
        print()
        sys.exit(1)

    try:
        import onnx  # noqa: F401
    except ImportError:
        print("ERROR: the 'onnx' package is not installed.")
        print()
        print("Install it with:")
        print("  pip install optimum[exporters] onnx")
        print()
        sys.exit(1)


def find_tokenizer_in_cache(model_name: str) -> Path | None:
    """Locate tokenizer.json in the HuggingFace cache for the given model.

    The optimum export downloads the model into the HF cache but does not
    always copy tokenizer.json into the output directory. We search the
    standard cache locations to find it.
    """
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = hf_home / "hub"

    # HF cache layout: models--<org>--<name>/snapshots/<hash>/tokenizer.json
    safe_name = model_name.replace("/", "--")
    model_cache = hub_dir / f"models--{safe_name}"

    if not model_cache.exists():
        return None

    snapshots = model_cache / "snapshots"
    if not snapshots.exists():
        return None

    # Pick the most recently modified snapshot
    snapshot_dirs = sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for snap in snapshot_dirs:
        candidate = snap / "tokenizer.json"
        if candidate.exists():
            return candidate

    return None


def main():
    model_name = "BAAI/bge-reranker-v2-m3"
    output_dir = Path.home() / ".slmrs" / "models" / "bge-reranker-v2-m3"

    print("bge-reranker-v2-m3 ONNX Converter")
    print("==================================")
    print()

    # Step 1: check dependencies
    check_dependencies()

    from optimum.exporters.onnx import main_export

    # Step 2: create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    print()

    # Step 3: export to ONNX
    model_onnx = output_dir / "model.onnx"
    if model_onnx.exists():
        size_mb = model_onnx.stat().st_size / (1024 * 1024)
        print(f"model.onnx already exists ({size_mb:.1f}MB), re-exporting...")
        print()

    print(f"Exporting {model_name} to ONNX (this may take a few minutes)...")
    print()

    main_export(
        model_name_or_path=model_name,
        output=str(output_dir),
        task="text-classification",
    )

    print()

    # Step 4: copy tokenizer.json if not already in output dir
    tokenizer_dest = output_dir / "tokenizer.json"
    if not tokenizer_dest.exists():
        print("Looking for tokenizer.json in HuggingFace cache...")
        cached = find_tokenizer_in_cache(model_name)
        if cached:
            shutil.copy2(cached, tokenizer_dest)
            print(f"  Copied from {cached}")
        else:
            # Fall back to downloading it directly via transformers
            print("  Not found in cache, downloading via transformers...")
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(model_name)
                tokenizer.save_pretrained(str(output_dir))
                print("  Saved tokenizer files to output directory.")
            except Exception as e:
                print(f"  WARNING: Could not download tokenizer: {e}")
                print("  You may need to manually copy tokenizer.json to the output dir.")
    else:
        print("tokenizer.json already present in output directory.")

    print()

    # Step 5: verify the ONNX model loads
    print("Verifying ONNX model...")
    try:
        import onnx

        model = onnx.load(str(model_onnx))
        onnx.checker.check_model(model)
        print("  ONNX model validation: OK")
    except Exception as e:
        print(f"  WARNING: ONNX validation failed: {e}")
        print("  The model may still work at runtime, but this is unexpected.")

    print()

    # Step 6: print file sizes
    print("Files:")
    total_size = 0
    for f in sorted(output_dir.iterdir()):
        if f.is_file():
            size = f.stat().st_size
            total_size += size
            if size > 1_048_576:
                print(f"  {f.name:<30} {size / 1_048_576:.1f} MB")
            else:
                print(f"  {f.name:<30} {size / 1024:.1f} KB")

    print(f"  {'TOTAL':<30} {total_size / 1_048_576:.1f} MB")
    print()
    print("Done. The reranker model is ready for slmrs.")


if __name__ == "__main__":
    main()
