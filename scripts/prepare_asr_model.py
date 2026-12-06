# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "huggingface-hub>=0.30",
#   "ctranslate2>=4.5",
#   "transformers>=4.45,<5",
#   "torch>=2.4",
#   "accelerate>=1.0",
#   "safetensors>=0.4",
#   "protobuf>=4",
# ]
# ///
"""Download and convert the Egyptian code-switching Whisper model for CPU.

The fine-tuned checkpoint on Hugging Face is a Transformers Whisper model in
BF16. CTranslate2 int8 is roughly 2x smaller and substantially faster on a CPU,
which matters on an 8 GB laptop.

Usage:
    uv run scripts/prepare_asr_model.py
    uv run scripts/prepare_asr_model.py --skip-fallback
    uv run scripts/prepare_asr_model.py --download-only
    uv run scripts/prepare_asr_model.py --convert-only

Everything is written under data/models/ so the Hugging Face cache does not
grow on the system drive.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "data" / "models"
HF_HOME = MODELS_DIR / "hf"

PRIMARY_REPO = "mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching"
PRIMARY_DOWNLOAD_DIR = MODELS_DIR / "whisper-egyptian-source"
PRIMARY_CT2_DIR = MODELS_DIR / "whisper-large-v3-turbo-egyptian-ct2-int8"
FALLBACK_REPO = "Systran/faster-whisper-small"
FALLBACK_DIR = MODELS_DIR / "faster-whisper-small"

PRIMARY_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
]

COPY_FILES = [
    # CTranslate2 writes its own config.json, so do not copy the source one.
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
]


def human_bytes(value: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def set_low_priority() -> None:
    """Keep the laptop usable during a long conversion."""
    try:
        if sys.platform == "win32":
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS
            )
    except Exception:  # noqa: BLE001
        pass


def configure_environment() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def download_primary(force: bool = False) -> Path:
    from huggingface_hub import snapshot_download

    marker = PRIMARY_DOWNLOAD_DIR / "model.safetensors"
    if marker.exists() and not force:
        print(f"[download] primary model already present: {PRIMARY_DOWNLOAD_DIR}")
        print(f"           size: {human_bytes(dir_size(PRIMARY_DOWNLOAD_DIR))}")
        return PRIMARY_DOWNLOAD_DIR

    if force and PRIMARY_DOWNLOAD_DIR.exists():
        shutil.rmtree(PRIMARY_DOWNLOAD_DIR)

    print("[download] primary: " + PRIMARY_REPO)
    print("           expected size: about 1.6 GB (this can take a while at 30 Mbps)")
    started = time.time()
    snapshot_download(
        repo_id=PRIMARY_REPO,
        local_dir=PRIMARY_DOWNLOAD_DIR,
        allow_patterns=PRIMARY_FILES,
    )
    print(
        f"[download] done in {time.time() - started:.0f}s — "
        f"{human_bytes(dir_size(PRIMARY_DOWNLOAD_DIR))}"
    )
    return PRIMARY_DOWNLOAD_DIR


def download_fallback(force: bool = False) -> Path:
    from huggingface_hub import snapshot_download

    marker = FALLBACK_DIR / "model.bin"
    if marker.exists() and not force:
        print(f"[download] fallback model already present: {FALLBACK_DIR}")
        print(f"           size: {human_bytes(dir_size(FALLBACK_DIR))}")
        return FALLBACK_DIR

    if force and FALLBACK_DIR.exists():
        shutil.rmtree(FALLBACK_DIR)

    print("[download] fallback: " + FALLBACK_REPO)
    print("           expected size: about 460 MB")
    started = time.time()
    snapshot_download(
        repo_id=FALLBACK_REPO,
        local_dir=FALLBACK_DIR,
        allow_patterns=[
            "config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.txt",
            "preprocessor_config.json",
        ],
    )
    print(
        f"[download] done in {time.time() - started:.0f}s — "
        f"{human_bytes(dir_size(FALLBACK_DIR))}"
    )
    return FALLBACK_DIR


def sanitize_tokenizer_config(source: Path) -> None:
    """Make the checkpoint readable by transformers 4.x.

    Some fine-tunes are saved with a transformers 5 style
    ``extra_special_tokens`` list. Transformers 4 expects a mapping and crashes
    while loading the fast tokenizer. The tokens themselves live in
    ``tokenizer.json``, so dropping the duplicate field is safe.
    """
    config_path = source / "tokenizer_config.json"
    if not config_path.exists():
        return
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if isinstance(config.get("extra_special_tokens"), list):
        config["extra_special_tokens"] = {}
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("[convert] normalized tokenizer_config.json for transformers 4.x")


def ensure_preprocessor_config(source: Path) -> None:
    """Create the flat preprocessor config CTranslate2/faster-whisper expects.

    This fine-tune ships only ``processor_config.json`` with a nested
    ``feature_extractor`` object. Both tools read a flat
    ``preprocessor_config.json``, so derive it when it is absent.
    """
    target = source / "preprocessor_config.json"
    if target.exists():
        return
    processor = source / "processor_config.json"
    if not processor.exists():
        return
    try:
        payload = json.loads(processor.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    features = payload.get("feature_extractor") if isinstance(payload, dict) else None
    if isinstance(features, dict):
        target.write_text(
            json.dumps(features, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("[convert] created preprocessor_config.json from processor_config.json")


def convert_primary(source: Path, force: bool = False) -> Path:
    marker = PRIMARY_CT2_DIR / "model.bin"
    if marker.exists() and not force:
        print(f"[convert] CT2 model already present: {PRIMARY_CT2_DIR}")
        print(f"          size: {human_bytes(dir_size(PRIMARY_CT2_DIR))}")
        return PRIMARY_CT2_DIR

    if force and PRIMARY_CT2_DIR.exists():
        shutil.rmtree(PRIMARY_CT2_DIR)

    sanitize_tokenizer_config(source)
    ensure_preprocessor_config(source)
    copy_files = [name for name in COPY_FILES if (source / name).exists()]
    import torch
    from ctranslate2.converters import TransformersConverter

    torch.set_num_threads(4)
    print("[convert] Whisper large-v3-turbo → CTranslate2 int8")
    print("          loading in float16 with low CPU memory usage…")
    started = time.time()
    converter = TransformersConverter(
        str(source),
        copy_files=copy_files,
        load_as_float16=True,
        low_cpu_mem_usage=True,
    )
    try:
        converter.convert(str(PRIMARY_CT2_DIR), quantization="int8", force=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[convert] float16 load failed ({type(exc).__name__}: {exc})")
        print("[convert] retrying with float32 (higher memory use)…")
        if PRIMARY_CT2_DIR.exists():
            shutil.rmtree(PRIMARY_CT2_DIR)
        converter = TransformersConverter(
            str(source),
            copy_files=copy_files,
            low_cpu_mem_usage=True,
        )
        converter.convert(str(PRIMARY_CT2_DIR), quantization="int8", force=True)

    print(
        f"[convert] done in {(time.time() - started) / 60:.1f} min — "
        f"{human_bytes(dir_size(PRIMARY_CT2_DIR))}"
    )
    return PRIMARY_CT2_DIR


def verify(path: Path) -> None:
    required = ["model.bin", "config.json", "tokenizer.json"]
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise SystemExit(f"Model at {path} is incomplete; missing: {', '.join(missing)}")
    print(f"[verify] {path} looks complete")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--convert-only", action="store_true")
    parser.add_argument("--skip-fallback", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    set_low_priority()
    configure_environment()
    print(f"[env] HF_HOME={HF_HOME}")

    if not args.convert_only:
        source = download_primary(force=args.force)
        if not args.skip_fallback:
            download_fallback(force=args.force)
    else:
        source = PRIMARY_DOWNLOAD_DIR
        if not (source / "model.safetensors").exists():
            raise SystemExit(
                f"Source model not found at {source}. Run without --convert-only first."
            )

    if not args.download_only:
        converted = convert_primary(source, force=args.force)
        verify(converted)
        print("\nPrimary model ready:")
        print(f"  {converted}")
        print("Set ASR_MODEL to this path in .env if you move it.")

    print("\nAll done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
