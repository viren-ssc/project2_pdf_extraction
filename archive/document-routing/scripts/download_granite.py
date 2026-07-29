"""Download Granite Vision into the shared Hugging Face cache."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_ID = "ibm-granite/granite-vision-4.1-4b"


def main() -> None:
    cache_value = os.environ.get("HF_HUB_CACHE")

    if not cache_value:
        raise RuntimeError(
            "HF_HUB_CACHE is not set. "
            "Run: source $HOME/shared_cache_env.sh"
        )

    cache_path = Path(cache_value)

    print(f"Model: {MODEL_ID}")
    print(f"Shared cache: {cache_path}")

    model_path = snapshot_download(
        repo_id=MODEL_ID,
        cache_dir=cache_path,
    )

    print()
    print("Download complete.")
    print(f"Model snapshot path: {model_path}")


if __name__ == "__main__":
    main()