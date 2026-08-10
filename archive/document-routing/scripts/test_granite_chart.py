"""
Run Granite Vision 4.1 on one chart crop.

The model is loaded only from the shared Hugging Face cache.
It generates:

- chart_data.txt using <chart2csv>
- chart_summary.txt using <chart2summary>
- summary.json with runtime and model information
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
)


MODEL_ID = "ibm-granite/granite-vision-4.1-4b"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract chart data with Granite Vision."
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Chart image produced by Docling.",
    )

    parser.add_argument(
        "--output-folder",
        type=Path,
        required=True,
    )

    return parser.parse_args()


def run_task(
    model,
    processor,
    image: Image.Image,
    prompt: str,
) -> str:
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    formatted_prompt = processor.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[formatted_prompt],
        images=[image],
        return_tensors="pt",
        padding=True,
        do_pad=True,
    ).to(model.device)

    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=False,
            use_cache=True,
        )

    generated_tokens = outputs[0, input_length:]

    return processor.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()


def main() -> None:
    args = parse_arguments()

    image_path = args.image.expanduser().resolve()
    output_folder = args.output_folder.expanduser().resolve()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Chart image was not found: {image_path}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU is available. "
            "Run this script through a GPU SLURM job."
        )

    output_folder.mkdir(parents=True, exist_ok=True)

    cache_value = os.environ.get("HF_HUB_CACHE")

    if not cache_value:
        raise RuntimeError("HF_HUB_CACHE is not set.")

    # Locate the downloaded snapshot without accessing the internet.
    model_path = snapshot_download(
        repo_id=MODEL_ID,
        cache_dir=cache_value,
        local_files_only=True,
    )

    print(f"Model snapshot: {model_path}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    if torch.cuda.is_bf16_supported():
        model_dtype = torch.bfloat16
    else:
        model_dtype = torch.float16

    print(f"Model dtype: {model_dtype}")

    load_start = time.perf_counter()

    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )

    processor.tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=model_dtype,
        device_map="auto",
        local_files_only=True,
    ).eval()

    model_load_seconds = time.perf_counter() - load_start

    image = Image.open(image_path).convert("RGB")

    inference_start = time.perf_counter()

    chart_csv = run_task(
        model=model,
        processor=processor,
        image=image,
        prompt="<chart2csv>",
    )

    chart_summary = run_task(
        model=model,
        processor=processor,
        image=image,
        prompt="<chart2summary>",
    )

    inference_seconds = time.perf_counter() - inference_start

    (output_folder / "chart_data.txt").write_text(
        chart_csv,
        encoding="utf-8",
    )

    (output_folder / "chart_summary.txt").write_text(
        chart_summary,
        encoding="utf-8",
    )

    summary = {
        "model_id": MODEL_ID,
        "model_path": model_path,
        "image": str(image_path),
        "gpu": torch.cuda.get_device_name(0),
        "dtype": str(model_dtype),
        "model_load_seconds": round(
            model_load_seconds,
            4,
        ),
        "inference_seconds": round(
            inference_seconds,
            4,
        ),
        "tasks": [
            "<chart2csv>",
            "<chart2summary>",
        ],
    }

    (output_folder / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("Granite chart extraction completed.")
    print(f"Model load: {model_load_seconds:.2f} seconds")
    print(f"Inference: {inference_seconds:.2f} seconds")
    print(f"Output folder: {output_folder}")


if __name__ == "__main__":
    main()