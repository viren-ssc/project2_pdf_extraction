"""
Stage 2: process all chart tasks with Granite Vision.

Run this script with the canai-granite-v100 environment on a V100 GPU.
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
from transformers import AutoModelForImageTextToText, AutoProcessor


MODEL_ID = "ibm-granite/granite-vision-4.1-4b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-jsonl", type=Path, required=True)
    return parser.parse_args()


def strip_markdown_code_fence(text: str) -> str:
    """
    Remove an optional Markdown code fence from model output.

    Granite may return chart CSV inside:

    ```csv
    ...
    ```

    The unified pipeline stores only the CSV content so that the final
    Markdown file does not create nested code blocks.
    """

    lines = text.strip().splitlines()

    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]

    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


def run_task(model, processor, image: Image.Image, prompt: str) -> str:
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    formatted_text = processor.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[formatted_text],
        images=[image],
        return_tensors="pt",
        padding=True,
        do_pad=True,
    )

    inputs = {
        name: value.to(model.device)
        if hasattr(value, "to")
        else value
        for name, value in inputs.items()
    }

    prompt_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            use_cache=True,
        )

    generated = outputs[0, prompt_length:]

    result = processor.decode(
        generated,
        skip_special_tokens=True,
    ).strip()

    del inputs, outputs
    torch.cuda.empty_cache()

    return result


def main() -> None:
    args = parse_args()
    tasks_path = args.tasks_jsonl.expanduser().resolve()

    if not tasks_path.is_file():
        raise FileNotFoundError(
            f"Task file not found: {tasks_path}"
        )

    tasks = [
        json.loads(line)
        for line in tasks_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if not tasks:
        print("No chart tasks were detected. GPU stage skipped.")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError(
            "This PyTorch build does not support Tesla V100 sm_70."
        )

    cache_dir = os.environ.get("HF_HUB_CACHE")

    if not cache_dir:
        raise RuntimeError("HF_HUB_CACHE is not set.")

    model_path = snapshot_download(
        repo_id=MODEL_ID,
        cache_dir=cache_dir,
        local_files_only=True,
    )

    print(f"Chart tasks: {len(tasks)}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Model snapshot: {model_path}")
    print("Model dtype: torch.float16")

    load_start = time.perf_counter()

    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )

    processor.tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).eval()

    model_load_seconds = (
        time.perf_counter() - load_start
    )

    for task_number, task in enumerate(
        tasks,
        start=1,
    ):
        image_path = Path(task["image"])
        output_folder = Path(task["output_folder"])

        output_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        print()
        print(
            f"Processing chart {task_number}/{len(tasks)}: "
            f"{image_path.name}"
        )

        start = time.perf_counter()

        image = Image.open(image_path).convert("RGB")

        raw_chart_data = run_task(
            model,
            processor,
            image,
            "<chart2csv>",
        )

        chart_data = strip_markdown_code_fence(
            raw_chart_data
        )

        chart_summary = run_task(
            model,
            processor,
            image,
            "<chart2summary>",
        )

        inference_seconds = (
            time.perf_counter() - start
        )

        # Save a real CSV file for downstream use.
        (output_folder / "chart_data.csv").write_text(
            chart_data + "\n",
            encoding="utf-8",
        )

        # Keep the old filename for compatibility with earlier code.
        (output_folder / "chart_data.txt").write_text(
            chart_data + "\n",
            encoding="utf-8",
        )

        (output_folder / "chart_summary.txt").write_text(
            chart_summary,
            encoding="utf-8",
        )

        (
            output_folder / "granite_metadata.json"
        ).write_text(
            json.dumps(
                {
                    "status": "success",
                    "model_id": MODEL_ID,
                    "model_snapshot": model_path,
                    "image": str(image_path),
                    "page_number": task["page_number"],
                    "picture_number": task[
                        "picture_number"
                    ],
                    "classification": task[
                        "classification"
                    ],
                    "classification_confidence": task[
                        "classification_confidence"
                    ],
                    "gpu": torch.cuda.get_device_name(0),
                    "dtype": "torch.float16",
                    "model_load_seconds": round(
                        model_load_seconds,
                        4,
                    ),
                    "inference_seconds": round(
                        inference_seconds,
                        4,
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        print(
            f"Inference: "
            f"{inference_seconds:.2f} seconds"
        )

    print()
    print("Granite chart stage completed.")


if __name__ == "__main__":
    main()