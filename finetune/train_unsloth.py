"""Train one Qwen3.5-2B 16-bit LoRA challenger and export Q5_K_M GGUF.

This script is intended for the official Unsloth NVIDIA Colab environment,
not the local Apple-Silicon development machine.  It never mutates the frozen
baseline image or production model file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time


MODEL_ID = "unsloth/Qwen3.5-2B"
SEED = 3407


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tokenhawk-lora"))
    parser.add_argument("--gguf-dir", type=Path, default=Path("outputs/tokenhawk-q5-k-m"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    return parser.parse_args()


def _verified_dataset_file(path: Path, expected: dict[str, object]) -> int:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected.get("sha256"):
        raise ValueError(f"dataset hash mismatch: {path}")
    rows = 0
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
        messages = record.get("messages") if isinstance(record, dict) else None
        if (
            not isinstance(messages, list)
            or [item.get("role") if isinstance(item, dict) else None for item in messages]
            != ["system", "user", "assistant"]
        ):
            raise ValueError(f"invalid messages at {path}:{line_number}")
        rows += 1
    if rows != expected.get("records"):
        raise ValueError(f"dataset record count mismatch: {path}")
    return rows


def verify_upload(args: argparse.Namespace) -> dict[str, object]:
    manifest_path = args.manifest or args.train.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict):
        raise ValueError("unsupported training manifest")
    files = manifest["files"]
    _verified_dataset_file(args.train, files["train"])
    _verified_dataset_file(args.dev, files["dev"])
    return manifest


def _training_rows(path: Path) -> list[dict[str, object]]:
    """Load only chat messages after the full JSONL file has been verified.

    Verification metadata intentionally contains heterogeneous executable-test
    values (numbers, lists, dictionaries).  Arrow schema inference rejects
    those mixed shapes even though the trainer never consumes them, so strip
    every non-training field before constructing a Dataset.
    """

    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        rows.append({"messages": record["messages"]})
    return rows


def main() -> int:
    args = parse_args()
    if not 256 <= args.max_seq_length <= 2048:
        raise ValueError("max sequence length must be between 256 and 2048")
    source_manifest = verify_upload(args)

    # Unsloth must patch Transformers/TRL before either library is imported.
    # Importing TRL first can silently lose the memory and kernel fixes that
    # make this fit reliably on a Colab T4.
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.trainer import UnslothVisionDataCollator
    import torch
    from datasets import Dataset, DatasetDict
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("this challenger requires an NVIDIA CUDA runtime")

    started = time.monotonic()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=args.max_seq_length,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        max_seq_length=args.max_seq_length,
    )

    dataset = DatasetDict(
        {
            "train": Dataset.from_list(_training_rows(args.train)),
            "dev": Dataset.from_list(_training_rows(args.dev)),
        }
    )

    data_collator = UnslothVisionDataCollator(
        model,
        tokenizer,
        max_seq_length=args.max_seq_length,
        train_on_responses_only=True,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        pad_to_multiple_of=8,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=dataset["train"],
        eval_dataset=dataset["dev"],
        args=SFTConfig(
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            max_length=args.max_seq_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            max_steps=30 if args.smoke else -1,
            num_train_epochs=1,
            learning_rate=1e-4,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            warmup_ratio=0.05,
            weight_decay=0.01,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            logging_steps=5,
            eval_strategy="steps",
            eval_steps=10 if args.smoke else 20,
            save_strategy="no",
            seed=SEED,
            dataset_num_proc=1,
            output_dir=str(args.output_dir),
            report_to="none",
        ),
    )
    stats = trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    args.gguf_dir.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(
        str(args.gguf_dir),
        tokenizer,
        quantization_method="q5_k_m",
    )

    manifest = {
        "base_model": MODEL_ID,
        "method": "16-bit LoRA",
        "lora_rank": 16,
        "lora_alpha": 16,
        "seed": SEED,
        "smoke": bool(args.smoke),
        "max_seq_length": args.max_seq_length,
        "train_examples": len(dataset["train"]),
        "dev_examples": len(dataset["dev"]),
        "train_runtime_seconds": stats.metrics.get("train_runtime"),
        "wall_seconds": time.monotonic() - started,
        "gpu": torch.cuda.get_device_name(0),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "quantization": "q5_k_m",
        "dataset_manifest": source_manifest,
    }
    (args.output_dir / "tokenhawk_training_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
