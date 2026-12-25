"""Étape 1 & Étape 2: Base evaluation, LoRA SFT fine-tuning, reload evaluation, and merge for Qwen2.5-1.5B-Instruct."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
KEYS = ("categorie", "priorite", "bloquant")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load chat examples from a JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select CUDA bfloat16/float16 when available, otherwise CPU float32."""
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32


def load_base_model(model_path: str = BASE_MODEL) -> tuple[Any, Any, str]:
    """Load tokenizer and causal LM on the active device."""
    device, dtype = get_device_and_dtype()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        trust_remote_code=False,
    ).to(device)
    model.eval()
    return tokenizer, model, device


def _extract_json(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    if "```" in cleaned:
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def predict_task(model: Any, tokenizer: Any, system_prompt: str, task_text: str, device: str) -> tuple[str, dict[str, Any] | None]:
    """Generate a single JSON classification prediction."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task_text},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return raw, _extract_json(raw)


def evaluate_model(
    model: Any,
    tokenizer: Any,
    val_examples: list[dict[str, Any]],
    device: str,
    label: str,
) -> dict[str, Any]:
    """Evaluate classification accuracy and JSON validity on validation examples."""
    total = len(val_examples)
    valid_json = 0
    correct = {k: 0 for k in KEYS}
    exact_match = 0
    details: list[dict[str, Any]] = []

    for ex in val_examples:
        msgs = ex["messages"]
        system_prompt = msgs[0]["content"]
        user_task = msgs[1]["content"]
        expected = json.loads(msgs[-1]["content"])

        raw, pred = predict_task(model, tokenizer, system_prompt, user_task, device)
        is_valid = pred is not None
        if is_valid:
            valid_json += 1

        field_ok = {}
        for k in KEYS:
            ok = is_valid and pred.get(k) == expected.get(k)
            field_ok[k] = ok
            if ok:
                correct[k] += 1

        is_exact = all(field_ok.values())
        if is_exact:
            exact_match += 1

        details.append(
            {
                "task": user_task,
                "expected": expected,
                "predicted": pred,
                "raw": raw,
                "exact_match": is_exact,
            }
        )

    metrics = {
        "label": label,
        "total": total,
        "json_valide": round(100.0 * valid_json / max(1, total), 1),
        "categorie": round(100.0 * correct["categorie"] / max(1, total), 1),
        "priorite": round(100.0 * correct["priorite"] / max(1, total), 1),
        "bloquant": round(100.0 * correct["bloquant"] / max(1, total), 1),
        "exact_match": round(100.0 * exact_match / max(1, total), 1),
        "details": details,
    }
    print(f"\n=== {label} ({total} exemples) ===")
    print(f"  JSON valide           : {metrics['json_valide']}%")
    print(f"  categorie correcte    : {metrics['categorie']}%")
    print(f"  priorite correcte     : {metrics['priorite']}%")
    print(f"  bloquant correct      : {metrics['bloquant']}%")
    print(f"  correspondance exacte : {metrics['exact_match']}%")
    return metrics


def train_lora(
    train_file: Path,
    adapter_dir: Path,
    *,
    base_model: str = BASE_MODEL,
    epochs: int = 8,
    learning_rate: float = 2e-4,
) -> None:
    """Train a LoRA SFT adapter on train.jsonl and save it to disk."""
    tokenizer, model, _ = load_base_model(base_model)
    model.train()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    ds = load_dataset("json", data_files={"train": str(train_file)}, split="train")
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    extra_kwargs: dict[str, Any] = {}
    if "max_length" in sft_params:
        extra_kwargs["max_length"] = 512
    elif "max_seq_length" in sft_params:
        extra_kwargs["max_seq_length"] = 512

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    training_args = SFTConfig(
        output_dir=str(adapter_dir.parent / "checkpoints"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        warmup_steps=5,
        lr_scheduler_type="cosine",
        logging_steps=5,
        save_strategy="no",
        bf16=use_bf16,
        fp16=use_fp16,
        report_to="none",
        seed=42,
        **extra_kwargs,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        peft_config=lora_config,
        args=training_args,
    )
    trainer.train()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_pipeline(work_dir: Path, *, epochs: int = 8) -> dict[str, Any]:
    """Run Étape 1 (base eval) and Étape 2 (LoRA SFT, reload eval, merge, merged eval)."""
    train_file = work_dir / "train.jsonl"
    val_file = work_dir / "val.jsonl"
    adapter_dir = work_dir / "adaptateur"
    merged_dir = work_dir / "modele_fusionne"

    val_examples = load_jsonl(val_file)

    # Étape 1: Base model evaluation
    tokenizer, base_model, device = load_base_model(BASE_MODEL)
    base_metrics = evaluate_model(base_model, tokenizer, val_examples, device, "MODELE DE BASE")
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Étape 2a: Train and save LoRA adapter
    train_lora(train_file, adapter_dir, base_model=BASE_MODEL, epochs=epochs)

    # Étape 2b: Reload base model + saved LoRA adapter from disk and evaluate
    tokenizer, base_for_peft, device = load_base_model(BASE_MODEL)
    peft_model = PeftModel.from_pretrained(base_for_peft, str(adapter_dir))
    peft_model.eval()
    ft_metrics = evaluate_model(peft_model, tokenizer, val_examples, device, "MODELE FINE-TUNE (LoRA)")

    # Étape 2c: Merge LoRA adapter into base model and save
    merged_model = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    del peft_model, merged_model, base_for_peft
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Étape 2d: Reload merged standalone model and verify
    tokenizer_m, reloaded_merged, device = load_base_model(str(merged_dir))
    merged_metrics = evaluate_model(reloaded_merged, tokenizer_m, val_examples, device, "MODELE FUSIONNE")

    summary = {
        "base": {k: v for k, v in base_metrics.items() if k != "details"},
        "finetuned_lora": {k: v for k, v in ft_metrics.items() if k != "details"},
        "merged": {k: v for k, v in merged_metrics.items() if k != "details"},
        "base_details": base_metrics["details"],
        "finetuned_details": ft_metrics["details"],
        "merged_details": merged_metrics["details"],
    }
    (work_dir / "eval_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Devoir 6: Qwen2.5-1.5B-Instruct LoRA classification.")
    parser.add_argument("--work-dir", type=Path, default=Path("."))
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    run_pipeline(args.work_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()
