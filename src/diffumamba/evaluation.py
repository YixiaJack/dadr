from __future__ import annotations

import math
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from .data import PackedTextDataset, build_dataloader
from .diffusion import corrupt_tokens, estimate_nelbo, sample_antithetic_timesteps
from .sampling import generate, generate_blockwise


# Use generic file loaders for datasets whose Hub repositories still contain
# legacy Python builders. datasets 4+ no longer executes those builders.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PTB_TEST_FILE = _PROJECT_ROOT / "data/eval/ptb.test.txt"
if _PTB_TEST_FILE.is_file():
    _PTB_SPEC = {
        "split": "test",
        "field": "text",
        "local_path": str(_PTB_TEST_FILE),
    }
else:
    _PTB_SPEC = {
        "path": "text",
        "split": "test",
        "field": "text",
        "data_files": {
            "test": "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt",
        },
    }

CORPUS_SPECS = {
    "ptb": _PTB_SPEC,
    "wikitext": {
        "path": "Salesforce/wikitext",
        "name": "wikitext-103-raw-v1",
        "split": "test",
        "field": "text",
    },
    "lm1b": {
        "path": "dvruette/lm1b",
        "split": "test",
        "field": "text",
    },
    "lambada": {
        "path": "EleutherAI/lambada_openai",
        "name": "default",
        "split": "test",
        "field": "text",
    },
    "agnews": {
        "path": "fancyzhx/ag_news",
        "split": "test",
        "field": "text",
    },
    "pubmed": {
        "path": "parquet",
        "split": "test",
        "field": "article",
        "data_files": {
            "test": "https://huggingface.co/datasets/armanc/scientific_papers/resolve/refs%2Fconvert%2Fparquet/pubmed/test/0000.parquet",
        },
    },
    "arxiv": {
        "path": "parquet",
        "split": "test",
        "field": "article",
        "data_files": {
            "test": "https://huggingface.co/datasets/armanc/scientific_papers/resolve/refs%2Fconvert%2Fparquet/arxiv/partial-test/0000.parquet",
        },
    },
}


@torch.inference_mode()
def evaluate_ppl_suite(
    model,
    tokenizer,
    mask_token_id: int,
    sequence_length: int,
    corpora: list[str] | None = None,
    mc_samples: int = 32,
    max_batches: int = 64,
    batch_size: int = 1,
    continue_on_error: bool = False,
) -> dict[str, Any]:
    from datasets import load_dataset

    selected = corpora or list(CORPUS_SPECS)
    results: dict[str, Any] = {}
    for corpus in selected:
        if corpus not in CORPUS_SPECS:
            raise ValueError(f"unknown corpus {corpus}; choose from {sorted(CORPUS_SPECS)}")
        spec = CORPUS_SPECS[corpus]
        try:
            if "local_path" in spec:
                dataset = PackedTextDataset(
                    None,
                    spec["local_path"],
                    tokenizer,
                    sequence_length,
                    spec["field"],
                    add_eos=True,
                )
            else:
                documents = load_dataset(
                    spec["path"],
                    spec.get("name"),
                    split=spec["split"],
                    data_files=spec.get("data_files"),
                    streaming=True,
                )
                dataset = PackedTextDataset(
                    documents,
                    None,
                    tokenizer,
                    sequence_length,
                    spec["field"],
                    add_eos=True,
                )
            loader = build_dataloader(dataset, batch_size, num_workers=0)
            results[corpus] = estimate_nelbo(
                model,
                loader,
                mask_token_id,
                mc_samples=mc_samples,
                max_batches=max_batches,
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            results[corpus] = {"error": f"{type(exc).__name__}: {exc}"}
    valid = [
        value["perplexity_upper_bound"]
        for value in results.values()
        if "perplexity_upper_bound" in value
    ]
    results["unweighted_average_ppl"] = sum(valid) / len(valid) if valid else None
    return results


@torch.inference_mode()
def score_conditional_candidate(
    model,
    prompt_ids: list[int],
    candidate_ids: list[int],
    mask_token_id: int,
    mc_samples: int = 32,
    epsilon: float = 1e-3,
) -> float:
    """Monte-Carlo diffusion NELBO on candidate tokens while holding the prompt fixed."""
    device = next(model.parameters()).device
    full = torch.tensor([prompt_ids + candidate_ids], dtype=torch.long, device=device)
    candidate_mask = torch.zeros_like(full, dtype=torch.bool)
    candidate_mask[:, len(prompt_ids):] = True
    total = 0.0
    for _ in range(mc_samples):
        t = sample_antithetic_timesteps(1, device, epsilon, False)
        noisy, corrupted = corrupt_tokens(full, t, mask_token_id, candidate_mask)
        logits = model(noisy, t, torch.ones_like(full, dtype=torch.bool))
        logits = logits.float()
        logits[..., mask_token_id] = -torch.inf
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), full.reshape(-1), reduction="none"
        ).reshape_as(full)
        total += float((nll * corrupted * ((1.0 - epsilon) / t)[:, None]).sum())
    return total / mc_samples


def _task_record(task: str, row: dict[str, Any]) -> tuple[str, list[str], int]:
    if task == "openbookqa":
        labels = row["choices"]["label"]
        answer = labels.index(row["answerKey"])
        return row["question_stem"], row["choices"]["text"], answer
    if task == "hellaswag":
        return row["ctx"], row["endings"], int(row["label"])
    if task == "piqa":
        return row["goal"], [row["sol1"], row["sol2"]], int(row["label"])
    if task == "logiqa":
        prompt = f'{row["context"]}\nQuestion: {row["question"]}\nAnswer:'
        return prompt, row["options"], int(row["label"])
    if task in {"arc_easy", "arc_challenge"}:
        labels = row["choices"]["label"]
        return row["question"], row["choices"]["text"], labels.index(row["answerKey"])
    raise ValueError(f"unsupported task: {task}")


def load_multiple_choice_dataset(task: str, split: str = "validation"):
    from datasets import load_dataset

    locations = {
        "openbookqa": ("allenai/openbookqa", "main"),
        "hellaswag": ("Rowan/hellaswag", None),
        "piqa": ("ybisk/piqa", None),
        "logiqa": ("lucasmccabe/logiqa", None),
        "arc_easy": ("allenai/ai2_arc", "ARC-Easy"),
        "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge"),
    }
    if task not in locations:
        raise ValueError(f"unknown task {task}; choose from {sorted(locations)}")
    path, name = locations[task]
    return load_dataset(path, name, split=split)


@torch.inference_mode()
def evaluate_multiple_choice(
    model,
    tokenizer,
    task: str,
    mask_token_id: int,
    mc_samples: int = 32,
    limit: int | None = None,
    split: str = "validation",
) -> dict[str, Any]:
    model.eval()
    dataset = load_multiple_choice_dataset(task, split)
    correct = 0
    total = 0
    records = []
    for row in dataset:
        prompt, options, answer = _task_record(task, row)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        scores = []
        for option in options:
            option_ids = tokenizer(" " + option, add_special_tokens=False)["input_ids"]
            max_prompt = model.config.max_length - len(option_ids)
            scores.append(
                score_conditional_candidate(
                    model,
                    prompt_ids[-max_prompt:],
                    option_ids,
                    mask_token_id,
                    mc_samples,
                )
            )
        prediction = min(range(len(scores)), key=scores.__getitem__)
        correct += int(prediction == answer)
        total += 1
        records.append({"prediction": prediction, "answer": answer, "scores": scores})
        if limit is not None and total >= limit:
            break
    return {"task": task, "accuracy": correct / max(total, 1), "examples": total, "records": records}


@torch.inference_mode()
def causal_lm_perplexity(
    texts: Iterable[str],
    model_name: str = "gpt2-large",
    batch_size: int = 4,
    device: str | None = None,
) -> float:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    evaluator = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
    texts = list(texts)
    nll_sum, tokens = 0.0, 0
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size], return_tensors="pt", padding=True, truncation=True
        ).to(device)
        output = evaluator(**batch, labels=batch["input_ids"])
        count = int(batch["attention_mask"][:, 1:].sum())
        nll_sum += float(output.loss) * count
        tokens += count
    return math.exp(nll_sum / max(tokens, 1))


def mauve_score(generated_texts: list[str], reference_texts: list[str]) -> float:
    try:
        import mauve
    except ImportError as exc:
        raise ImportError("install mauve-text to compute MAUVE") from exc
    result = mauve.compute_mauve(
        p_text=generated_texts,
        q_text=reference_texts,
        device_id=0 if torch.cuda.is_available() else -1,
        verbose=False,
    )
    return float(result.mauve)


@torch.inference_mode()
def benchmark_throughput(
    model,
    lengths: list[int],
    mask_token_id: int,
    p: int,
    block_length: int,
    warmups: int = 3,
    repeats: int = 5,
    mode: str = "full",
    batch_size: int = 1,
) -> list[dict[str, float]]:
    if mode not in {"full", "block-cache", "block-recompute"}:
        raise ValueError("mode must be full, block-cache, or block-recompute")
    model.eval()
    device = next(model.parameters()).device
    results = []
    for length in lengths:
        def one_run():
            if mode == "full":
                tokens = torch.full(
                    (batch_size, length), mask_token_id, dtype=torch.long, device=device
                )
                return generate(model, tokens, mask_token_id, p=p, greedy=True)
            prompt = torch.empty((batch_size, 0), dtype=torch.long, device=device)
            return generate_blockwise(
                model,
                prompt,
                length,
                mask_token_id,
                block_length,
                p,
                greedy=True,
                use_cache=mode == "block-cache",
            )

        for _ in range(warmups):
            one_run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings = []
        passes = 0
        for _ in range(repeats):
            start = time.perf_counter()
            result = one_run()
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
            passes = result.forward_passes
        timings.sort()
        median = timings[len(timings) // 2]
        results.append(
            {
                "length": float(length),
                "seconds": median,
                "tokens_per_second": batch_size * length / median,
                "forward_passes": float(passes),
                "p": float(p),
                "block_length": float(block_length),
                "batch_size": float(batch_size),
                "mode": mode,
            }
        )
    return results


def estimate_model_flops(model_config, sequence_length: int, batch_size: int = 1) -> dict[str, float]:
    """Paper Appendix-C counting convention for one denoiser forward pass."""
    d = model_config.d_model
    mamba_inner = d * model_config.expand
    attention_layers = sum(
        1
        for index in range(model_config.n_layers)
        if model_config.variant == "diffutran"
        or (model_config.variant == "diffumamba_h" and index % model_config.attention_every == 0)
    )
    mamba_layers = model_config.n_layers - attention_layers
    attention_per_token = 8 * d * d + 4 * sequence_length * d
    attention_ratio = (
        model_config.mlp_ratio_transformer
        if model_config.variant == "diffutran"
        else model_config.mlp_ratio_mamba
    )
    attention_per_token += 4 * d * int(d * attention_ratio)
    attention_per_token += 12 * d * model_config.time_embed_dim
    mamba_heads = mamba_inner // model_config.headdim
    projected = 2 * mamba_inner + 2 * model_config.d_state + mamba_heads
    one_direction = (
        2 * d * projected
        + (mamba_inner + 2 * model_config.d_state) * model_config.d_conv
        + 2 * mamba_inner * model_config.d_state
        + 2 * mamba_inner * d
    )
    mamba_per_token = 2 * one_direction
    mamba_per_token += 4 * d * int(d * model_config.mlp_ratio_mamba)
    mamba_per_token += 12 * d * model_config.time_embed_dim
    shared_per_token = 2 * d * model_config.vocab_size
    per_token = (
        attention_layers * attention_per_token
        + mamba_layers * mamba_per_token
        + shared_per_token
    )
    total = batch_size * sequence_length * per_token
    return {
        "estimated_forward_flops": float(total),
        "estimated_flops_per_token": float(per_token),
        "attention_layers": float(attention_layers),
        "mamba_layers": float(mamba_layers),
        "sequence_length": float(sequence_length),
        "batch_size": float(batch_size),
    }


@torch.inference_mode()
def needle_in_a_haystack(
    model,
    tokenizer,
    context_lengths: list[int],
    mask_token_id: int,
    p: int = 8,
    depths: list[float] | None = None,
    trials: int = 100,
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Paper-style masked passkey reconstruction over length/depth cells."""
    device = next(model.parameters()).device
    depths = depths or [0.10, 0.25, 0.50, 0.75, 0.90]
    random = torch.Generator().manual_seed(seed)
    filler_ids = tokenizer(
        " The archive contains ordinary notes and unrelated records.", add_special_tokens=False
    )["input_ids"]
    results = []
    for requested in context_lengths:
        for depth in depths:
            correct = 0
            examples = []
            for _ in range(trials):
                key_number = int(torch.randint(1000, 9999, (), generator=random))
                value_number = int(torch.randint(1000, 9999, (), generator=random))
                key, value = f"key-{key_number}", f"value-{value_number}"
                prefix = tokenizer("Archive start.", add_special_tokens=False)["input_ids"]
                needle = tokenizer(
                    f" The magic word for {key} is: {value}.", add_special_tokens=False
                )["input_ids"]
                query = tokenizer(
                    f" Question: The magic word for {key} is:", add_special_tokens=False
                )["input_ids"]
                value_ids = tokenizer(" " + value, add_special_tokens=False)["input_ids"]
                fixed = len(prefix) + len(needle) + len(query) + len(value_ids)
                budget = max(requested - fixed, 0)
                filler = (filler_ids * math.ceil(budget / max(len(filler_ids), 1)))[:budget]
                insert = int(len(filler) * depth)
                tokens = prefix + filler[:insert] + needle + filler[insert:] + query
                answer_start = len(tokens)
                tokens += [mask_token_id] * len(value_ids)
                input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
                output = generate(model, input_ids, mask_token_id, p=p, greedy=True).tokens
                predicted_ids = output[0, answer_start:].tolist()
                is_correct = predicted_ids == value_ids
                correct += int(is_correct)
                if len(examples) < 3:
                    examples.append(
                        {
                            "key": key,
                            "target": value,
                            "prediction": tokenizer.decode(predicted_ids),
                            "correct": is_correct,
                        }
                    )
            results.append(
                {
                    "requested_context": requested,
                    "depth": depth,
                    "accuracy": correct / max(trials, 1),
                    "trials": trials,
                    "examples": examples,
                }
            )
    return results
