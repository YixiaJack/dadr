from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .config import load_config
from .data import build_dataloader, build_dataset, build_tokenizer, validate_tokenizer
from .diffusion import estimate_nelbo
from .evaluation import (
    benchmark_throughput,
    causal_lm_perplexity,
    estimate_model_flops,
    evaluate_multiple_choice,
    evaluate_ppl_suite,
    mauve_score,
    needle_in_a_haystack,
)
from .model import DiffuMambaLM
from .sampling import generate_blockwise


def load_model(config, checkpoint: str, device: torch.device, use_ema: bool = True):
    model = DiffuMambaLM(config.model).to(device)
    state = load_checkpoint(checkpoint, model, restore_rng=False)
    if use_ema and state.get("ema"):
        with torch.no_grad():
            parameters = dict(model.named_parameters())
            for name, value in state["ema"]["shadow"].items():
                if name in parameters:
                    parameters[name].copy_(value.to(device=device, dtype=parameters[name].dtype))
    model.checkpoint_step = int(state.get("step", -1))   # which step these weights are (latest.pt moves every save)
    return model.eval()


def _write_result(result, output: str | None) -> None:
    encoded = json.dumps(result, indent=2, ensure_ascii=False)
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


def _autocast_context(device: torch.device, precision: str):
    if device.type != "cuda":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Complete DiffuMamba evaluation suite")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--raw-weights", action="store_true", help="do not load EMA weights")
    parser.add_argument("--compile", action="store_true", help="use torch.compile reduce-overhead mode")
    parser.add_argument("--output")
    subparsers = parser.add_subparsers(dest="command", required=True)

    nelbo = subparsers.add_parser("nelbo", help="diffusion NELBO/perplexity upper bound")
    nelbo.add_argument("--split", default="validation")
    nelbo.add_argument("--mc-samples", type=int, default=32)
    nelbo.add_argument("--max-batches", type=int, default=64)
    nelbo.add_argument("--batch-size", type=int, default=0, help="blocks per batch for a .bin held-out file (0 = eval.batch_size)")

    ppl_suite = subparsers.add_parser("ppl-suite", help="all seven paper zero-shot PPL corpora")
    ppl_suite.add_argument("--corpora", default="ptb,wikitext,lm1b,lambada,agnews,pubmed,arxiv")
    ppl_suite.add_argument("--mc-samples", type=int, default=32)
    ppl_suite.add_argument("--max-batches", type=int, default=64)
    ppl_suite.add_argument("--sequence-length", type=int, help="override packed evaluation length")
    ppl_suite.add_argument("--continue-on-error", action="store_true")

    sample = subparsers.add_parser("sample", help="blockwise text generation")
    sample.add_argument("--prompt", default="")
    sample.add_argument("--length", type=int, default=512)
    sample.add_argument("--block-length", type=int, default=32)
    sample.add_argument("--p", type=int, default=8)
    sample.add_argument("--temperature", type=float, default=1.0)
    sample.add_argument("--top-p", type=float, default=1.0)
    sample.add_argument("--sample", action="store_true", help="sample instead of argmax")
    sample.add_argument("--no-cache", action="store_true")
    sample.add_argument("--num-samples", type=int, default=1)
    sample.add_argument("--text-output", help="optional one-sample-per-line text file")

    mc = subparsers.add_parser("multiple-choice", help="zero-shot downstream accuracy")
    mc.add_argument("--task", required=True)
    mc.add_argument("--split", default="validation")
    mc.add_argument("--mc-samples", type=int, default=32)
    mc.add_argument("--limit", type=int)

    throughput = subparsers.add_parser("throughput", help="end-to-end block decoding speed")
    throughput.add_argument("--lengths", default="64,128,256,512,1024,2048,4096,8192,16384,32768,65536")
    throughput.add_argument("--p", type=int, default=8)
    throughput.add_argument("--block-length", type=int, default=32)
    throughput.add_argument("--warmups", type=int, default=3)
    throughput.add_argument("--repeats", type=int, default=5)
    throughput.add_argument("--batch-size", type=int, default=1)
    throughput.add_argument(
        "--mode", choices=("full", "block-cache", "block-recompute"), default="full"
    )

    flops = subparsers.add_parser("flops", help="analytic forward FLOP estimate")
    flops.add_argument("--length", type=int, default=1024)
    flops.add_argument("--batch-size", type=int, default=1)

    niah = subparsers.add_parser("niah", help="needle-in-a-haystack retrieval")
    niah.add_argument("--lengths", default="512,1024,2048,4096,8192")
    niah.add_argument("--depths", default="0.10,0.25,0.50,0.75,0.90")
    niah.add_argument("--trials", type=int, default=100)
    niah.add_argument("--p", type=int, default=8)

    quality = subparsers.add_parser("generation-quality", help="GPT-2-Large PPL and optional MAUVE")
    quality.add_argument("--generated", required=True, help="one generated sample per line")
    quality.add_argument("--reference", help="one reference sample per line (needed for MAUVE)")
    quality.add_argument("--evaluator", default="gpt2-large")
    quality.add_argument("--batch-size", type=int, default=4)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    config = load_config(args.config)
    torch.manual_seed(config.eval.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.eval.seed)
    device = torch.device(args.device)
    model = load_model(config, args.checkpoint, device, not args.raw_weights)
    if args.compile:
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False)

    if args.command == "flops":
        _write_result(estimate_model_flops(config.model, args.length, args.batch_size), args.output)
        return

    held_out = config.data.local_validation
    held_out_bin = bool(
        args.command == "nelbo" and args.split == "validation" and held_out and str(held_out).endswith(".bin")
    )
    # pre-tokenized held-out blocks need no tokenizer (and no network)
    tokenizer = None if (config.data.synthetic or held_out_bin) else build_tokenizer(config.data)
    if tokenizer is not None:
        validate_tokenizer(tokenizer, config.model)

    with _autocast_context(device, config.train.precision):
        if args.command == "nelbo":
            split = config.data.validation_split if args.split == "validation" else args.split
            if held_out_bin:
                # the pre-tokenized held-out file of the training run, in file order, `batch_size` blocks per batch
                from .data import TokenBlocks

                blocks = TokenBlocks(held_out, config.data.sequence_length, shuffle=False)
                bs = max(1, args.batch_size or config.eval.batch_size)
                loader = (blocks.batch(range(i, min(i + bs, len(blocks)))) for i in range(0, len(blocks), bs))
            else:
                dataset = build_dataset(config.data, config.model, split, config.eval.seed, tokenizer)
                loader = build_dataloader(dataset, config.eval.batch_size, config.data.num_workers)
            result = estimate_nelbo(
                model,
                loader,
                config.model.mask_token_id,
                args.mc_samples,
                config.train.sampling_epsilon,
                args.max_batches,
            )
        elif args.command == "ppl-suite":
            if tokenizer is None:
                raise ValueError("the PPL suite requires a tokenizer")
            result = evaluate_ppl_suite(
                model,
                tokenizer,
                config.model.mask_token_id,
                args.sequence_length or config.data.sequence_length,
                [value.strip() for value in args.corpora.split(",") if value.strip()],
                args.mc_samples,
                args.max_batches,
                config.eval.batch_size,
                args.continue_on_error,
            )
        elif args.command == "sample":
            if tokenizer is None:
                raise ValueError("sample evaluation requires a text tokenizer")
            prompt_ids = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            texts, token_rows, total_passes = [], [], 0
            for _ in range(args.num_samples):
                generated = generate_blockwise(
                    model,
                    prompt_ids,
                    args.length,
                    config.model.mask_token_id,
                    args.block_length,
                    args.p,
                    args.temperature,
                    args.top_p,
                    not args.sample,
                    not args.no_cache,
                )
                texts.append(tokenizer.decode(generated.tokens[0], skip_special_tokens=True))
                token_rows.append(generated.tokens[0].tolist())
                total_passes += generated.forward_passes
            if args.text_output:
                destination = Path(args.text_output)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text("\n".join(text.replace("\n", " ") for text in texts) + "\n", encoding="utf-8")
            result = {
                "texts": texts,
                "forward_passes": total_passes,
                "tokens": token_rows,
            }
        elif args.command == "multiple-choice":
            if tokenizer is None:
                raise ValueError("multiple-choice evaluation requires a tokenizer")
            result = evaluate_multiple_choice(
                model,
                tokenizer,
                args.task,
                config.model.mask_token_id,
                args.mc_samples,
                args.limit,
                args.split,
            )
        elif args.command == "throughput":
            lengths = [int(value) for value in args.lengths.split(",")]
            result = benchmark_throughput(
                model,
                lengths,
                config.model.mask_token_id,
                args.p,
                args.block_length,
                args.warmups,
                args.repeats,
                args.mode,
                args.batch_size,
            )
        elif args.command == "niah":
            if tokenizer is None:
                raise ValueError("NIAH requires a tokenizer")
            result = needle_in_a_haystack(
                model,
                tokenizer,
                [int(value) for value in args.lengths.split(",")],
                config.model.mask_token_id,
                args.p,
                [float(value) for value in args.depths.split(",")],
                args.trials,
                config.eval.seed,
            )
        elif args.command == "generation-quality":
            generated = Path(args.generated).read_text(encoding="utf-8").splitlines()
            result = {
                "gpt2_perplexity": causal_lm_perplexity(
                    generated, args.evaluator, args.batch_size, args.device
                )
            }
            if args.reference:
                reference = Path(args.reference).read_text(encoding="utf-8").splitlines()
                result["mauve"] = mauve_score(generated, reference)
        else:  # pragma: no cover
            raise AssertionError(args.command)
    _write_result(result, args.output)


if __name__ == "__main__":
    main()
