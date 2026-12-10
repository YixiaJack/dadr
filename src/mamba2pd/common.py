"""Shared plumbing for every CLI in this package: argument groups, loading the frozen base model (Shiv's
DiffMamba checkpoint, our src/diffumamba reproduction via --diffumamba-ckpt, or the CPU fake model for
smoke tests), the `forward` callable with or without hidden-state hooks, prompts, and logging.

Runs inside Shiv's DiffMamba codebase (github.com/shivnarainms22/DiffMamba, an MDLM fork; the checkpoints
are on HF as Shiv-22/diffmamba-checkpoints): REPO_DIR must contain main.py, diffusion.py,
dataloader.py and configs/. Model loading follows main.py exactly (Hydra compose + Lightning
load_from_checkpoint + EMA weights); only the sampling loop is ours.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def scratch_dir() -> str:
    return os.environ.get("SCRATCH", f"/scratch/{os.environ.get('USER', 'user')}")


def add_model_args(p: argparse.ArgumentParser) -> None:
    scratch = scratch_dir()
    g = p.add_argument_group("model")
    g.add_argument("--repo", default=os.environ.get("REPO_DIR", f"{scratch}/DiffMamba"))
    g.add_argument("--experiment", default="runD_130m")
    g.add_argument("--ckpt", default=os.path.join(os.environ.get("CKPT_DIR", f"{scratch}/diffmamba_ckpts"), "runs/runD_lr1e3/checkpoints/best.ckpt"))
    g.add_argument("--data-cache", default=os.environ.get("DATA_DIR", f"{scratch}/data"))
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--length", type=int, default=1024)
    g.add_argument("--seed", type=int, default=int(os.environ.get("MAMBA2PD_SEED", "0")))
    g.add_argument("--fake", action="store_true", help="use the CPU fake denoiser (tests/fakemodel.py) instead of a checkpoint")
    g.add_argument("--diffumamba-ckpt", default=os.environ.get("DIFFUMAMBA_CKPT") or None,
                   help="a src/diffumamba checkpoint (our from-paper DiffuMamba) instead of a Shiv/MDLM one; "
                        "--repo/--experiment/--ckpt are then unused (mamba2pd.diffumamba_adapter)")
    g.add_argument("--diffumamba-config", default=os.environ.get("DIFFUMAMBA_CONFIG") or None,
                   help="its config json (default: resolved_config.json next to the checkpoint)")
    g.add_argument("--mdlm", default=None, help="an MDLM checkpoint (HF id or dir, e.g. kuleshov-group/mdlm-no_flashattn-fp32-owt): ReMDM's OWT benchmark (mamba2pd.mdlm_adapter, docs/13 2026-12-03)")
    g.add_argument("--mdlm-salt", type=int, default=1, help="--mdlm: leading row-id positions the model never sees (distinct noise keys for unconditional rows)")
    g.add_argument("--llada", default=os.environ.get("LLADA_MODEL") or None,
                   help="LLaDA (HF id or local directory, e.g. GSAI-ML/LLaDA-8B-Instruct) as the frozen base "
                        "(mamba2pd.llada_adapter); the other model args are then unused")
    g.add_argument("--name", default=None, help="label of the base model in outputs (default: the checkpoint's run directory)")
    g.add_argument("--gen-ppl-model", default=os.environ.get("GEN_PPL_MODEL", "gpt2-large"),
                   help="causal LM that scores generative perplexity on the DiffuMamba path (MDLM's protocol)")
    g.add_argument("--fake-length", type=int, default=32)
    g.add_argument("--fake-vocab", type=int, default=16)


def _register_resolvers():
    """The MDLM configs use custom OmegaConf resolvers that main.py registers at import; mirror them."""
    import omegaconf
    import torch

    for name, fn in (
        ("cwd", os.getcwd),
        ("device_count", torch.cuda.device_count),
        ("eval", eval),
        ("div_up", lambda x, y: (x + y - 1) // y),
    ):
        try:
            omegaconf.OmegaConf.register_new_resolver(name, fn)
        except ValueError:
            pass  # already registered


def _install_repo_process_settings():
    """The two process-wide settings the DiffMamba repo's main.py installs at import.

    1. `torch.load(weights_only=False)`. PyTorch 2.6 flipped the default to True and Lightning passes
       it explicitly, so `Diffusion.load_from_checkpoint` would fail to unpickle the OmegaConf
       DictConfig in the checkpoint. The overlay pins torch 2.5.1 today, but TORCH_VERSION is an
       overridable env var and lightning is pinned only as >=2.0,<3, so without this every GPU CLI
       (collect, gate, dagger, diag, eval) dies at model load the day the overlay is rebuilt.
    2. `torch.set_float32_matmul_precision('high')` (TF32). Every number in docs/03 was produced with
       it on; leaving it off would change the fp32 matmuls of the logit head on A100/H100 -- exactly
       the last-bit kind of difference D0 exists to catch."""
    import torch
    real_load = getattr(torch, "_mamba2pd_real_load", None) or torch.load
    if not hasattr(torch, "_mamba2pd_real_load"):
        def _load(*a, **kw):
            kw["weights_only"] = False
            return real_load(*a, **kw)
        torch._mamba2pd_real_load = real_load
        torch.load = _load
    torch.set_float32_matmul_precision("high")


def load_model(repo: str, experiment: str, ckpt: str, data_cache: str, batch_size: int):
    """Compose the experiment config and load the checkpoint with EMA weights applied (as ppl_eval/sample_eval do)."""
    import hydra
    import torch

    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)
    _install_repo_process_settings()
    _register_resolvers()
    import dataloader  # noqa: E402  (from the DiffMamba repo)
    import diffusion   # noqa: E402

    with hydra.initialize_config_dir(version_base=None, config_dir=os.path.join(repo, "configs")):
        config = hydra.compose(
            config_name="config",
            overrides=[
                f"+experiment={experiment}", "mode=sample_eval", "wandb=null",
                f"eval.checkpoint_path={ckpt}", f"data.cache_dir={data_cache}",
                f"loader.eval_batch_size={batch_size}", "sampling.num_sample_batches=1",
            ],
        )
    tokenizer = dataloader.get_tokenizer(config)
    model = diffusion.Diffusion.load_from_checkpoint(ckpt, tokenizer=tokenizer, config=config)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    if getattr(model, "ema", None) is not None:
        params = itertools.chain(model.backbone.parameters(), model.noise.parameters())
        model.ema.store(params)
        model.ema.copy_to(itertools.chain(model.backbone.parameters(), model.noise.parameters()))
    model.backbone.eval(); model.noise.eval()
    return model, config


@dataclass
class ModelHandle:
    """What the CLIs need from a loaded model, real or fake."""
    name: str
    mask_index: int
    length: int
    device: str
    d_model: int
    forward_plain: Callable                      # (x, t) -> logp
    forward_aux: Optional[Callable]              # (x, t) -> (logp, aux); None if hooks unavailable
    decode: Callable[[object], list]             # tokens [B, L] -> list[str]
    encode: Callable[[str], list]                # text -> token ids
    gen_ppl: Optional[Callable[[list], float]]   # texts -> generative perplexity (GPT-2 Large)
    fake: object = None                          # the FakeDenoiser in fake mode
    model: object = None                         # the Lightning module in real mode
    capture: object = None                       # the AuxCapture in real mode


def build_model(args, want_aux: bool = True, want_ssd: bool = False) -> ModelHandle:
    """Load the checkpoint named by the model args (or the fake model) and wrap it."""
    import torch
    from mamba2pd.sampler import sampling_config
    torch.manual_seed(args.seed)
    if sampling_config().get("block_mode") == "blockar" and not getattr(args, "diffumamba_ckpt", None):
        raise ValueError("--block-mode blockar needs the DiffuMamba base (--diffumamba-ckpt); use --block-mode window otherwise")
    if getattr(args, "fake", False):
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        tests_dir = os.path.join(here, "tests")
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from fakemodel import FakeDenoiser
        fk = FakeDenoiser(vocab=args.fake_vocab, length=args.fake_length, seed=args.seed)
        V = args.fake_vocab

        def decode(tokens):
            return [" ".join(str(int(t)) for t in row) for row in tokens]

        def encode(text):
            return [int(s) % V for s in text.split()]

        def gen_ppl(texts):
            # a stand-in: mean token-level "surprise" of the decoded ids under the fake model's own targets
            rows = [torch.tensor(encode(t)) for t in texts]
            tgt = fk.target(len(rows))
            agree = torch.stack([(r[: fk.L] == tgt[i, : len(r)]).float().mean() for i, r in enumerate(rows)])
            return float(torch.exp(1.0 - agree).mean())

        return ModelHandle(name="fake", mask_index=fk.mask_index, length=fk.L, device="cpu", d_model=fk.d,
                           forward_plain=fk.plain(), forward_aux=fk, decode=decode, encode=encode, gen_ppl=gen_ppl, fake=fk)

    if getattr(args, "llada", None):
        from mamba2pd import llada_adapter
        t0 = time.time()
        frozen = llada_adapter.load_frozen_llada(args.llada)
        name = args.name or os.path.basename(str(args.llada).rstrip("/")) or "llada"
        log(f"loaded LLaDA {name} from {args.llada} on {frozen.device} in {time.time() - t0:.0f}s")
        if want_aux or want_ssd:
            log("WARNING: no hidden-state hooks for LLaDA; hidden features unavailable")
        return llada_adapter.build_handle(frozen, name, int(args.length), log=log)

    if getattr(args, "mdlm", None):
        from mamba2pd import mdlm_adapter
        t0 = time.time()
        frozen = mdlm_adapter.load_frozen_mdlm(args.mdlm, salt=int(getattr(args, "mdlm_salt", 1)))
        name = args.name or os.path.basename(str(args.mdlm).rstrip("/")) or "mdlm"
        log(f"loaded MDLM {name} from {args.mdlm} on {frozen.device} in {time.time() - t0:.0f}s (row salt {frozen.salt})")
        return mdlm_adapter.build_handle(frozen, name, int(args.length), log=log)

    if getattr(args, "diffumamba_ckpt", None):
        from mamba2pd.diffumamba_adapter import build_handle, default_config_path, load_frozen_diffumamba
        t0 = time.time()
        cfg_path = args.diffumamba_config or default_config_path(args.diffumamba_ckpt)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        frozen = load_frozen_diffumamba(cfg_path, args.diffumamba_ckpt, device)
        name = args.name or os.path.basename(os.path.dirname(os.path.abspath(args.diffumamba_ckpt))) or "diffumamba"
        log(f"loaded DiffuMamba {name} from {args.diffumamba_ckpt} ({cfg_path}) on {device} in {time.time() - t0:.0f}s")
        if int(args.length) != frozen.length:
            log(f"WARNING: --length {args.length} differs from the model's training context {frozen.length}")
        return build_handle(frozen, name, int(args.length), want_aux or want_ssd, gen_ppl_model=args.gen_ppl_model, log=log,
                            want_ssd=want_ssd)

    from mamba2pd.hooks import AuxCapture, make_forward
    t0 = time.time()
    model, config = load_model(args.repo, args.experiment, args.ckpt, args.data_cache, args.batch_size)
    device = str(next(model.backbone.parameters()).device)
    log(f"loaded {args.experiment} from {args.ckpt} on {device} in {time.time() - t0:.0f}s")
    capture = None
    forward_aux = None
    if want_aux or want_ssd:
        try:
            capture = AuxCapture(model, capture_ssd=want_ssd)
            forward_aux = make_forward(model, capture)
            log(f"hidden-state hooks attached ({capture.kind}, branches={capture.has_branches})")
        except Exception as e:  # noqa: BLE001
            log(f"WARNING: could not attach hidden-state hooks: {e!r}; hidden features unavailable")
    d_model = int(config.model.hidden_size)

    def decode(tokens):
        return model.tokenizer.batch_decode(tokens)

    def encode(text):
        return model.tokenizer(text)["input_ids"]

    def gen_ppl(texts):
        model.gen_ppl_metric.reset()
        model.compute_generative_perplexity(texts)
        return float(model.gen_ppl_metric.compute())

    # the hooks are registered on the modules, so a "plain" forward must switch them off, not merely
    # skip capture.pop(): every expert continuation and every oracle decode would otherwise copy three
    # block residuals and two mixer branches to float32 and pin the last set (AuxCapture.paused)
    forward_plain = make_forward(model, None, pause=capture)
    return ModelHandle(name=args.experiment, mask_index=model.mask_index, length=args.length, device=device,
                       d_model=d_model, forward_plain=forward_plain, forward_aux=forward_aux,
                       decode=decode, encode=encode, gen_ppl=gen_ppl, model=model, capture=capture)


def add_sampling_args(p: argparse.ArgumentParser) -> None:
    """--temperature / --top-p / --sampling-seed: how every sampler in the process draws tokens
    (mamba2pd.sampler.configure_sampling). 0 = greedy argmax, the original behaviour; the paper's
    sampler is ancestral, i.e. temperature 1."""
    g = p.add_argument_group("token sampling")
    g.add_argument("--temperature", type=float, default=0.0,
                   help="0 = commit the argmax token (greedy); >0 = draw from softmax(logp / T), state-keyed so resumes reproduce")
    g.add_argument("--top-p", type=float, default=1.0, help="nucleus for sampled decoding (1 = full vocabulary)")
    g.add_argument("--min-p", type=float, default=0.0,
                   help="min-p truncation: keep tokens with p >= min_p x p_max (needs --top-k > 0; 0 = off)")
    g.add_argument("--sampling-seed", type=int, default=0, help="global seed mixed into the per-state draws")
    g.add_argument("--rank-noise", type=float, default=0.0,
                   help="MaskGIT-style Gumbel noise (scale) on the confidence the fixed / uniform schedules rank by; 0 = off, "
                        "1e6 = random order")
    g.add_argument("--top-k", type=int, default=0,
                   help="restrict draws to the k most probable tokens before top-p (0 = exact top-p; 4096 makes the proposal "
                        "step cheap on the flat first steps, docs/06)")
    g.add_argument("--floor-mode", choices=("spread", "rate"), default="spread",
                   help="the controller's schedule floor per step: spread = ceil(remaining / steps_left) (extras shrink the floor), "
                        "rate = min(--floor-rate, remaining) (extras shorten the run)")
    g.add_argument("--floor-rate", type=int, default=8, help="positions per step of the rate floor (the reference sampler's p)")
    g.add_argument("--floor-by", choices=("extra", "rank"), default="extra",
                   help="how the controller's schedule floor is ranked: the controller's scores (extra) or the sampler's own "
                        "order (rank: use with a random-order reference so deployment keeps its order)")
    g.add_argument("--block-mode", choices=("off", "window", "blockar"), default="off",
                   help="block-wise decoding (docs/01 Phase 3): window = only the current block may be committed, model unchanged; "
                        "blockar = the paper's Block-AR inference (reverse scan inside each block, clean committed blocks)")
    g.add_argument("--block-len", type=int, default=0, help="block width for --block-mode (blocks aligned to the prompt end)")
    g.add_argument("--block-origin", type=int, default=None,
                   help="where the blocks start (default: --prefix-len when prompts are given, 0 without prompts)")
    g.add_argument("--block-time", choices=("block", "row"), default="block",
                   help="blockar's t input: per-position, clean on committed blocks (block, cacheable) or the row's masked "
                        "fraction (row: models fine-tuned with a scalar t)")
    g.add_argument("--eos-last", action="store_true",
                   help="rank EOS proposals after every other position (EOS-padded SFT models under confidence order)")
    g.add_argument("--conf-source", choices=("draw", "top1"), default="draw",
                   help="sampled decoding: the confidence policies select by -- the drawn token's log-probability (draw, the LCR "
                        "rule) or the position's top-1 log-probability (top1: selection independent of the draw, TPP)")


def apply_sampling_args(args) -> dict:
    """Install the parsed sampling arguments process-wide; returns the config for the output JSON."""
    from mamba2pd.sampler import configure_sampling
    mode = getattr(args, "block_mode", "off") or "off"
    origin = getattr(args, "block_origin", None)
    if origin is None and mode != "off":
        if hasattr(args, "prompts") and not getattr(args, "prompts", None):
            origin = 0                                   # unconditional decoding: the blocks start at position 0
        elif getattr(args, "prefix_len", None) is None:
            raise ValueError("--block-mode needs the prompt length: pass --prefix-len (or --block-origin)")
        else:
            origin = int(args.prefix_len)
    origin = 0 if origin is None else origin
    return configure_sampling(getattr(args, "temperature", 0.0), getattr(args, "top_p", 1.0), getattr(args, "sampling_seed", 0),
                              getattr(args, "rank_noise", 0.0), getattr(args, "floor_by", "extra"), getattr(args, "top_k", 0),
                              getattr(args, "floor_mode", "spread"), getattr(args, "floor_rate", 8),
                              mode, int(getattr(args, "block_len", 0) or 0) if mode != "off" else 0, int(origin),
                              getattr(args, "block_time", "block") or "block", bool(getattr(args, "eos_last", False)),
                              conf_source=getattr(args, "conf_source", "draw") or "draw",
                              min_p=float(getattr(args, "min_p", 0.0) or 0.0))


def add_label_dtype_arg(p: argparse.ArgumentParser) -> None:
    """--label-dtype {auto,fp32}: the precision of the EXPERT (labelling / relabelling) forwards."""
    p.add_argument("--label-dtype", choices=("auto", "fp32"), default="auto",
                   help="fp32 = run the expert continuations with autocast off (the D0 fallback of docs/01 "
                        "section 3.5 when bf16 scan kernels flip argmax ties); auto = the backbone's own bf16")
    p.add_argument("--stability-labels", action=argparse.BooleanOptionalAction, default=True,
                   help="with every expert relabelling also record the distributional labels label_tv (1 - TV between the "
                        "state's and the expert's commit-time sampling distribution) and label_coll (their collision "
                        "probability); --no-stability-labels skips the extra [n_masked, V] buffer")
    p.add_argument("--label-rollouts", type=int, default=1,
                   help="independent reference rollouts per relabelled state; the distributional labels are averaged over "
                        "them (K = 3 roughly doubles their test-retest reliability, docs/03); relabel cost scales with K")


def no_autocast():
    """Context manager that neutralises every `torch.amp.autocast` entered inside it.

    The D0 fallback ("if agreement < 99.5%, label in fp32") is not reachable by wrapping the forward in
    `autocast(enabled=False)`: the three DiffMamba backbones enter
    `torch.amp.autocast('cuda', dtype=torch.bfloat16)` UNCONDITIONALLY inside their own forward
    (models_dimamba.py:742, models_hybrid_dimamba.py:118, models_dit.py:372) and an inner autocast
    overrides an outer one. $REPO_DIR is outside this project's editable scope (.outerloop.yaml), so the
    only in-scope way to get fp32 labels is to make those inner contexts no-ops: `torch.amp.autocast` is
    swapped for a subclass that forces `enabled=False` and restored on the way out. The backbones look
    the class up on the `torch.amp` module at call time, so the swap reaches them. It is process-global
    while it is in effect, so it wraps one `torch.no_grad()` expert forward at a time and nothing else;
    `mamba2pd.expert` is single-threaded.

    The cost is real: fp32 is slower and uses more activation memory than bf16, and the relabel
    continuations are the NFE-dominant part of a round. Turn it on only when D0 says to."""
    import contextlib

    import torch

    @contextlib.contextmanager
    def cm():
        real = torch.amp.autocast

        class _Off(real):                                   # type: ignore[misc, valid-type]
            def __init__(self, *a, **kw):
                kw["enabled"] = False
                super().__init__(*a, **kw)

        torch.amp.autocast = _Off
        torch.autocast = _Off
        try:
            yield
        finally:
            torch.amp.autocast = real
            torch.autocast = real
    return cm()


def fp32_forward(forward: Callable) -> Callable:
    """Wrap a `forward(x, t)` so it runs with autocast neutralised (see `no_autocast`)."""
    def fn(x, t):
        with no_autocast():
            return forward(x, t)
    return fn


def label_forward(forward: Callable, label_dtype: str, handle: "ModelHandle", notes: Optional[list] = None) -> Callable:
    """The expert forward for `--label-dtype`: unchanged for 'auto' and in fake mode, fp32 otherwise."""
    if str(label_dtype) != "fp32" or getattr(handle, "fake", None) is not None:
        return forward
    if notes is not None:
        notes.append("--label-dtype fp32: expert/relabel forwards run with autocast neutralised (docs/01 section 3.5 D0)")
    log("--label-dtype fp32: expert forwards run with every nested torch.amp.autocast disabled")
    return fp32_forward(forward)


def load_prompts(path: Optional[str], handle: ModelHandle, prefix_len: int, n: Optional[int] = None,
                 variable: bool = False) -> Optional[list]:
    """Read a jsonl of {"text": ...} or {"ids": [...]} and return a list of prefix id lists of length
    prefix_len (shorter prompts are dropped). With `variable`, each prompt keeps its full length (>= prefix_len): the
    task prompts of scripts/sft/make_task_prompts.py fill a per-problem slot of 384 / 512 / 640 tokens. None if no path."""
    if not path:
        return None
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            ids = d["ids"] if "ids" in d else handle.encode(d["text"])
            if len(ids) >= prefix_len:
                out.append([int(i) for i in (ids if variable else ids[:prefix_len])])
            if n is not None and len(out) >= n:
                break
    return out


def initial_state(handle: ModelHandle, prompts: Optional[list], batch_rows: range, length: int):
    """Build the all-mask (unconditional) or prefix-conditioned initial x for a batch of prompt rows."""
    import torch
    from mamba2pd.sampler import State
    B = len(batch_rows)
    x = torch.full((B, length), handle.mask_index, dtype=torch.long)
    if prompts is not None:
        for j, r in enumerate(batch_rows):
            ids = prompts[r % len(prompts)]
            x[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return State(x=x.to(handle.device), step=0, budget=0)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
