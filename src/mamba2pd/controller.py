"""The learned lock controller g_phi (docs/01 Phase 2 "Controller", as amended by §3.5) and everything
needed to train and evaluate it offline from trace files.

What the controller computes. For every masked position i of a pre-commit state it reads the feature
vector built by mamba2pd.features and outputs a logit s_i; a threshold head reads the masked-mean of the
same features and outputs one tau per sequence; the decision logit is s_i - tau and the position is
locked when sigmoid(s_i - tau) > lock_p (0.95). The two-headed form is TraceLock's: the per-sequence
threshold lets the controller adapt its lock rate to how settled the whole sequence looks, without
changing the per-position ranking that FloorPlusExtras uses. The position-wise MLP is the Learn2PD/PRR
ablation; `encoder=True` adds one Transformer-encoder layer over the masked positions (TraceLock's
default) before the logit head, so a position can see how its neighbours are doing.

Why the normalisation lives inside the module. Feature groups have wildly different scales (log-probs,
entropies, PCA coordinates); the training-set mean/std are stored as buffers so that every consumer of a
checkpoint (the sampler, the gate, DAgger) gets identical behaviour without re-deriving statistics.

Why the loss is asymmetric. A false lock (label 0, locked) freezes a wrong token that a careful decoder
would still have changed and, on a Mamba backbone, contaminates every forward state to its right and
every backward state to its left (§3.5 component C); a missed lock (label 1, not locked) only costs one
more step. The BCE therefore weights label-0 positions by k_false (4 by default; the ablation grid is
1/2/4/8). A tiny L2 pull on tau ("center") removes the unidentifiable direction (s + c, tau + c).

Why the threshold starts high. tau is initialised at +2 so the untrained controller locks almost
nothing: the sampler then behaves like its schedule floor and the controller can only make things
faster as it learns, never break the first rollouts of a DAgger round.

Offline metrics (AUROC, AP, precision at the lock threshold, ECE) are inner-loop model-selection tools
only; the closed-loop selection (G gate, Gen PPL) is done by mamba2pd.gate / dagger, because offline
precision is blind to the self-confirmation trap described in §3.5.

Trace files follow the contract (one .pt per kept (row, step); see API_CONTRACT.md / mamba2pd.trace):
`feats` float16 [n, D] at the masked positions, `label` int8 [n] (1/0, -1 unknown), `commit`/`extras`/
`forced` bool [n], `meta` dict. Positions with label -1 never enter a loss or a metric.
"""
from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba2pd.features import FeatureSpec, Projection, make_feature_fn
from mamba2pd.policy import ControllerPolicy

PARAM_CAP = 1_000_000          # docs/01 §3.5: absolute cap replacing the "0.1% of the base model" rule
TAU_INIT = 2.0                 # initial sequence threshold (slow start: sigmoid(0 - 2) = 0.12 << lock_p)
TRACE_KEYS = ("feats", "label", "commit", "extras", "forced")


# --------------------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------------------
@dataclass
class ControllerConfig:
    """Architecture and loss hyper-parameters; serialised into the checkpoint (`config`)."""
    in_dim: int
    hidden: int = 256
    n_layers: int = 2
    dropout: float = 0.0
    encoder: bool = False
    d_enc: int = 128
    n_heads: int = 4
    lock_p: float = 0.95
    k_false: float = 4.0
    center: float = 1e-3
    feature_spec: dict = field(default_factory=dict)
    # "token": future stability by token equality (the trace's `label`); "tv": the distributional label
    # `label_tv` = 1 - TV(state's sampling distribution, expert's commit-time distribution), a soft target
    target: str = "token"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ControllerConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def spec(self) -> Optional[FeatureSpec]:
        return FeatureSpec.from_dict(self.feature_spec) if self.feature_spec else None


def _mlp(in_dim: int, hidden: int, n_layers: int, dropout: float, out_dim: int = 1) -> nn.Sequential:
    """`n_layers` hidden layers of width `hidden` with GELU (and dropout when > 0), then a linear head."""
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------------------------------
# the module
# --------------------------------------------------------------------------------------------------
class Controller(nn.Module):
    """Per-position lock logits plus a per-sequence threshold; see the module docstring.

    forward(feats [B, L, D], masked [B, L]) -> {"logit": [B, L], "tau": [B], "decision": [B, L]}.
    `masked` marks the positions that carry a feature vector (the masked positions of a pre-commit
    state at inference; the present positions of a padded trace batch in training). Unmasked positions
    are zeroed after normalisation so they contribute nothing to the encoder or to the threshold input;
    their outputs are meaningless and `lock_prob` maps them to 0.
    """

    def __init__(self, cfg: ControllerConfig):
        super().__init__()
        self.cfg = cfg
        spec = cfg.spec()
        if spec is not None and spec.dim() != cfg.in_dim:
            raise ValueError(f"cfg.in_dim={cfg.in_dim} but feature_spec has dim {spec.dim()}")
        D = int(cfg.in_dim)
        self.register_buffer("norm_mean", torch.zeros(D))
        self.register_buffer("norm_std", torch.ones(D))
        if cfg.encoder:
            self.embed = nn.Linear(D, cfg.d_enc)
            layer = nn.TransformerEncoderLayer(cfg.d_enc, cfg.n_heads, dim_feedforward=2 * cfg.d_enc,
                                               dropout=cfg.dropout, activation="gelu", batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            head_in = cfg.d_enc
        else:
            self.embed = None
            self.encoder = None
            head_in = D
        self.logit_head = _mlp(head_in, cfg.hidden, cfg.n_layers, cfg.dropout)
        self.tau_head = _mlp(D, cfg.hidden, 1, cfg.dropout)
        last = self.tau_head[-1]
        with torch.no_grad():
            last.weight.zero_()
            last.bias.fill_(TAU_INIT)
        n = count_params(self)
        assert n <= PARAM_CAP, f"controller has {n:,} parameters, above the cap of {PARAM_CAP:,} (docs/01 §3.5)"

    @torch.no_grad()
    def set_normalisation(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.norm_mean.copy_(mean.to(self.norm_mean))
        self.norm_std.copy_(std.to(self.norm_std).clamp(min=1e-3))

    def normalise(self, feats: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """(feats - mean) / std in float32, zero at unmasked positions and wherever the input is not
        finite (unmasked positions of the real model carry an infinite margin: logp is one-hot there)."""
        z = (feats.float() - self.norm_mean) / self.norm_std
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return z.masked_fill(~masked.unsqueeze(-1), 0.0)

    def forward(self, feats: torch.Tensor, masked: torch.Tensor) -> dict:
        masked = masked.bool()
        z = self.normalise(feats, masked)                                   # [B, L, D]
        n = masked.sum(dim=1, keepdim=True).float()                         # [B, 1]
        pooled = z.sum(dim=1) / n.clamp(min=1.0)                            # zeros for rows without masks
        tau = self.tau_head(pooled).squeeze(-1)                             # [B]
        h = z
        if self.encoder is not None:
            h = self.embed(z)
            pad = ~masked
            empty = ~masked.any(dim=1)
            if bool(empty.any()):
                # a fully padded row makes softmax produce NaN; attend to position 0 there (output unused)
                pad = pad.clone()
                pad[empty, 0] = False
            h = self.encoder(h, src_key_padding_mask=pad)
        logit = self.logit_head(h).squeeze(-1)                              # [B, L]
        return {"logit": logit, "tau": tau, "decision": logit - tau.unsqueeze(1)}

    @torch.no_grad()
    def lock_prob(self, feats: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """sigmoid(s_i - tau) at masked positions, 0 elsewhere. This is what ControllerPolicy calls at
        every denoising step. Accepts float16/float32 features and any leading shape (feats [..., L, D],
        masked [..., L]); the caller keeps the module in eval mode (make_policy does)."""
        masked = masked.bool()
        lead = masked.shape
        L, D = feats.shape[-2], feats.shape[-1]
        f = feats.reshape(-1, L, D)
        m = masked.reshape(-1, L)
        out = self.forward(f, m)
        p = torch.sigmoid(out["decision"]).masked_fill(~m, 0.0)
        return p.reshape(lead)


# --------------------------------------------------------------------------------------------------
# loss
# --------------------------------------------------------------------------------------------------
def controller_loss(out: dict, labels: torch.Tensor, masked: torch.Tensor, cfg: ControllerConfig,
                    sample_weight: Optional[torch.Tensor] = None, soft: Optional[torch.Tensor] = None) -> dict:
    """Weighted BCE-with-logits on the decision logit over valid = masked & (label >= 0).

    Label-0 positions (a lock now would be false) carry weight cfg.k_false, label-1 positions weight 1;
    `sample_weight` [B] multiplies whole rows (member balancing). The BCE is the weighted mean, so its
    scale does not drift with the positive rate of a batch. `center` = cfg.center * mean(tau^2) over the
    rows that have valid positions. Returns loss, bce, center, n_pos, n_neg (the last two as ints)."""
    decision = out["decision"].float()
    labels = labels.to(decision.device)
    if getattr(cfg, "target", "token") == "tv":
        if soft is None:
            raise ValueError("cfg.target == 'tv' needs the soft labels (batch['label_tv'])")
        soft = soft.to(decision.device).float()
        valid = masked.bool() & torch.isfinite(soft)
        target = soft.nan_to_num(0.0).clamp(0.0, 1.0)
    else:
        valid = masked.bool() & (labels >= 0)
        target = (labels > 0).float()
    # -[y log p + k (1 - y) log(1 - p)] / sum[y + k (1 - y)]: for hard labels exactly the weighted BCE with weight 1 on
    # positives and k_false on negatives; for soft labels the same with the false-lock mass (1 - y) weighted by k
    k = float(cfg.k_false)
    w_pos, w_neg = target * valid.float(), k * (1.0 - target) * valid.float()
    if sample_weight is not None:
        sw = sample_weight.to(decision).float().unsqueeze(1)
        w_pos, w_neg = w_pos * sw, w_neg * sw
    per = -(w_pos * F.logsigmoid(decision) + w_neg * F.logsigmoid(-decision))
    wsum = (w_pos + w_neg).sum()
    bce = per.sum() / wsum.clamp(min=1e-8)
    rows = valid.any(dim=1)
    tau = out["tau"].float()
    if bool(rows.any()):
        center = cfg.center * (tau[rows] ** 2).mean()
    else:
        center = tau.sum() * 0.0
    n_pos = int((valid & (target >= 0.5)).sum().item())
    n_neg = int((valid & (target < 0.5)).sum().item())
    return {"loss": bce + center, "bce": bce, "center": center, "n_pos": n_pos, "n_neg": n_neg}


# --------------------------------------------------------------------------------------------------
# trace files -> batches
# --------------------------------------------------------------------------------------------------
def load_trace(path: str) -> dict:
    """torch.load of one trace file (the contract's format; trusted files written by mamba2pd.trace)."""
    return torch.load(path, map_location="cpu", weights_only=False)


def member_of(path: str, meta: Optional[dict] = None) -> str:
    """The trace member: meta['member'] when present, else the parent directory (the contract's layout)."""
    if meta and meta.get("member"):
        return str(meta["member"])
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


_COLS_CACHE: dict = {}


def feature_columns(file_spec: dict, want_spec: dict) -> Optional[list]:
    """Column indices that select `want_spec`'s features (in its order) out of a trace written with `file_spec`
    (features.FeatureSpec.names), or None when some wanted feature is absent. Lets a controller be trained on a
    subset of the stored feature groups (ablations: confidence only, + hidden states, + Mamba branches) without
    re-collecting; at deployment the controller builds exactly its own spec's features."""
    key = (tuple(sorted(file_spec.items())), tuple(sorted(want_spec.items())))
    if key not in _COLS_CACHE:
        have = FeatureSpec.from_dict(file_spec).names()
        idx = {n: i for i, n in enumerate(have)}
        want = FeatureSpec.from_dict(want_spec).names()
        _COLS_CACHE[key] = [idx[n] for n in want] if all(n in idx for n in want) else None
    return _COLS_CACHE[key]


class TraceDataset(torch.utils.data.Dataset):
    """One item per trace file: feats float32 [n, D], label int8 [n], commit/extras/forced bool [n],
    weight (member weight), meta and path. Files with n == 0 and files whose label_source is not in
    `label_sources` yield None (collate_fn drops them); a file whose feature width or feature_spec differs
    from what the dataset expects raises, because mixing feature layouts silently would poison training.

    Training walks the same files once per epoch (thousands of times over a run), so the parsed records are
    memoised in a bounded in-process cache: at most `CACHE_BYTES` worth of records, filled in first-seen
    order and never evicted. `cache_files` is the hard entry cap; `make_loader` sizes it from the actual
    corpus so the cache is only kept when it can ever be read back:

    - the DataLoader visits each index exactly once per epoch, so a HIT needs epoch 2. A round-0 run is
      ~70,000 files and `--steps 2000 --batch-files 16` is 32,000 visits -- half an epoch -- so a cache
      over that set would only grow (2.8 GB at the old 4096-entry cap and the real n = 527, D = 651)
      and never serve anything.
    - a DataLoader with `num_workers > 0` and `persistent_workers=False` tears the workers down at the
      end of every `iter(loader)`, so each epoch starts with empty per-worker caches. `make_loader`
      therefore sets `persistent_workers` whenever there are workers.

    Set cache_files=0 to read every file from disk every time (`evaluate` and `scan_traces` do: they walk
    their files once). The cache is keyed by path and holds the record exactly as torch.load returned it,
    so it changes speed only, never what a batch contains."""

    CACHE_FILES = 4096
    CACHE_BYTES = 1 << 30      # 1 GiB of feature tensors per process, whatever the entry cap says

    def __init__(self, files: Sequence[str], in_dim: int, member_weights: Optional[dict] = None, *,
                 label_sources: Optional[Iterable[str]] = None, feature_spec: Optional[dict] = None,
                 cache_files: Optional[int] = None):
        self.files = list(files)
        self.in_dim = int(in_dim)
        self.member_weights = dict(member_weights or {})
        self.label_sources = set(label_sources) if label_sources is not None else None
        self.feature_spec = dict(feature_spec) if feature_spec is not None else None
        self.cache_files = self.CACHE_FILES if cache_files is None else int(cache_files)
        self._cache: dict[str, dict] = {}
        self._cache_bytes = 0

    def __len__(self) -> int:
        return len(self.files)

    def _load(self, path: str) -> dict:
        d = self._cache.get(path)
        if d is None:
            d = load_trace(path)
            if len(self._cache) < self.cache_files and self._cache_bytes < self.CACHE_BYTES:
                self._cache[path] = d
                f = d.get("feats")
                self._cache_bytes += int(f.numel() * f.element_size()) if torch.is_tensor(f) else 0
        return d

    def __getitem__(self, i: int):
        path = self.files[i]
        d = self._load(path)
        meta = dict(d.get("meta") or {})
        feats = d["feats"]

        if self.feature_spec is not None and meta.get("feature_spec") is not None \
                and dict(meta["feature_spec"]) != self.feature_spec:
            cols = feature_columns(dict(meta["feature_spec"]), self.feature_spec)
            if cols is None:
                raise ValueError(f"{path}: feature_spec {meta['feature_spec']} differs from {self.feature_spec} "
                                 "and does not contain its features")
            feats = feats[:, cols]
        if feats.dim() != 2 or feats.shape[1] != self.in_dim:
            raise ValueError(f"{path}: feats has shape {tuple(feats.shape)}, expected [n, {self.in_dim}]")
        if self.label_sources is not None and meta.get("label_source", "none") not in self.label_sources:
            return None
        n = int(feats.shape[0])
        if n == 0:
            return None
        member = member_of(path, meta)
        lt = d.get("label_tv")
        if lt is not None:
            lt = lt.float().reshape(n).clone()
            band = d.get("expert_band")
            if band is not None:          # decisions the floor makes anyway (= the expert's first step): no tv label
                lt[band.bool().reshape(n)] = float("nan")
        out = {
            "feats": feats.float(),
            "label": d["label"].to(torch.int8).reshape(n),
            "label_tv": lt if lt is not None else torch.full((n,), float("nan")),
            "weight": float(self.member_weights.get(member, 1.0)),
            "member": member,
            "meta": meta,
            "path": path,
        }
        for k in ("commit", "extras", "forced"):
            v = d.get(k)
            out[k] = v.bool().reshape(n) if v is not None else torch.zeros(n, dtype=torch.bool)
        return out


def collate_fn(items: list) -> Optional[dict]:
    """Pad a list of dataset items to [B, Nmax, ...]; None when every item was skipped.
    `present` marks real positions, `valid` = present & (label >= 0); labels are padded with -1."""
    items = [it for it in items if it is not None]
    if not items:
        return None
    B = len(items)
    Nmax = max(int(it["feats"].shape[0]) for it in items)
    D = int(items[0]["feats"].shape[1])
    feats = torch.zeros(B, Nmax, D)
    label = torch.full((B, Nmax), -1, dtype=torch.int8)
    label_tv = torch.full((B, Nmax), float("nan"))
    present = torch.zeros(B, Nmax, dtype=torch.bool)
    flags = {k: torch.zeros(B, Nmax, dtype=torch.bool) for k in ("commit", "extras", "forced")}
    for b, it in enumerate(items):
        n = int(it["feats"].shape[0])
        feats[b, :n] = it["feats"]
        label[b, :n] = it["label"]
        label_tv[b, :n] = it["label_tv"]
        present[b, :n] = True
        for k in flags:
            flags[k][b, :n] = it[k]
    return {
        "feats": feats, "label": label, "label_tv": label_tv, "present": present, "valid": present & (label >= 0),
        "valid_tv": present & torch.isfinite(label_tv),
        "weight": torch.tensor([it["weight"] for it in items], dtype=torch.float32),
        "n": torch.tensor([int(it["feats"].shape[0]) for it in items], dtype=torch.long),
        "member": [it["member"] for it in items], "meta": [it["meta"] for it in items],
        "path": [it["path"] for it in items], **flags,
    }


def make_loader(files: Sequence[str], in_dim: int, *, batch_files: int, shuffle: bool, seed: int = 0,
                member_weights: Optional[dict] = None, label_sources=None, feature_spec=None,
                num_workers: int = 0, cache_files: Optional[int] = None,
                steps: Optional[int] = None) -> torch.utils.data.DataLoader:
    """The training / evaluation loader over trace files.

    `cache_files` defaults to caching only when the cache can pay for itself: a single pass over the
    files (every `evaluate`, and any training run whose `steps x batch_files` is below one epoch) never
    reads an entry back, so it would just hold memory. Pass `steps` from the training loop to make that
    judgement; `cache_files=0` disables it outright.

    `persistent_workers` is on whenever there are workers: without it PyTorch respawns them on every
    `iter(loader)`, i.e. every epoch, and each fresh worker starts with an empty cache -- so with the
    `--workers 4` the Slurm jobs pass, the memo was dead and the run was ~1.5x slower than --workers 0."""
    if cache_files is None:
        visits = None if steps is None else int(steps) * max(int(batch_files), 1)
        cache_files = TraceDataset.CACHE_FILES if (visits is not None and visits > len(files)) else 0
    ds = TraceDataset(files, in_dim, member_weights, label_sources=label_sources, feature_spec=feature_spec,
                      cache_files=cache_files)
    g = torch.Generator().manual_seed(seed) if shuffle else None
    kw: dict = {}
    if num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return torch.utils.data.DataLoader(ds, batch_size=batch_files, shuffle=shuffle, generator=g,
                                       collate_fn=collate_fn, num_workers=num_workers, drop_last=False, **kw)


@dataclass
class TraceStats:
    """Streaming statistics over a sample of trace files: feature mean/std at labelled positions and the
    per-member file / position tallies used for member balancing."""
    mean: torch.Tensor
    std: torch.Tensor
    n_files: int = 0
    n_positions: int = 0
    n_positives: int = 0
    member_files: dict = field(default_factory=dict)
    member_positions: dict = field(default_factory=dict)


def scan_traces(files: Sequence[str], in_dim: int, max_files: int = 500, label_sources=None,
                feature_spec: Optional[dict] = None) -> TraceStats:
    """Read up to `max_files` files (evenly spaced through the list, so every member is represented) and
    accumulate float64 sums at positions with label >= 0. std is clamped at 1e-3 so constant features
    (e.g. the Mamba group on a Transformer backbone) normalise to zero instead of exploding."""
    files = list(files)
    if len(files) > max_files:
        idx = torch.linspace(0, len(files) - 1, max_files).round().long().tolist()
        files = [files[i] for i in idx]
    ds = TraceDataset(files, in_dim, label_sources=label_sources, feature_spec=feature_spec, cache_files=0)   # one pass
    s = torch.zeros(in_dim, dtype=torch.float64)
    s2 = torch.zeros(in_dim, dtype=torch.float64)
    st = TraceStats(mean=torch.zeros(in_dim), std=torch.ones(in_dim))
    for i in range(len(ds)):
        it = ds[i]
        if it is None:
            continue
        v = it["label"] >= 0
        f = it["feats"][v].double()
        f = torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
        s += f.sum(dim=0)
        s2 += (f * f).sum(dim=0)
        st.n_files += 1
        st.n_positions += int(v.sum())
        st.n_positives += int((it["label"] == 1).sum())
        st.member_files[it["member"]] = st.member_files.get(it["member"], 0) + 1
        st.member_positions[it["member"]] = st.member_positions.get(it["member"], 0) + int(v.sum())
    if st.n_positions > 0:
        mean = s / st.n_positions
        var = (s2 / st.n_positions - mean * mean).clamp(min=0.0)
        st.mean = mean.float()
        st.std = var.sqrt().float().clamp(min=1e-3)
    return st


def compute_norm(files: Sequence[str], in_dim: Optional[int] = None, max_files: int = 500) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean [D], std [D]) over labelled positions of up to `max_files` files. `in_dim` is read from the
    first file when omitted."""
    files = list(files)
    if in_dim is None:
        if not files:
            raise ValueError("compute_norm needs at least one file when in_dim is not given")
        in_dim = int(load_trace(files[0])["feats"].shape[1])
    st = scan_traces(files, in_dim, max_files=max_files)
    return st.mean, st.std


def member_balance_weights(member_files: dict, member_positions: dict, all_member_files: dict) -> dict:
    """Weights inverse to the (estimated) number of labelled positions per member, scaled so the
    position-weighted mean weight is 1. Position counts of the unscanned files are extrapolated from the
    scanned sample's positions-per-file of the same member."""
    global_per_file = sum(member_positions.values()) / max(sum(member_files.values()), 1)
    est = {}
    for m, nf in all_member_files.items():
        scanned = member_files.get(m, 0)
        per_file = member_positions[m] / scanned if scanned else global_per_file    # unscanned member: global rate
        est[m] = max(per_file * nf, 1.0)
    total = sum(est.values())
    k = len(est)
    return {m: (total / k) / p for m, p in est.items()}


# --------------------------------------------------------------------------------------------------
# metrics (pure torch)
# --------------------------------------------------------------------------------------------------
def _flat(scores: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.nan_to_num(scores.detach().float().reshape(-1).cpu(), nan=0.0, posinf=1e6, neginf=-1e6)
    y = labels.detach().reshape(-1).cpu()
    keep = y >= 0
    return s[keep], (y[keep] > 0)


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Mann-Whitney AUROC with average ranks for ties; NaN when one class is absent."""
    s, pos = _flat(scores, labels)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(s, stable=True)
    ss = s[order]
    n = ss.numel()
    ranks = torch.arange(1, n + 1, dtype=torch.float64)
    _, inv, counts = torch.unique_consecutive(ss, return_inverse=True, return_counts=True)
    group_sum = torch.zeros(counts.numel(), dtype=torch.float64).index_add_(0, inv, ranks)
    avg = (group_sum / counts.to(torch.float64))[inv]
    r = torch.empty(n, dtype=torch.float64)
    r[order] = avg
    u = r[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the precision-recall curve as the mean precision at each positive (sklearn's
    step-wise AP); NaN without positives."""
    s, pos = _flat(scores, labels)
    n_pos = int(pos.sum())
    if n_pos == 0:
        return float("nan")
    order = torch.argsort(s, descending=True, stable=True)
    yp = pos[order].to(torch.float64)
    tp = yp.cumsum(0)
    prec = tp / torch.arange(1, yp.numel() + 1, dtype=torch.float64)
    return float((prec * yp).sum() / n_pos)


def precision_recall_at(probs: torch.Tensor, labels: torch.Tensor, thr: float) -> dict:
    """Precision / recall / F0.5 of the rule prob > thr. Precision is 1.0 when nothing is locked (no
    false locks), recall 0.0 without positives. Also returns the counts and the accept rate."""
    p, pos = _flat(probs, labels)
    pred = p > thr
    tp = int((pred & pos).sum())
    fp = int((pred & ~pos).sum())
    fn = int((~pred & pos).sum())
    n = int(p.numel())
    precision = tp / (tp + fp) if tp + fp > 0 else 1.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    b2 = 0.25
    f05 = (1 + b2) * precision * recall / (b2 * precision + recall) if (b2 * precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f05": f05, "tp": tp, "fp": fp, "fn": fn,
            "n_pred": tp + fp, "accept_rate": (tp + fp) / n if n > 0 else 0.0}


def ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins on [0, 1]; NaN on empty input."""
    p, pos = _flat(probs, labels)
    n = p.numel()
    if n == 0:
        return float("nan")
    b = (p.clamp(0.0, 1.0) * n_bins).long().clamp(max=n_bins - 1)
    cnt = torch.zeros(n_bins, dtype=torch.float64).index_add_(0, b, torch.ones(n, dtype=torch.float64))
    conf = torch.zeros(n_bins, dtype=torch.float64).index_add_(0, b, p.double())
    acc = torch.zeros(n_bins, dtype=torch.float64).index_add_(0, b, pos.double())
    nz = cnt > 0
    gap = (acc[nz] / cnt[nz] - conf[nz] / cnt[nz]).abs()
    return float((gap * cnt[nz]).sum() / n)


def summarize(decision: torch.Tensor, labels: torch.Tensor, lock_p: float, soft: Optional[torch.Tensor] = None,
              k: float = 4.0) -> dict:
    """All offline metrics for a set of decision logits and labels (label -1 excluded).

    `fl_off` is None -- not 0.0 -- when nothing is locked. `precision_recall_at` reports precision 1.0
    on an empty prediction set, which is the right convention for a precision, but 1 - that is not a
    false-lock RATE: its denominator is 0. The G gate subtracts this number (directly with --ref-traces,
    or through the checkpoint's stored validation metrics without it), and a 0.0 there turns a gate with
    no offline evidence at all into an apparent pass."""
    probs = torch.sigmoid(decision.float())
    pr = precision_recall_at(probs, labels, lock_p)
    s, pos = _flat(decision, labels)
    n = int(s.numel())
    return {
        "n": n, "n_pos": int(pos.sum()), "pos_rate": float(pos.float().mean()) if n else float("nan"),
        "auroc": auroc(decision, labels), "ap": average_precision(decision, labels),
        "precision": pr["precision"], "recall": pr["recall"], "f05": pr["f05"],
        "fl_off": (1.0 - pr["precision"]) if pr["n_pred"] > 0 else None,
        "accept_rate": pr["accept_rate"], "n_locked": pr["n_pred"],
        "ece": ece(probs, labels), "lock_p": float(lock_p),
    } if soft is None else _summarize_soft(decision, soft, lock_p, pr, probs, labels, s, pos, n, k)


def _summarize_soft(decision, soft, lock_p, pr, probs, labels, s, pos, n, k: float = 4.0) -> dict:
    """summarize() for the distributional target: `labels` are the soft labels binarised at 0.5 (for AUROC / AP /
    precision / ECE), and the false-lock rate is the mean TV discrepancy of the locks, fl_off = mean(1 - y | prob >
    lock_p) (None when nothing is locked; a best-coupling measure, see expert._StabilityTracker); the binarised rate is
    kept as fl_off_binary. The k-weighted soft BCE is minimised at p = y / (y + k (1 - y)), so lock_p L locks where the
    predicted 1 - TV exceeds kL / (1 + (k - 1) L) (`y_at_lock_p`), and ece_soft compares p with that transform of y."""
    locked = probs > float(lock_p)
    n_locked = int(locked.sum())
    return {
        "n": n, "n_pos": int(pos.sum()), "pos_rate": float(pos.float().mean()) if n else float("nan"),
        "soft_mean": float(soft.mean()) if n else float("nan"),
        "auroc": auroc(decision, labels), "ap": average_precision(decision, labels),
        "precision": pr["precision"], "recall": pr["recall"], "f05": pr["f05"],
        "fl_off": float((1.0 - soft[locked]).mean()) if n_locked > 0 else None,
        "fl_off_binary": (1.0 - pr["precision"]) if pr["n_pred"] > 0 else None,
        "accept_rate": pr["accept_rate"], "n_locked": n_locked,
        "ece": ece(probs, labels), "ece_soft": _ece_soft(probs, soft / (soft + k * (1.0 - soft)).clamp_min(1e-8)),
        "lock_p": float(lock_p), "y_at_lock_p": k * float(lock_p) / (1.0 + (k - 1.0) * float(lock_p)), "target": "tv",
    }


def _ece_soft(probs: torch.Tensor, soft: torch.Tensor, n_bins: int = 10) -> float:
    """Calibration of the lock probability against the soft label (mean |mean prob - mean y| over equal-width bins)."""
    if probs.numel() == 0:
        return float("nan")
    idx = (probs.clamp(0, 1 - 1e-6) * n_bins).long()
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if bool(m.any()):
            tot += float(m.float().mean()) * abs(float(probs[m].mean()) - float(soft[m].mean()))
    return tot


@torch.no_grad()
def evaluate(model: Controller, files: Sequence[str], cfg: ControllerConfig, device="cpu", by_member: bool = True,
             *, batch_files: int = 32, label_sources=None, num_workers: int = 0, max_files: Optional[int] = None) -> dict:
    """Offline metrics of `model` on trace files: AUROC / AP of the decision logit, precision / recall /
    F0.5 at cfg.lock_p (fl_off = 1 - precision is the offline false-lock rate the G gate subtracts),
    accept rate, ECE, the weighted loss, tau statistics, and the same per member when `by_member`.
    Streams over the files; only one float per labelled position is kept in memory."""
    files = list(files)
    if max_files is not None and len(files) > max_files:
        idx = torch.linspace(0, len(files) - 1, max_files).round().long().tolist()
        files = [files[i] for i in idx]
    was_training = model.training
    model.eval()
    loader = make_loader(files, cfg.in_dim, batch_files=batch_files, shuffle=False, label_sources=label_sources,
                         feature_spec=cfg.feature_spec or None, num_workers=num_workers, cache_files=0)
    dec_all: list[torch.Tensor] = []
    lab_all: list[torch.Tensor] = []
    mem_all: list[torch.Tensor] = []
    taus: list[torch.Tensor] = []
    members: list[str] = []
    loss_sum = bce_sum = 0.0
    n_batches = n_files = 0
    tv_mode = getattr(cfg, "target", "token") == "tv"
    soft_all: list[torch.Tensor] = []
    for batch in loader:
        if batch is None:
            continue
        feats = batch["feats"].to(device)
        present = batch["present"].to(device)
        label = batch["label"].to(device)
        out = model(feats, present)
        soft_b = batch["label_tv"].to(device)
        ls = controller_loss(out, label, present, cfg, soft=soft_b)
        loss_sum += float(ls["loss"]); bce_sum += float(ls["bce"]); n_batches += 1
        n_files += len(batch["path"])
        if tv_mode:
            valid = batch["valid_tv"].to(device)
            soft_all.append(soft_b[valid].float().cpu())
            lab_all.append((soft_b[valid] >= 0.5).to(torch.int8).cpu())
        else:
            valid = batch["valid"].to(device)
            lab_all.append(label[valid].cpu())
        dec_all.append(out["decision"][valid].float().cpu())
        taus.append(out["tau"].float().cpu())
        if by_member:
            ids = []
            for m in batch["member"]:
                if m not in members:
                    members.append(m)
                ids.append(members.index(m))
            vkey = "valid_tv" if tv_mode else "valid"
            mid = torch.tensor(ids, dtype=torch.long).unsqueeze(1).expand_as(batch[vkey])
            mem_all.append(mid[batch[vkey]])
    if was_training:
        model.train()
    if not dec_all:
        res = summarize(torch.zeros(0), torch.zeros(0, dtype=torch.int8), cfg.lock_p)
        res.update({"n_files": 0, "loss": float("nan"), "bce": float("nan"), "tau_mean": float("nan"),
                    "tau_std": float("nan"), "members": {}})
        return res
    dec = torch.cat(dec_all)
    lab = torch.cat(lab_all)
    soft = torch.cat(soft_all) if tv_mode else None
    tau = torch.cat(taus)
    res = summarize(dec, lab, cfg.lock_p, soft=soft, k=float(cfg.k_false))
    res.update({"n_files": n_files, "loss": loss_sum / max(n_batches, 1), "bce": bce_sum / max(n_batches, 1),
                "tau_mean": float(tau.mean()), "tau_std": float(tau.std()) if tau.numel() > 1 else 0.0})
    if by_member:
        mem = torch.cat(mem_all)
        res["members"] = {m: summarize(dec[mem == i], lab[mem == i], cfg.lock_p, soft=None if soft is None else soft[mem == i],
                                       k=float(cfg.k_false)) for i, m in enumerate(members)}
    return res


# --------------------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------------------
def _lr_at(step: int, steps: int, lr: float, schedule: str, warmup: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    if schedule == "constant":
        return lr
    t = (step - warmup) / max(steps - warmup, 1)
    return lr * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))


EVAL_MAX_FILES = 2000
"""Validation files scored at each in-training evaluation (evenly spaced, so every member stays
represented). At real scale `--val-frac 0.1` leaves ~7,000 files, ~3 ms each to deserialise with a warm
page cache and several times that on the cluster filesystem; `--steps 2000 --eval-every 200` would spend
more time re-reading the validation split than the 2000 training steps spend reading the training one.
The final `evaluate` in train_controller.py uses the whole split."""


def train_controller(train_files: Sequence[str], val_files: Sequence[str], cfg: ControllerConfig, *,
                     steps: int = 2000, batch_files: int = 16, lr: float = 1e-4, wd: float = 0.01,
                     eval_every: int = 200, device="cpu", init_ckpt: Optional[str] = None,
                     member_weights: Optional[dict] = None, seed: int = 0, log_fn: Optional[Callable] = None,
                     lr_schedule: str = "cosine", label_sources=None, norm_files: int = 500,
                     num_workers: int = 0, grad_clip: float = 1.0,
                     eval_max_files: Optional[int] = EVAL_MAX_FILES) -> tuple[Controller, dict, dict]:
    """Train a Controller with AdamW on trace files; evaluate on `val_files` every `eval_every` steps and
    keep the best state by validation average precision (the offline inner-loop criterion; the
    closed-loop choice between checkpoints belongs to gate/dagger).

    Feature normalisation is estimated from `train_files` (up to `norm_files` of them) unless `init_ckpt`
    is given, in which case the checkpoint's weights and normalisation are kept so the warm start is
    consistent. Returns (model in its final state, history, best_state) where history holds the train
    loss curve, every validation result, `best_step` and `best_val`, and best_state is a CPU state_dict."""
    from mamba2pd.common import log as _log
    log_fn = log_fn or _log
    torch.manual_seed(seed)
    model = Controller(cfg).to(device)
    if init_ckpt:
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        old = ControllerConfig.from_dict(ck["config"])
        arch = ("in_dim", "hidden", "n_layers", "encoder", "d_enc", "n_heads")
        diff = {k: (getattr(old, k), getattr(cfg, k)) for k in arch if getattr(old, k) != getattr(cfg, k)}
        if diff:
            raise ValueError(f"init_ckpt {init_ckpt} architecture differs (ckpt, requested): {diff}")
        model.load_state_dict(ck["state_dict"])
        log_fn(f"initialised from {init_ckpt} (round {ck.get('round')}), normalisation kept")
    else:
        st = scan_traces(train_files, cfg.in_dim, max_files=norm_files, label_sources=label_sources,
                         feature_spec=cfg.feature_spec or None)
        model.set_normalisation(st.mean, st.std)
        log_fn(f"normalisation from {st.n_files} files / {st.n_positions} positions (pos rate "
               f"{st.n_positives / max(st.n_positions, 1):.3f})")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warmup = min(100, max(steps // 10, 1))
    loader = make_loader(train_files, cfg.in_dim, batch_files=batch_files, shuffle=True, seed=seed,
                         member_weights=member_weights, label_sources=label_sources,
                         feature_spec=cfg.feature_spec or None, num_workers=num_workers, steps=steps)
    history: dict = {"train": [], "val": [], "best_step": -1, "best_val": None,
                     "train_positions_seen": 0, "train_positives_seen": 0, "skipped_batches": 0, "steps": 0}
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ap = -math.inf
    use_weights = member_weights is not None

    def run_eval(step: int):
        nonlocal best_state, best_ap
        if not val_files:
            return
        m = evaluate(model, val_files, cfg, device, by_member=True, batch_files=max(batch_files, 32),
                     label_sources=label_sources, num_workers=num_workers, max_files=eval_max_files)
        m["step"] = step
        history["val"].append(m)
        ap = m["ap"]
        if getattr(cfg, "target", "token") == "tv":
            # the soft objective itself: AP against labels binarised at 0.5 is blind to the region lock_p acts on
            crit = -float(m["bce"]) if m.get("n") else float("nan")
        else:
            crit = ap
        better = (not math.isnan(crit)) and crit > best_ap
        if better:
            best_ap = crit
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history["best_step"] = step
            history["best_val"] = m
        log_fn(f"step {step}: val auroc={m['auroc']:.4f} ap={ap:.4f} prec@{cfg.lock_p}={m['precision']:.4f} "
               f"recall={m['recall']:.4f} accept={m['accept_rate']:.4f} ece={m['ece']:.4f} tau={m['tau_mean']:.2f}"
               + (" *" if better else ""))

    model.train()
    step = 0
    empty_streak = 0
    window: list[float] = []
    t0 = time.time()
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            if batch is None:
                empty_streak += 1
                history["skipped_batches"] += 1
                if empty_streak > 1000:
                    raise RuntimeError("1000 consecutive empty batches: no labelled positions in the training files")
                continue
            empty_streak = 0
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, steps, lr, lr_schedule, warmup)
            feats = batch["feats"].to(device)
            present = batch["present"].to(device)
            label = batch["label"].to(device)
            out = model(feats, present)
            ls = controller_loss(out, label, present, cfg, sample_weight=batch["weight"].to(device) if use_weights else None,
                                 soft=batch["label_tv"].to(device))
            opt.zero_grad(set_to_none=True)
            ls["loss"].backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            step += 1
            history["train_positions_seen"] += ls["n_pos"] + ls["n_neg"]
            history["train_positives_seen"] += ls["n_pos"]
            window.append(ls["loss"].item())
            if step % max(eval_every // 4, 1) == 0 or step == steps:
                history["train"].append({"step": step, "loss": sum(window) / len(window), "bce": ls["bce"].item(),
                                         "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)})
                log_fn(f"step {step}/{steps}: loss={sum(window) / len(window):.4f} lr={opt.param_groups[0]['lr']:.2e}")
                window = []
            if step % eval_every == 0 or step == steps:
                run_eval(step)
        if len(loader) == 0:
            raise RuntimeError("no training files")
    history["steps"] = step
    if history["best_step"] < 0:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history["best_step"] = step
    model.eval()
    return model, history, best_state


# --------------------------------------------------------------------------------------------------
# checkpoints and policies
# --------------------------------------------------------------------------------------------------
def save_controller(path: str, model: Controller, cfg: ControllerConfig, projection_state: Optional[dict],
                    d_model: Optional[int], metrics: dict, round_idx: int, sources: Sequence[str]) -> None:
    """Write the contract's checkpoint: state_dict, feature_spec, projection state, d_model, the
    normalisation buffers (also inside state_dict; duplicated for readers that do not build a Controller),
    config, metrics, round and the trace sources."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    proj = None
    if projection_state is not None:
        proj = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in projection_state.items()}
    torch.save({
        "state_dict": sd,
        "feature_spec": dict(cfg.feature_spec),
        "projection": proj,
        "d_model": int(d_model) if d_model is not None else None,
        "norm_mean": sd["norm_mean"].clone(),
        "norm_std": sd["norm_std"].clone(),
        "config": cfg.to_dict(),
        "metrics": copy.deepcopy(metrics),
        "round": int(round_idx),
        "sources": [str(s) for s in sources],
    }, path)


def projection_from_state(state: dict, d_model: Optional[int] = None) -> Projection:
    """Rebuild a features.Projection from a saved state_dict (`weight` [d, k], `mean` [d], `fitted`);
    shapes come from the weight so the caller's d_model is only a consistency check."""
    w = state["weight"]
    d, k = int(w.shape[0]), int(w.shape[1])
    if d_model is not None and int(d_model) != d:
        raise ValueError(f"projection weight is [{d}, {k}] but d_model={d_model}")
    proj = Projection(d, k)
    sd = {key: state[key] for key in ("weight", "mean", "fitted") if key in state}
    proj.load_state_dict(sd, strict=False)
    if "fitted" not in sd:
        proj.fitted.fill_(bool(w.abs().sum() > 0))
    return proj


def load_projection_file(path: str) -> tuple[Projection, int]:
    """Read `<run_dir>/projection.pt` (a Projection state_dict, possibly wrapped as {"state_dict", "d_model",
    "k"}) and return (Projection, d_model)."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" in obj:
        proj = projection_from_state(obj["state_dict"], obj.get("d_model"))
    else:
        proj = projection_from_state(obj)
    return proj, proj.d_model


def load_controller(path: str, device="cpu") -> tuple[Controller, FeatureSpec, Optional[Projection], dict]:
    """Read a checkpoint written by save_controller. Returns (Controller in eval mode on `device`,
    FeatureSpec, Projection or None, the raw checkpoint dict). The controller carries its normalisation
    in its buffers, so lock_prob is ready to use."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ControllerConfig.from_dict(ck["config"])
    if not cfg.feature_spec:
        cfg.feature_spec = dict(ck.get("feature_spec") or {})
    model = Controller(cfg)
    model.load_state_dict(ck["state_dict"])
    if "norm_mean" in ck and "norm_std" in ck:
        model.set_normalisation(ck["norm_mean"], ck["norm_std"])
    model.to(device).eval()
    spec = FeatureSpec.from_dict(ck["feature_spec"])
    proj = None
    if ck.get("projection") is not None:
        proj = projection_from_state(ck["projection"], ck.get("d_model")).to(device)
    return model, spec, proj, ck


def make_policy(ckpt_path: str, device="cpu", lock_p: Optional[float] = None) -> tuple[ControllerPolicy, FeatureSpec, Optional[Projection]]:
    """Build the ControllerPolicy the sampler runs (used by eval / gate / dagger): the checkpoint's
    controller, its feature closure (spec + projection) and its lock threshold unless overridden."""
    model, spec, proj, ck = load_controller(ckpt_path, device)
    if spec.hidden and spec.proj_dim > 0 and proj is None:
        raise ValueError(f"{ckpt_path}: feature spec needs hidden-state projections but the checkpoint has none")
    p = float(lock_p) if lock_p is not None else float(model.cfg.lock_p)
    return ControllerPolicy(model, make_feature_fn(spec, proj), p), spec, proj


__all__ = [
    "PARAM_CAP", "TAU_INIT", "ControllerConfig", "Controller", "controller_loss", "count_params",
    "load_trace", "member_of", "TraceDataset", "collate_fn", "make_loader", "TraceStats", "scan_traces",
    "compute_norm", "member_balance_weights", "auroc", "average_precision", "precision_recall_at", "ece",
    "EVAL_MAX_FILES",
    "summarize", "evaluate", "train_controller", "save_controller", "projection_from_state",
    "load_projection_file", "load_controller", "make_policy",
]
