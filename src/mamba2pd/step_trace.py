"""Per-pass record of what a decoder wrote, for a few rows (`mamba2pd.eval --trace-out`; the step-by-step viewer in
`site/decode-viewer`). For every pass of a traced row it keeps

  commits: each committed position with the token written, its log-probability and the entropy of the model's
           distribution there (untempered), and the top-3 alternatives;
  skipped: the `n_skipped` most confident masked positions that were NOT committed (argmax token, its log-prob);
  masked_before: how many positions were still masked;

and for every forward of the guarded Gibbs sweeps, each redraw whose proposal differs from the current token
(old token, new token, its log-prob, kept or rejected by the repetition guard). Positions are relative to the
generated region (0 = first generated position). Only the traced rows pay the extra vocabulary pass.
"""
from __future__ import annotations

import json
import os
from typing import Iterable, Optional

import torch


def _entropy(lp: torch.Tensor) -> torch.Tensor:
    lp = lp.float()
    p = lp.exp()
    return -torch.where(p > 0, p * lp, torch.zeros_like(lp)).sum(dim=-1)


class StepTrace:
    def __init__(self, rows: Iterable[int], prefix_len: int, n_alts: int = 3, n_skipped: int = 5):
        self.rows = set(int(r) for r in rows)
        self.prefix_len = int(prefix_len)
        self.n_alts, self.n_skipped = int(n_alts), int(n_skipped)
        self.passes: dict[int, list] = {r: [] for r in self.rows}
        self.sweeps: dict[int, list] = {r: [] for r in self.rows}

    def _alts(self, lp_row: torch.Tensor) -> list:
        v, i = lp_row.float().topk(self.n_alts)
        return [[int(t), round(float(x), 4)] for t, x in zip(i.tolist(), v.tolist()) if x > float("-inf")]

    @torch.no_grad()
    def on_pass(self, slots: list, step_b: torch.Tensor, commit: torch.Tensor, pred: torch.Tensor, logp: torch.Tensor,
                masked: torch.Tensor) -> None:
        for b, row in enumerate(slots):
            if row not in self.rows:
                continue
            m, c = masked[b], commit[b]
            cpos = c.nonzero(as_tuple=True)[0]
            lp = logp[b]
            commits = []
            if cpos.numel():
                lpc = lp.index_select(0, cpos)
                H = _entropy(lpc)
                toks = pred[b].index_select(0, cpos)
                tlp = lpc.gather(-1, toks.unsqueeze(-1)).squeeze(-1)
                for k, pos in enumerate(cpos.tolist()):
                    commits.append({"pos": pos - self.prefix_len, "tok": int(toks[k]), "lp": round(float(tlp[k]), 4),
                                    "H": round(float(H[k]), 4), "alts": self._alts(lpc[k])})
            skipped = []
            rest = (m & ~c).nonzero(as_tuple=True)[0]
            if rest.numel() and self.n_skipped:
                top1, arg = lp.index_select(0, rest).float().max(dim=-1)
                order = top1.argsort(descending=True)[: self.n_skipped]
                for k in order.tolist():
                    skipped.append({"pos": int(rest[k]) - self.prefix_len, "tok": int(arg[k]), "lp": round(float(top1[k]), 4)})
            self.passes[row].append({"t": int(step_b[b]), "masked_before": int(m.sum()), "commits": commits,
                                     "skipped": skipped})

    @torch.no_grad()
    def on_sweep(self, sweep: int, r: int, row_ids: list, sel: torch.Tensor, pred: torch.Tensor, old: torch.Tensor,
                 new: torch.Tensor, logp: torch.Tensor) -> None:
        for b, row in enumerate(row_ids):
            if row not in self.rows:
                continue
            s = sel[b]
            ch = (s & (pred[b] != old[b])).nonzero(as_tuple=True)[0]
            changes = []
            if ch.numel():
                tlp = logp[b].index_select(0, ch).gather(-1, pred[b].index_select(0, ch).unsqueeze(-1)).squeeze(-1)
                for k, pos in enumerate(ch.tolist()):
                    changes.append({"pos": pos - self.prefix_len, "old": int(old[b, pos]), "new": int(pred[b, pos]),
                                    "lp": round(float(tlp[k]), 4), "kept": bool(new[b, pos] == pred[b, pos])})
            self.sweeps[row].append({"sweep": int(sweep), "r": int(r), "redraws": int(s.sum()), "changes": changes})

    def dump(self, path: str, tokens: torch.Tensor, prompt_ids: Optional[list] = None, nfe: Optional[list] = None,
             meta: Optional[dict] = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            for row in sorted(self.rows):
                if row >= tokens.shape[0]:
                    continue
                ids = tokens[row].tolist()
                fh.write(json.dumps({"row": row, "prompt_id": None if prompt_ids is None else prompt_ids[row],
                                     "nfe": None if nfe is None else int(nfe[row]),
                                     "prefix_len": self.prefix_len, "prefix_ids": ids[: self.prefix_len],
                                     "final_ids": ids[self.prefix_len:], "passes": self.passes[row],
                                     "sweeps": self.sweeps[row], **(meta or {})}) + "\n")
