#!/usr/bin/env python3
"""Ouro v3. Entrenamiento secuencial sobre shard 0 con exportación HF y reanudación."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import unicodedata
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from modeling_ouro import (
    OuroConfig,
    OuroForCausalLM,
    build_flex_block_masks,
    count_params,
    probe_flex_attention,
    probe_grouped_mm,
)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARDS = ("data/train-00000-of-00004.parquet",)
_TOK_REL = Path("tokenizer/spanislm-16k-baseline/tokenizer.json")
TOK_FILE = ROOT / _TOK_REL
if not TOK_FILE.is_file():
    TOK_FILE = Path("/content/parametro-golfo") / _TOK_REL

VOCAB = 16384
CTX = 1000
MAX_UNIQUE_ROWS = 500_000
OURO_TOKENS = 691_200_000  # 10.800 pasos de 64 filas con FlexAttention, incluyendo los bloques parciales.
MAX_FLOPS_BUDGET = 295_000_000_000_000_000
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)

_BF16_CAPABLE_CACHE: dict[int, bool] = {}


def _is_bf16_capable(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = torch.cuda.current_device() if device.index is None else int(device.index)
    val = _BF16_CAPABLE_CACHE.get(idx)
    if val is None:
        val = torch.cuda.get_device_capability(device)[0] >= 8
        _BF16_CAPABLE_CACHE[idx] = val
    return val


# Reponderación progresiva en 3 fases activa desde el paso 0, alineada con 40/20/20/20 + 50 % FineWiki + BPB.
_LANG_TO_ID: dict[str, int] = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
# La mezcla de datos es 70/10/10/10. Las razones de importancia dan 40/20/20/20.
_LANG_WEIGHTS = np.array([4 / 7, 2, 2, 2, 1], dtype=np.float32)


def reweight_ramp(progress: float) -> float:
    return float(np.interp(progress, [0, 0.55, 0.80, 1], [0, 0.25, 0.85, 1]))


def compute_router_weights(lang_ids, row_avg_bytes):
    w = _LANG_WEIGHTS[lang_ids] * np.maximum(row_avg_bytes, 1.0) ** 0.35
    return w / w.mean()


def dropout_schedule_scale(progress: float, start_frac: float = 0.60, ramp_frac: float = 0.05) -> float:
    """Escala de dropout multi-época: 0 en época 1 (< start_frac) y rampa suave a 1,0 en época 2."""
    if start_frac <= 0.0:
        return 1.0
    if progress < start_frac:
        return 0.0
    if ramp_frac <= 0.0:
        return 1.0
    return min((progress - start_frac) / ramp_frac, 1.0)


def load_token_byte_lengths(tok_file: Path = TOK_FILE, vocab_size: int = VOCAB) -> np.ndarray:
    """Calcula la longitud exacta en bytes UTF-8 de cada token del tokenizador oficial (0 en especiales)."""
    data = json.loads(tok_file.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    if len(vocab) != vocab_size:
        raise ValueError(f"Tamaño de vocabulario inesperado en {tok_file}: {len(vocab)} != {vocab_size}")
    special_ids = {int(a["id"]) for a in data.get("added_tokens", []) if a.get("special")}
    is_byte_level = (data.get("decoder") or {}).get("type") == "ByteLevel"
    lengths = np.zeros(vocab_size, dtype=np.int32)
    for tok_str, tid in vocab.items():
        idx = int(tid)
        if idx in special_ids:
            lengths[idx] = 0
        elif is_byte_level:
            # En BPE ByteLevel, cada carácter del vocabulario corresponde exactamente a 1 byte UTF-8.
            lengths[idx] = len(tok_str)
        else:
            lengths[idx] = len(tok_str.encode("utf-8"))
    return lengths


def init_morphology(model, tok_file: Path = TOK_FILE):
    """Invierte ByteLevel antes de normalizar. Los fragmentos UTF-8 incompletos conservan su identidad."""
    data = json.loads(tok_file.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    cfg = model.config
    if data["decoder"]["type"] != "ByteLevel" or set(vocab.values()) != set(range(cfg.vocab_size)):
        raise ValueError("Se requiere el vocabulario ByteLevel oficial")
    byte_map = {chr(i): i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174}
    missing = sorted(set(range(256)) - set(byte_map.values()))
    byte_map.update({chr(256 + i): b for i, b in enumerate(missing)})
    special = {a["id"] for a in data["added_tokens"] if a["special"]}
    canonical = {}
    canon = np.arange(cfg.vocab_size, dtype=np.int64)
    grams = np.zeros(model.morph.morph_ngrams.shape, dtype=np.int64)

    def bucket(feature):
        return 1 + zlib.crc32(feature.encode()) % (cfg.morph_buckets - 1)

    for token, idx in sorted(vocab.items(), key=lambda entry: entry[1]):
        if idx in special:
            continue
        try:
            word = bytes(byte_map[c] for c in token).decode("utf-8")
        except UnicodeDecodeError:
            continue
        word = unicodedata.normalize("NFKC", word).casefold().lstrip()
        word = "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
        if not word:
            continue
        canon[idx] = canonical.setdefault(word, idx)
        for offset, n in enumerate((3, 4)):
            if len(word) >= n:
                grams[idx, offset] = bucket("^" + word[:n])
                grams[idx, offset + 2] = bucket(word[-n:] + "$")
        features = list(dict.fromkeys(bucket(word[i:i+n]) for n in (2, 3, 4) for i in range(len(word) - n + 1)))
        if len(features) > grams.shape[1] - 4:
            raise ValueError(f"Demasiados n-gramas para el token {idx}")
        grams[idx, 4:4 + len(features)] = features
    model.morph.canon_id.copy_(torch.from_numpy(canon))
    model.morph.morph_ngrams.copy_(torch.from_numpy(grams))


def _slice_cyclic(arr: np.ndarray, start: int, count: int) -> np.ndarray:
    """Extrae `count` elementos secuenciales envolviendo cíclicamente por el índice 0 sin copiar salvo en el cruce."""
    n = len(arr)
    if n <= 0:
        raise ValueError("El array de datos está vacío")
    s = start % n
    if s + count <= n:
        return arr[s : s + count]
    idx = np.arange(start, start + count, dtype=np.int64) % n
    return arr[idx]


def compute_phase_row_weights(
    lang_ids: np.ndarray | None,
    is_wiki: np.ndarray | None,
    progress: float,
    row_avg_bytes: np.ndarray | None = None,
    bpb_row_alpha: float = 0.45,
    batch_size: int | None = None,
) -> np.ndarray:
    """Calcula pesos por fila en 3 fases (idioma + fuente + sensibilidad BPB 1/bytes_fila), normalizados a media 1."""
    ramp = reweight_ramp(progress)
    if lang_ids is not None:
        w = _LANG_WEIGHTS[lang_ids].copy()
    else:
        n = len(is_wiki) if is_wiki is not None else len(row_avg_bytes) if row_avg_bytes is not None else batch_size
        w = np.ones(n, dtype=np.float32)
    if is_wiki is not None:
        w *= 1 + 3 * is_wiki
    if row_avg_bytes is not None:
        w *= (5.0 / np.clip(row_avg_bytes, 2.5, 8.0)) ** bpb_row_alpha
    w **= ramp
    mean_w = float(w.mean()) if w.size else 1.0
    if mean_w > 1e-6:
        w /= mean_w
    return w


@torch.no_grad()
def _ns5_core(x: torch.Tensor, steps: int = 5, tile: int = 192) -> torch.Tensor:
    """Ejecuta pasos de Newton-Schulz sobre [N, small, large] normalizado, en tiles L2-residentes."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    if x.ndim == 2:
        for _ in range(steps):
            aa = torch.mm(x, x.transpose(-2, -1))
            poly = torch.addmm(aa, aa, aa, beta=b, alpha=c)
            x = torch.addmm(x, poly, x, beta=a)
        return x
    n = x.size(0)
    if tile > 0 and n > tile:
        for xt in x.split(tile):
            xt.copy_(_ns5_core(xt, steps, tile=0))
        return x
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(-2, -1))
        poly = torch.baddbmm(aa, aa, aa, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    return x


@torch.no_grad()
def _zeropower_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    x = g.float()
    denom = x.norm(dim=(-2, -1), keepdim=True).add_(1e-7)
    if _is_bf16_capable(g.device):
        x = (x / denom).bfloat16()
    else:
        x = x / denom
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1)
    shape = x.shape
    if x.ndim > 3:
        x = x.flatten(0, -3)  # [L, E, 2, I, D] -> [2LE, I, D], sin mezclar capas, expertos ni ramas.
    if not x.is_contiguous():
        x = x.contiguous()
    x = _ns5_core(x, steps=steps, tile=192)
    x = x.view(shape)
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


def _muon_3d_nesterov_prep(
    g: torch.Tensor,
    buf: torch.Tensor,
    active: torch.Tensor,
    mu_t: torch.Tensor,
    chunks: int,
    split_dim: int,
    transposed: bool,
    use_bf16: bool,
) -> torch.Tensor:
    """Fusiona Nesterov in-place + split/transposición + norma + cast BF16 sin materializar u FP32."""
    buf_new = buf * mu_t + g
    buf.copy_(torch.where(active[:, None, None], buf_new, buf))
    u = g + mu_t * buf_new
    e, r, c = u.shape
    if chunks > 1 and split_dim == -1:
        cols = c // chunks
        u_v = u.view(e, r, chunks, cols)
        x = u_v.permute(0, 2, 3, 1) if transposed else u_v.permute(0, 2, 1, 3)
    elif chunks > 1 and split_dim == 0:
        rows = r // chunks
        u_v = u.view(e, chunks, rows, c)
        x = u_v.transpose(-2, -1) if transposed else u_v
    else:
        x = u.transpose(-2, -1) if transposed else u

    xf = x.float()
    denom = xf.norm(dim=(-2, -1), keepdim=True).add_(1e-7)
    xn = (xf / denom).bfloat16() if use_bf16 else (xf / denom)
    return xn.reshape(-1, xn.size(-2), xn.size(-1)).contiguous()


def _apply_normuon(
    o_f: torch.Tensor,
    v_row: torch.Tensor,
    beta2: float,
    red_dim: int,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """NorMuon con conservación exacta de norma Frobenius (evita explosión en paso 1 y normaliza por salida)."""
    v_cur = o_f.square().mean(dim=red_dim, keepdim=True)
    v_upd = torch.where(v_row == 0.0, v_cur, beta2 * v_row + (1.0 - beta2) * v_cur)
    v_new = torch.where(active_mask, v_upd, v_row) if active_mask is not None else v_upd
    v_row.copy_(v_new)
    o_scaled = o_f * v_new.clamp_min(1e-10).pow(-0.25)
    n_orig = o_f.norm(dim=(-2, -1), keepdim=True)
    n_scaled = o_scaled.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    return o_scaled * (n_orig / n_scaled)


def _muon_3d_apply_update(
    p: torch.Tensor,
    orth: torch.Tensor,
    active: torch.Tensor,
    lr_t: torch.Tensor,
    wd: float,
    scale: float,
    chunks: int,
    split_dim: int,
    transposed: bool,
    cautious_wd: bool,
    v_row: torch.Tensor | None = None,
    beta2: float = 0.95,
) -> None:
    """Aplica NorMuon (opcional) + Cautious WD + paso Muon 3D desde orth BF16 en un único núcleo fusionado."""
    e, r, c = p.shape
    if v_row is not None:
        # [E,in,out] en grouped_mm, frente a [out,in] en nn.Linear.
        o_ns = orth.view(e, chunks, orth.size(-2), orth.size(-1)).float()
        orth_eff = _apply_normuon(o_ns, v_row, beta2, -1 if transposed else -2, active[:, None, None, None])
    else:
        orth_eff = orth

    if chunks > 1 and split_dim == -1:
        cols = c // chunks
        p_v = p.view(e, r, chunks, cols)
        o_v = (
            orth_eff.view(e, chunks, cols, r).permute(0, 3, 1, 2)
            if transposed
            else orth_eff.view(e, chunks, r, cols).permute(0, 2, 1, 3)
        )
        act_v = active[:, None, None, None]
    elif chunks > 1 and split_dim == 0:
        rows = r // chunks
        p_v = p.view(e, chunks, rows, c)
        o_v = (
            orth_eff.view(e, chunks, c, rows).transpose(-2, -1)
            if transposed
            else orth_eff.view(e, chunks, rows, c)
        )
        act_v = active[:, None, None, None]
    else:
        p_v = p
        o_v = orth_eff.view(e, c, r).transpose(-2, -1) if transposed else orth_eff.view(e, r, c)
        act_v = active[:, None, None]

    o_f = o_v.to(p.dtype)
    if wd > 0.0:
        if cautious_wd:
            decayed = torch.where((o_f * p_v) >= 0, p_v - (lr_t * wd) * p_v, p_v)
        else:
            decayed = p_v * (1.0 - lr_t * wd)
    else:
        decayed = p_v
    updated = decayed - (lr_t * scale) * o_f
    p.copy_(torch.where(act_v, updated, p_v).reshape(e, r, c))


class SimpleMuon(torch.optim.Optimizer):
    """NorMuon/Muon 2D/3D con Newton-Schulz L2-residente (5/3 pasos), split, escalado RMS y Cautious WD fusionado."""

    def __init__(
        self,
        params,
        lr=1.6e-2,
        momentum=0.95,
        weight_decay=0.02,
        ns_steps=5,
        expert_ns_steps=3,
        chunks=1,
        split_dim=0,
        cautious_wd=True,
        normuon=True,
        beta2=0.95,
        max_3d_batch=8,
        ns_tile=192,
        compile_kernel=False,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            expert_ns_steps=expert_ns_steps,
            chunks=chunks,
            split_dim=split_dim,
            cautious_wd=cautious_wd,
            normuon=normuon,
            beta2=beta2,
            max_3d_batch=max_3d_batch,
        )
        super().__init__(params, defaults)
        self._ns_tile = max(int(ns_tile), 1)
        self._compiled_prep = torch.compile(_muon_3d_nesterov_prep) if compile_kernel else None
        self._compiled_apply = torch.compile(_muon_3d_apply_update) if compile_kernel else None
        self._scalar_tensors: dict[tuple[str, int, str, int], torch.Tensor] = {}

    def _get_scalar(self, name: str, group_idx: int, value: float, device: torch.device) -> torch.Tensor:
        idx = 0 if device.index is None else int(device.index)
        key = (name, group_idx, device.type, idx)
        t = self._scalar_tensors.get(key)
        if t is None or t.device != device:
            t = torch.tensor(value, device=device, dtype=torch.float32)
            self._scalar_tensors[key] = t
        else:
            t.fill_(value)
        return t

    @torch.no_grad()
    def step(self, closure=None, *, expert_counts=None):
        for group_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            mu = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns = int(group["ns_steps"])
            chunks = int(group["chunks"])
            split_dim = int(group.get("split_dim", 0))
            cautious_wd = bool(group.get("cautious_wd", True))
            normuon = bool(group.get("normuon", True))
            beta2 = float(group.get("beta2", 0.95))

            items = [(idx, p) for idx, p in enumerate(group["params"]) if p.grad is not None]
            if not items:
                continue

            items_3d = [(idx, p) for idx, p in items if p.ndim == 3]
            items_2d = [(idx, p) for idx, p in items if p.ndim != 3]

            # Ruta 3D optimizada capa a capa: fusiona Nesterov+BF16, NS3 L2-residente, NorMuon y Cautious WD.
            if items_3d:
                seen_devs: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
                for layer_idx, p in items_3d:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p.grad)
                    buf = st["buf"]
                    use_bf16 = _is_bf16_capable(p.device)
                    use_compiled = self._compiled_prep is not None and p.is_cuda and use_bf16
                    dev_key = (p.device.type, 0 if p.device.index is None else int(p.device.index))
                    scalars = seen_devs.get(dev_key)
                    if scalars is None:
                        scalars = (
                            self._get_scalar("mu", group_idx, mu, p.device),
                            self._get_scalar("lr", group_idx, lr, p.device),
                        )
                        seen_devs[dev_key] = scalars
                    mu_t, lr_t = scalars
                    e, r, c = p.shape
                    rows = r // chunks if split_dim == 0 else r
                    cols = c // chunks if split_dim == -1 else c
                    transposed = rows > cols
                    scale = max(1.0, math.sqrt(cols / rows))
                    if normuon:
                        if "v_row" not in st:
                            shape = (cols, 1) if transposed else (1, cols)
                            st["v_row"] = torch.zeros((e, chunks, *shape), device=p.device, dtype=torch.float32)
                        v_row = st["v_row"]
                    else:
                        v_row = None

                    prep_fn = self._compiled_prep if use_compiled else _muon_3d_nesterov_prep
                    apply_fn = self._compiled_apply if use_compiled else _muon_3d_apply_update
                    active = (
                        expert_counts[layer_idx] > 0
                        if expert_counts is not None
                        else p.grad.ne(0).any(dim=(-2, -1))
                    )
                    x_ns = prep_fn(p.grad, buf, active, mu_t, chunks, split_dim, transposed, use_bf16)
                    orth = _ns5_core(x_ns, steps=group["expert_ns_steps"], tile=self._ns_tile)
                    apply_fn(p, orth, active, lr_t, wd, scale, chunks, split_dim, transposed, cautious_wd, v_row, beta2)

            # Ruta 2D por lotes de matrices de igual tamaño.
            if items_2d:
                grads = [p.grad for _, p in items_2d]
                bufs = []
                for _, p in items_2d:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p.grad)
                    bufs.append(st["buf"])

                torch._foreach_mul_(bufs, mu)
                torch._foreach_add_(bufs, grads)
                us = torch._foreach_add(grads, bufs, alpha=mu)

                buckets: dict[tuple, list[tuple[int, torch.nn.Parameter, torch.Tensor]]] = {}
                for (layer_idx, p), u in zip(items_2d, us):
                    buckets.setdefault((p.shape, p.dtype, p.device), []).append((layer_idx, p, u))

                for bucket in buckets.values():
                    p0 = bucket[0][1]
                    u_stack = torch.stack([u for _, _, u in bucket], dim=0)
                    if chunks > 1 and split_dim == 0:
                        rows = p0.size(0) // chunks
                        cols = p0.size(1)
                        orth_stack = _zeropower_newtonschulz5(
                            u_stack.view(len(bucket) * chunks, rows, cols), steps=ns
                        ).view(len(bucket), chunks, rows, cols)
                        br, bc = rows, cols
                    elif chunks > 1 and split_dim == -1:
                        r = p0.size(-2)
                        cols = p0.size(-1) // chunks
                        u_v = u_stack.view(len(bucket), r, chunks, cols).permute(0, 2, 1, 3)
                        orth_stack = _zeropower_newtonschulz5(
                            u_v.reshape(len(bucket) * chunks, r, cols), steps=ns
                        ).view(len(bucket), chunks, r, cols)
                        br, bc = r, cols
                    else:
                        orth_stack = _zeropower_newtonschulz5(u_stack, steps=ns)
                        br, bc = p0.size(-2), p0.size(-1)

                    scale = max(1.0, math.sqrt(br / bc))
                    for (_, p, _), orth_item in zip(bucket, orth_stack.unbind(0)):
                        if normuon:
                            st = self.state[p]
                            v_shape = (chunks, br, 1) if chunks > 1 else (br, 1)
                            if "v_row" not in st:
                                st["v_row"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                            orth_item = _apply_normuon(orth_item.float(), st["v_row"], beta2, -1).to(p.dtype)
                        if chunks > 1 and split_dim == 0:
                            orth = orth_item.reshape(p.size(0), p.size(1))
                        elif chunks > 1 and split_dim == -1:
                            orth = orth_item.permute(1, 0, 2).reshape(p.size(0), p.size(1))
                        else:
                            orth = orth_item
                        if wd > 0:
                            if cautious_wd:
                                p.addcmul_(p, ((orth * p) >= 0).to(p.dtype), value=-lr * wd)
                            else:
                                p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=-lr * scale)


def _lazy_adam_slice_update(
    p_s: torch.Tensor,
    g_s: torch.Tensor,
    m_s: torch.Tensor,
    v_s: torch.Tensor,
    t_s: torch.Tensor,
    lr_t: torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
) -> None:
    """Actualiza solo las filas con gradiente no nulo, con corrección de sesgo exacta por fila y 0 syncs."""
    p_new, m_new, v_new, t_new = _lazy_adam_sparse_math(p_s, g_s, m_s, v_s, t_s, lr_t, b1, b2, eps)
    p_s.copy_(p_new)
    m_s.copy_(m_new)
    v_s.copy_(v_new)
    t_s.copy_(t_new)


def _lazy_adam_sparse_math(
    p_old: torch.Tensor,
    g_sub: torch.Tensor,
    m_old: torch.Tensor,
    v_old: torch.Tensor,
    t_old: torch.Tensor,
    lr_t: torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Núcleo fusionado sobre únicamente las filas activas (misma matemática exacta que _lazy_adam_slice_update)."""
    hit = g_sub.ne(0).any(dim=-1)
    hit_f = hit.unsqueeze(-1)
    t_new = t_old + hit.to(torch.int32)
    m_new = torch.where(hit_f, b1 * m_old + (1.0 - b1) * g_sub, m_old)
    v_new = torch.where(hit_f, b2 * v_old + (1.0 - b2) * g_sub.square(), v_old)
    t_safe = t_new.clamp_min(1).float()
    bc1 = (1.0 - b1**t_safe).unsqueeze(-1)
    bc2 = (1.0 - b2**t_safe).unsqueeze(-1)
    denom = (v_new / bc2).sqrt().add_(eps)
    step = (lr_t / bc1) * (m_new / denom)
    p_new = torch.where(hit_f, p_old - step, p_old)
    return p_new, m_new, v_new, t_new


class LazyRowAdam(torch.optim.Optimizer):
    """Adam disperso por filas sin momentum fantasma; actualiza únicamente las filas activas cuando se suministran.

    Evita la deriva de ~5.8x que AdamW denso induce en n-gramas raros cuando grad == 0,
    preserva el segundo momento entre apariciones y, con active_rows/staged_grads, evita leer o escribir
    las >90 % filas no tocadas de las tablas léxicas y embeddings.
    """

    def __init__(
        self,
        params,
        lr: float = 1.5e-2,
        betas: tuple[float, float] = (0.85, 0.99),
        eps: float = 1e-8,
        row_chunk: int = 65536,
        compile_kernel: bool = False,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, row_chunk=row_chunk)
        super().__init__(params, defaults)
        self._compiled_fn = torch.compile(_lazy_adam_slice_update) if compile_kernel else None
        self._compiled_sparse_fn = torch.compile(_lazy_adam_sparse_math, dynamic=True) if compile_kernel else None
        self._lr_tensors: dict[tuple[int, str, int], torch.Tensor] = {}

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Optimizer convierte los contadores al dtype del parámetro. Recuperar el entero original.
        for saved, group in zip(state_dict["param_groups"], self.param_groups):
            for key, p in zip(saved["params"], group["params"]):
                counts = state_dict["state"].get(key, {}).get("hit_count")
                if counts is not None:
                    self.state[p]["hit_count"] = counts.to(device=p.device, dtype=torch.int32)

    def _get_lr_tensor(self, group_idx: int, lr: float, device: torch.device) -> torch.Tensor:
        idx = 0 if device.index is None else int(device.index)
        key = (group_idx, device.type, idx)
        t = self._lr_tensors.get(key)
        if t is None or t.device != device:
            t = torch.tensor(lr, device=device, dtype=torch.float32)
            self._lr_tensors[key] = t
        else:
            t.fill_(lr)
        return t

    def _sparse_row_step(
        self,
        p: torch.Tensor,
        idx: torch.Tensor,
        g_sub: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        lr_t: torch.Tensor,
        b1: float,
        b2: float,
        eps: float,
    ) -> None:
        if idx.numel() == 0:
            return
        p_old = p.index_select(0, idx)
        m_old = m.index_select(0, idx)
        v_old = v.index_select(0, idx)
        t_old = t.index_select(0, idx)
        sparse_fn = (
            self._compiled_sparse_fn
            if (self._compiled_sparse_fn is not None and p.is_cuda and _is_bf16_capable(p.device))
            else _lazy_adam_sparse_math
        )
        p_new, m_new, v_new, t_new = sparse_fn(p_old, g_sub, m_old, v_old, t_old, lr_t, b1, b2, eps)
        p.index_copy_(0, idx, p_new)
        m.index_copy_(0, idx, m_new)
        v.index_copy_(0, idx, v_new)
        t.index_copy_(0, idx, t_new)

    @torch.no_grad()
    def step(self, closure=None, *, active_rows=None, staged_grads=None):
        for group_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            eps = float(group["eps"])
            chunk = max(int(group.get("row_chunk", 65536)), 1)
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                staged = staged_grads.get(p) if staged_grads is not None else None
                if staged is None and p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError("LazyRowAdam solo soporta tablas de embeddings 2D")
                st = self.state[p]
                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    st["hit_count"] = torch.zeros(p.size(0), device=p.device, dtype=torch.int32)
                m = st["exp_avg"]
                v = st["exp_avg_sq"]
                t = st["hit_count"]
                lr_t = self._get_lr_tensor(group_idx, lr, p.device)
                if staged is not None:
                    u_idx, g_buf = staged
                    if g_buf is None or u_idx.numel() == 0:
                        continue
                    self._sparse_row_step(p, u_idx, g_buf[: u_idx.numel()], m, v, t, lr_t, b1, b2, eps)
                elif active_rows is not None and p in active_rows:
                    u_idx = active_rows[p]
                    if u_idx.numel() == 0:
                        continue
                    g_sub = p.grad.index_select(0, u_idx)
                    self._sparse_row_step(p, u_idx, g_sub, m, v, t, lr_t, b1, b2, eps)
                else:
                    g = p.grad
                    fn = (
                        self._compiled_fn
                        if (self._compiled_fn is not None and p.is_cuda and _is_bf16_capable(p.device))
                        else _lazy_adam_slice_update
                    )
                    n_rows = p.size(0)
                    for s in range(0, n_rows, chunk):
                        e = min(s + chunk, n_rows)
                        fn(p[s:e], g[s:e], m[s:e], v[s:e], t[s:e], lr_t, b1, b2, eps)


class LexicalStager:
    """Agrupa en búferes estáticos [U_cap, D] solo las filas activas de las tablas léxicas por paso.

    LazyRowAdam recibe los gradientes de las filas únicas del lote global.
    """

    def __init__(self, model: OuroForCausalLM, batch_size: int, seq_len: int, min_ratio: float = 0.5):
        self.model = model
        self.capacity = batch_size * seq_len
        self.buffers = {}
        max_lookups = self.capacity * model.lexical_in.num_hashes
        for table in model.lexical_in.tables:
            p = table.weight
            if p.requires_grad and max_lookups < p.size(0) * min_ratio:
                self.buffers[p] = p.new_empty((max_lookups, p.size(1)), requires_grad=True)
        self.active = bool(self.buffers)

    def prepare_step(
        self, batch_ids: torch.Tensor, microbatch: int
    ) -> tuple[list[tuple], dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]]]:
        """Precomputa hashes únicos del batch global y devuelve (stages_por_microbatch, u_idx_y_buf)."""
        if batch_ids.ndim != 2 or not batch_ids.numel() or microbatch <= 0 or batch_ids.size(0) % microbatch:
            raise ValueError("Se requiere [batch, tiempo] con batch múltiplo del microbatch positivo")
        if batch_ids.numel() > self.capacity:
            raise ValueError("El lote supera la capacidad reservada para la memoria léxica")
        n_chunks = batch_ids.size(0) // microbatch
        if not self.active:
            return [None] * n_chunks, {}

        bank = self.model.lexical_in
        morph = self.model.morph
        stages = [[] for _ in range(n_chunks)]
        param_meta = {}
        with torch.no_grad():
            indices = bank.compute_hash_indices(batch_ids, morph.canon_id[batch_ids], morph.morph_ngrams[:, :4][batch_ids])
            for table, h_idx in zip(bank.tables, indices):
                param = table.weight
                buf = self.buffers.get(param)
                if buf is not None:
                    buf.grad = None
                if buf is None or not param.requires_grad:
                    for stage in stages:
                        stage.append(None)
                    continue
                unique, inverse = torch.unique(h_idx.int(), return_inverse=True)
                rows = unique.long()
                buf[:rows.numel()].copy_(param.index_select(0, rows))
                for stage, idx in zip(stages, inverse.int().split(microbatch)):
                    stage.append((idx, buf))
                param_meta[param] = (rows, buf)
        return [tuple(stage) for stage in stages], param_meta

    @staticmethod
    def collect_staged_grads(
        param_meta: dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor | None]]:
        return {p: (u_idx, buf.grad) for p, (u_idx, buf) in param_meta.items()}


@torch.no_grad()
def _clip_grad_norm_fast(
    params: list[torch.Tensor],
    max_norm: float = 1.0,
    error_if_nonfinite: bool = True,
) -> torch.Tensor:
    """Omite el escalado si la norma no supera el límite o GradScaler descartará el paso."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    norms = torch._foreach_norm(grads, 2.0)
    total_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]), 2.0)
    norm_val = total_norm.item()
    if not math.isfinite(norm_val):
        if error_if_nonfinite:
            raise RuntimeError(f"La norma total de gradientes no es finita: {norm_val}")
        return total_norm
    if norm_val + 1e-6 > max_norm:
        clip_coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
        torch._foreach_mul_(grads, clip_coef)
    return total_norm


class _StepProfiler:
    """Perfilador ligero por fases con cero overhead cuando está desactivado."""

    PHASES = ("h2d", "staging", "fwd_bwd", "clip", "muon", "adamw", "lazy_adam", "ema")

    def __init__(self, enabled: bool, device: torch.device, start_step: int, max_steps: int):
        self.enabled = enabled
        self.is_cuda = enabled and device.type == "cuda"
        self.start_step = start_step
        self.end_step = start_step + max(int(max_steps), 1)
        self.records: list[dict[str, float]] = []
        self._marks: dict[str, object] = {}
        self._printed = False

    def is_active(self, step: int) -> bool:
        return self.enabled and self.start_step <= step < self.end_step

    def mark(self, name: str) -> None:
        if self.is_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._marks[name] = ev
        else:
            self._marks[name] = time.perf_counter()

    def finish_step(self, step: int) -> None:
        if self.is_cuda:
            torch.cuda.synchronize()
            m = self._marks
            rec = {
                phase: float(m[f"{phase}_s"].elapsed_time(m[f"{phase}_e"]))
                for phase in self.PHASES
                if f"{phase}_s" in m and f"{phase}_e" in m
            }
            rec["total"] = float(m["step_s"].elapsed_time(m["step_e"]))
        else:
            m = self._marks
            rec = {
                phase: (float(m[f"{phase}_e"]) - float(m[f"{phase}_s"])) * 1000.0
                for phase in self.PHASES
                if f"{phase}_s" in m and f"{phase}_e" in m
            }
            rec["total"] = (float(m["step_e"]) - float(m["step_s"])) * 1000.0
        self._marks.clear()
        self.records.append(rec)
        if step + 1 == self.end_step:
            self.print_summary()

    def summary(self) -> dict[str, float] | None:
        if not self.records:
            return None
        # Descartar el primer paso si hay >1 muestras (incluye compilación JIT inicial).
        used = self.records[1:] if len(self.records) > 1 else self.records
        out = {k: round(sum(r.get(k, 0.0) for r in used) / len(used), 2) for k in (*self.PHASES, "total")}
        out["muestras"] = len(used)
        return out

    def print_summary(self) -> None:
        if self._printed or not self.records:
            return
        self._printed = True
        s = self.summary()
        if s is not None:
            tot = max(s["total"], 1e-6)
            pcts = {k: f"{100.0 * s[k] / tot:.1f}%" for k in self.PHASES}
            print(f"PERFIL (ms/paso, n={s['muestras']}): {json.dumps(s)} | %={json.dumps(pcts)}", flush=True)


def load_rows(
    total_rows: int,
    reweight_loss: bool = True,
    max_unique_rows: int = MAX_UNIQUE_ROWS,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Carga como máximo las primeras `max_unique_rows` (<= 500.000) filas únicas de shard 0 en orden estricto.

    Almacena tokens en np.uint16 (~1,0 GB para 500k filas) y metadatos compactos lang_ids/is_wiki en np.uint8 (~1 MB).
    Cuando total_rows > max_unique_rows, el bucle de entrenamiento envuelve cíclicamente desde la fila 0 sin copiar.
    """
    if not 1 <= max_unique_rows <= MAX_UNIQUE_ROWS:
        raise ValueError(f"max_unique_rows debe estar entre 1 y {MAX_UNIQUE_ROWS:,} en Parámetro Minigolfo")
    if total_rows < 1:
        raise ValueError("total_rows debe ser >= 1")
    unique_rows = min(total_rows, max_unique_rows)

    rows = np.empty((unique_rows, CTX + 1), dtype=np.uint16)
    lang_ids = np.full(unique_rows, 4, dtype=np.uint8) if reweight_loss else None
    is_wiki = np.zeros(unique_rows, dtype=np.uint8) if reweight_loss else None
    filled = 0

    for shard in SHARDS:
        if filled >= unique_rows:
            break
        path = hf_hub_download(DATASET, shard, repo_type="dataset", revision=REVISION)
        pf = pq.ParquetFile(path)
        available_cols = set(pf.schema_arrow.names)
        read_cols = ["tokens"]
        has_lang = reweight_loss and "lang" in available_cols
        has_source = reweight_loss and "source" in available_cols
        if has_lang:
            read_cols.append("lang")
        if has_source:
            read_cols.append("source")

        for batch in pf.iter_batches(batch_size=50_000, columns=read_cols):
            need = unique_rows - filled
            if need <= 0:
                break
            take = min(batch.num_rows, need)
            if take <= 0:
                continue
            tok_col = batch.column(0).slice(0, take)
            flat = tok_col.flatten().to_numpy(zero_copy_only=False)
            if hasattr(tok_col, "value_lengths") and not (tok_col.value_lengths().to_numpy(zero_copy_only=False) == CTX + 1).all():
                raise ValueError(f"Cada fila de {shard} debe contener {CTX + 1} tokens")
            if flat.size != take * (CTX + 1):
                raise ValueError(f"Longitud inesperada en {shard}: {flat.size} != {take * (CTX + 1)}")
            if flat.dtype.kind not in "iu" or flat.min() < 0 or flat.max() >= VOCAB:
                raise ValueError(f"Token fuera de rango [0, {VOCAB - 1}] en {shard}")
            rows[filled : filled + take] = flat.astype(np.uint16, copy=False).reshape(take, CTX + 1)

            col_idx = 1
            if has_lang and lang_ids is not None:
                langs = batch.column(col_idx).slice(0, take).to_pylist()
                lang_ids[filled : filled + take] = np.fromiter(
                    (_LANG_TO_ID.get(str(lang).lower(), 4) for lang in langs),
                    dtype=np.uint8,
                    count=take,
                )
                col_idx += 1
            if has_source and is_wiki is not None:
                sources = batch.column(col_idx).slice(0, take).to_pylist()
                is_wiki[filled : filled + take] = np.fromiter(
                    (1 if "wiki" in str(src).lower() else 0 for src in sources),
                    dtype=np.uint8,
                    count=take,
                )
            filled += take
            if filled == unique_rows:
                break

    if filled < unique_rows:
        raise ValueError(f"El dataset oficial solo entregó {filled:,} filas, se necesitan {unique_rows:,}")
    return rows, lang_ids, is_wiki


def wsd_factor(
    step: int,
    total: int,
    warmup_frac: float = 0.02,
    decay_frac: float = 0.40,
    floor: float = 0.005,
    schedule: str = "inv_sqrt",
) -> float:
    warm = max(int(total * warmup_frac), 1)
    decay_start = max(int(total * (1.0 - decay_frac)), warm)
    if step < warm:
        return (step + 1) / warm
    if step < decay_start:
        return 1.0
    prog = min((step - decay_start) / max(total - decay_start - 1, 1), 1.0)
    if schedule == "inv_sqrt":
        return floor + (1.0 - floor) * (1.0 - math.sqrt(prog))
    if schedule == "cosine":
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
    raise ValueError(f"schedule desconocido: {schedule}")


def save_hf_checkpoint(model: OuroForCausalLM, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.auto_map = {
        "AutoConfig": "modeling_ouro.OuroConfig",
        "AutoModelForCausalLM": "modeling_ouro.OuroForCausalLM",
    }
    model.save_pretrained(out_dir, safe_serialization=True)
    shutil.copy2(SCRIPT_DIR / "modeling_ouro.py", out_dir / "modeling_ouro.py")
    PreTrainedTokenizerFast(
        tokenizer_file=str(TOK_FILE),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out_dir)


def build_optimizers(
    model: OuroForCausalLM,
    lr_muon: float,
    lr_adam: float,
    wd: float,
    lr_muon_moe: float | None = None,
    lr_lexical: float | None = None,
    lr_embed: float | None = None,
    use_fused: bool = False,
    cautious_wd: bool = True,
    normuon: bool = True,
    normuon_beta2: float = 0.95,
    compile_lazy: bool = False,
    compile_muon: bool = False,
):
    if lr_muon_moe is None:
        lr_muon_moe = (14 / 16) * lr_muon
    if lr_lexical is None:
        lr_lexical = 4.25 * lr_adam
    if lr_embed is None:
        lr_embed = 5 * lr_adam

    tied = model.lm_head.weight is model.embed_tokens.weight
    muon_dense, muon_split2_d0 = [], []
    muon_moe, muon_up = [], []
    adam_decay, adam_nodecay = [], []
    lazy_embed, lazy_lexical = [], []

    nodecay_exact = {
        "embed_tokens.weight",
        "lm_head.weight",
        "copy_head.gate.context.weight",
        "skip_weights",
        "resid_lambdas",
        "x0_lambdas",
    }

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("lexical_in.tables.") and name.endswith(".weight"):
            lazy_lexical.append(p)
        elif (name == "embed_tokens.weight" and not tied) or name.endswith((".ple.weight", "morph.table.weight")):
            lazy_embed.append(p)
        elif name.startswith("layers.") and name.endswith(".moe.w_up"):
            muon_up.append(p)
        elif name.startswith("layers.") and name.endswith(".moe.w_down"):
            muon_moe.append(p)
        elif p.ndim != 2 or name in nodecay_exact or name.endswith((".moe.shared_gate.weight", "act.knots", "act.weights")):
            adam_nodecay.append(p)
        elif name.startswith("layers.") and name.endswith(".kv_proj.weight"):
            muon_split2_d0.append(p)
        elif name.startswith("layers.") and not (name.endswith(".attn_gate.weight") or name.endswith(".moe.router.weight")):
            muon_dense.append(p)
        else:  # router, attn_gate, proyecciones léxicas (gate_proj/proj) y salida.
            adam_decay.append(p)

    muon_groups = []
    if muon_dense:
        muon_groups.append({"params": muon_dense, "chunks": 1, "split_dim": 0, "lr": lr_muon, "base_lr": lr_muon})
    if muon_split2_d0:
        muon_groups.append({"params": muon_split2_d0, "chunks": 2, "split_dim": 0, "lr": lr_muon, "base_lr": lr_muon})
    if muon_moe:
        muon_groups.append({"params": muon_moe, "chunks": 1, "split_dim": 0, "lr": lr_muon_moe, "base_lr": lr_muon_moe})
    if muon_up:
        muon_groups.append(
            {"params": muon_up, "chunks": 1, "split_dim": -1, "lr": lr_muon_moe, "base_lr": lr_muon_moe}
        )
    opt_muon = SimpleMuon(
        muon_groups,
        lr=lr_muon,
        momentum=0.95,
        weight_decay=wd,
        cautious_wd=cautious_wd,
        normuon=normuon,
        beta2=normuon_beta2,
        compile_kernel=compile_muon,
    )

    adam_groups = [
        {"params": adam_decay, "lr": lr_adam, "base_lr": lr_adam, "weight_decay": wd},
        {"params": adam_nodecay, "lr": lr_adam, "base_lr": lr_adam, "weight_decay": 0.0},
    ]
    opt_adam = torch.optim.AdamW(
        adam_groups,
        lr=lr_adam,
        betas=(0.9, 0.95),
        fused=use_fused,
    )

    lazy_groups = []
    if lazy_embed:
        lazy_groups.append({"params": lazy_embed, "lr": lr_embed, "base_lr": lr_embed})
    if lazy_lexical:
        lazy_groups.append({"params": lazy_lexical, "lr": lr_lexical, "base_lr": lr_lexical})
    opt_lazy = LazyRowAdam(lazy_groups, lr=lr_lexical, betas=(0.85, 0.99), compile_kernel=compile_lazy)
    return opt_muon, opt_adam, opt_lazy


def router_bias_gamma(
    step: int,
    total: int,
    base_gamma: float,
    decay_start_frac: float = 0.70,
    freeze_frac: float = 0.85,
) -> float:
    """Calendario de gamma de balanceo desacoplado del warmup de LR para evitar picos de carga iniciales."""
    if base_gamma <= 0.0 or total <= 0:
        return 0.0
    prog = step / max(total, 1)
    if prog >= freeze_frac:
        return 0.0
    if prog < 0.05:
        # Impulso 2x al principio para impedir el colapso temprano del router (moe_max_load < 2 rápido).
        return 2.0 * base_gamma
    if prog < decay_start_frac:
        return base_gamma
    span = max(freeze_frac - decay_start_frac, 1e-6)
    return base_gamma * max(0.0, 1.0 - (prog - decay_start_frac) / span)


def router_aux_multiplier(step: int, total: int) -> float:
    """Multiplicador de aux_loss: fuerte al arranque (2,5x), estable (1x) y suave en cooldown (0,5x)."""
    if total <= 0:
        return 1.0
    prog = step / max(total, 1)
    if prog < 0.05:
        return 2.5
    if prog < 0.20:
        return 2.5 - 1.5 * ((prog - 0.05) / 0.15)
    if prog < 0.70:
        return 1.0
    return 0.5


@torch.no_grad()
def update_expert_biases(model: OuroForCausalLM, step_counts: torch.Tensor, gamma: float):
    """Actualización aux-loss-free proporcional+signo estilo DeepSeek-V3 con zona muerta del 2 %."""
    if gamma <= 0:
        return
    counts = step_counts.float()
    target = counts.mean(dim=1, keepdim=True)
    err = target - counts
    rel = (err.abs() / target.clamp_min(1e-6)).clamp_max(2.0)
    step_dir = err.sign() * (0.5 + 0.5 * rel)
    direction = torch.where(err.abs() > 0.02 * target, step_dir, 0.0)
    biases = torch.stack([layer.moe.expert_bias for layer in model.layers])
    updated = biases + gamma * direction
    # La diferencia máxima de sesgos queda acotada dentro del rango efectivo de la sigmoide.
    updated = (updated - updated.mean(dim=1, keepdim=True)).clamp_(-0.75, 0.75)
    for layer, bias in zip(model.layers, torch.where(target > 0, updated, biases).unbind()):
        layer.moe.expert_bias.copy_(bias)


def training_budget(model: OuroForCausalLM, batch=64, *, flex_attn=True, microbatch=8):
    """Estimación conservadora por token. Los recargos escalares son aproximaciones.

    6ND incluye pesos activos, incluso tablas y escalares que no ejecutan seis FLOPs.
    Flex Triton hace 2 productos en forward, 3 para dQ y 4 para dK/dV (repite QK y dP).
    Se cobran bloques completos sin descuento por EOS. SDPA con máscara arbitraria y Delta
    se presupuestan densos. No equivale a un contador de instrucciones de la GPU.
    """
    cfg = model.config
    d, layers, t = cfg.hidden_size, cfg.num_hidden_layers, cfg.max_position_embeddings
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads * d // cfg.num_attention_heads
    e, k = cfg.num_experts, cfg.num_experts_per_tok
    exp, shared = cfg.moe_intermediate_size, cfg.shared_intermediate_size
    lex = len(model.lexical_in.specs) * cfg.lexical_dim
    total = count_params(model)
    sparse = (cfg.lexical_buckets - 1) * lex + layers * (e - k) * 2 * d * exp
    sparse += (cfg.vocab_size - 1) * ((layers - 1) * cfg.ple_dim + (0 if cfg.tie_word_embeddings else d))
    sparse += max(cfg.morph_buckets - model.morph.morph_ngrams.size(1), 0) * cfg.ple_dim
    active = total - sparse

    def ns(m, n, steps):
        a, b = sorted((m, n))
        # XXᵀ, A², PX y escalas/sumas de ambos addmm.
        return steps * (4 * a * a * b + 2 * a**3 + 3 * a**2 + 2 * a * b)

    ns_cost = layers * (
        2 * e * ns(d, exp, 3) + 2 * ns(d, d, 5) + 2 * ns(d, kv, 5) + (2 * ns(d, shared, 5) if shared > 0 else 0)
    )
    ns_cost += (layers - 1) * ns(kv, cfg.ple_dim, 5)

    n_global = sum(1 for i in range(layers) if cfg.is_global_layer(i))
    n_swa = layers - n_global
    block = 128
    blocks = (t + block - 1) // block
    dense_pairs = Fraction((blocks * block) ** 2, t)
    if flex_attn:
        # Cada bloque SWA intersecta la diagonal y hasta ceil((w-1)/block) bloques previos.
        global_blocks = blocks * (blocks + 1) // 2
        span = min(blocks, 1 + math.ceil(((cfg.sliding_window or t) - 1) / block))
        swa_blocks = span * (2 * blocks - span + 1) // 2
        pairs = Fraction((n_global * global_blocks + n_swa * swa_blocks) * block**2, t)
    else:
        pairs = layers * dense_pairs

    per_token = {
        "flops_6nd": 6 * active,
        "flops_sdpa": 18 * pairs * d,
        "flops_sdpa_softmax": 24 * pairs * heads,
        # Los MACs de convolución depthwise (12*L*d*k) ya están en flops_6nd; se suma el enmascarado intra-doc.
        "flops_canon_mask": 4 * layers * d * max(cfg.canon_kernel - 1, 0) if cfg.use_canon else 0,
        "flops_skips": 6 * model.half_layers * d if cfg.use_unet_skip else 0,
        "flops_vres": 12 * kv * (layers - 1) if cfg.use_vres else 0,
        "flops_ple": 12 * kv * (layers - 1),
        "flops_x0_res": 9 * (layers - 1) * d if cfg.use_x0_res else 0,
        "flops_xsa_gate": layers * (32 * d + 12 * kv),
        "flops_norm": 18 * ((2 * layers + 1) * d + layers * (d + kv) + lex),
        "flops_rope": 12 * layers * (d + kv),
        "flops_spline": 120 * layers * (shared + k * exp),
        "flops_moe_routing": layers * (48 * e + 12 * k * d + 18 * d),
        "flops_residual_dropout": 12 * layers * d,
        "flops_ce_z_calib": 14 * cfg.vocab_size + 6 * d,
        "flops_lexical": 36 * lex + 12 * d,
        "flops_morph": 6 * model.morph.morph_ngrams.size(1) * cfg.ple_dim + 6 * d,
        "flops_delta": (18 * model.delta.query.out_features + 24) * dense_pairs + 12 * d,
        "flops_copy": t * (6 * cfg.copy_dim + 32 * cfg.copy_heads + 24 * (cfg.copy_max_suffix + 1))
            + 96 * (cfg.copy_heads + cfg.copy_max_suffix + 1)**2 if cfg.use_copy else 0,
        "flops_ns": Fraction(ns_cost, batch * t),
        "flops_accumulation": Fraction((math.ceil(batch / microbatch) - 1) * total, batch * t),
        # Cota conservadora para operaciones escalares de AdamW, LazyRowAdam, NorMuon, clipping y EMA.
        "flops_optimizer": Fraction(64 * total, batch * t),
    }
    return total, active, per_token


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", default="ouro")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument(
        "--tokens",
        type=int,
        default=OURO_TOKENS,
        help="tokens totales del presupuesto (default 691.200.000 = 1,3824 épocas sobre 500k filas)",
    )
    ap.add_argument(
        "--max-unique-rows",
        type=int,
        default=MAX_UNIQUE_ROWS,
        help="máximo de filas distintas de shard 0 (<= 500.000 en Minigolfo oficial)",
    )
    ap.add_argument("--batch", type=int, default=64, help="filas por paso (64 -> 10.800 pasos en 691,2M)")
    ap.add_argument("--microbatch", type=int, default=8, help="filas por acumulación, debe dividir --batch")
    ap.add_argument("--pasos", type=int, default=None, help="detener en este paso (p. ej. 1080 para validar al 10%)")
    ap.add_argument("--lr-muon", type=float, default=1.6e-2)
    ap.add_argument("--lr-muon-moe", type=float, default=1.4e-2, help="LR NorMuon 3D para expertos MoE enrutados")
    ap.add_argument("--lr-adam", type=float, default=2e-3)
    ap.add_argument("--lr-embed", type=float, default=1e-2, help="LR LazyRowAdam para embed_tokens y PLE")
    ap.add_argument("--lr-lexical", type=float, default=8.5e-3, help="LR LazyRowAdam para tablas hash léxicas dispersas")
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--no-cautious-wd", action="store_true", help="desactivar Cautious Weight Decay en Muon")
    ap.add_argument("--no-normuon", action="store_true", help="desactivar normalización NorMuon por fila en SimpleMuon")
    ap.add_argument("--normuon-beta2", type=float, default=0.95, help="beta2 del segundo momento NorMuon")
    ap.add_argument("--decay-schedule", choices=("inv_sqrt", "cosine"), default="inv_sqrt")
    ap.add_argument("--decay-frac", type=float, default=0.40, help="fracción final de cooldown WSD")
    ap.add_argument("--lr-floor", type=float, default=0.005, help="fracción mínima de LR al final del cooldown WSD")
    ap.add_argument("--router-bias-lr", type=float, default=4e-3, help="gamma base de balanceo aux-loss-free DeepSeek-V3")
    ap.add_argument("--router-aux-coef", type=float, default=2e-3)
    ap.add_argument("--router-z-coef", type=float, default=5e-4)
    ap.add_argument("--hidden-size", type=int, default=512)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--num-experts", type=int, default=48)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--moe-dim", type=int, default=288)
    ap.add_argument("--shared-dim", type=int, default=640)
    ap.add_argument("--sliding-window", type=int, default=128, help="ventana SWA local (0 = todas las capas globales)")
    ap.add_argument("--global-attn-stride", type=int, default=3, help="1 capa global cada K capas (más la última)")
    ap.add_argument("--canon-kernel", type=int, default=8, help="tamaño de kernel causal en CausalCanon1d")
    ap.add_argument("--lexical-buckets", type=int, default=262144)
    ap.add_argument("--lexical-hashes", type=int, choices=(1, 2), default=2)
    ap.add_argument("--lexical-dropout", type=float, default=0.10, help="dropout anti-overfit en memoria léxica (época 2)")
    ap.add_argument("--resid-dropout", type=float, default=0.03, help="dropout residual ligero anti-overfit (época 2)")
    ap.add_argument("--dropout-start-frac", type=float, default=0.60, help="progreso en el que arranca el dropout (0 en época 1)")
    ap.add_argument("--no-skip-bigram", action="store_true")
    ap.add_argument("--copy-heads", type=int, default=4)
    ap.add_argument("--copy-max-suffix", type=int, default=6)
    ap.add_argument("--no-canon", action="store_true")
    ap.add_argument("--no-vres", action="store_true")
    ap.add_argument("--no-unet", action="store_true")
    ap.add_argument("--no-x0-res", action="store_true")
    ap.add_argument("--no-attn-gate", action="store_true")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--tie-embeddings", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-flex-attn", action="store_true", help="desactivar FlexAttention y usar SDPA enmascarada")
    ap.add_argument("--no-stage-lexical", action="store_true", help="desactivar compactación de tablas léxicas por paso")
    ap.add_argument("--ema-decay", type=float, default=0.9975, help="0 para desactivar EMA")
    ap.add_argument("--ema-every", type=int, default=8, help="actualizar EMA cada K pasos usando decay**K (1 = cada paso)")
    ap.add_argument("--perfilar", action="store_true", help="medir ms/paso por fase (h2d, staging, fwd_bwd, clip, muon, adamw, lazy_adam, ema)")
    ap.add_argument("--perfilar-pasos", type=int, default=20, help="número de pasos a perfilar cuando --perfilar está activo")
    ap.add_argument(
        "--reponderar-perdida",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reponderación progresiva por idioma (hacia 40/20/20/20) + fuente (wiki) + bytes UTF-8 + router ponderado "
        "(activo por defecto; usa --no-reponderar-perdida para desactivar). No cambia orden ni muestreo.",
    )
    ap.add_argument(
        "--bpb-row-alpha",
        type=float,
        default=0.45,
        help="exponente alpha máximo (Fase 3) de sensibilidad BPB por fila (0 desactiva)",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    if args.batch <= 0 or args.microbatch <= 0 or args.batch % args.microbatch:
        raise ValueError("--batch y --microbatch deben ser positivos y el primero múltiplo del segundo")
    if not 0 <= args.ema_decay < 1:
        raise ValueError("--ema-decay debe estar en [0, 1)")
    if args.ema_every < 1:
        raise ValueError("--ema-every debe ser >= 1")
    if not 1 <= args.max_unique_rows <= MAX_UNIQUE_ROWS:
        raise ValueError(f"--max-unique-rows debe estar entre 1 y {MAX_UNIQUE_ROWS:,}")
    if not math.isfinite(args.bpb_row_alpha) or args.bpb_row_alpha < 0:
        raise ValueError("--bpb-row-alpha debe ser finito y >= 0")
    if not 0.0 <= args.normuon_beta2 < 1.0:
        raise ValueError("--normuon-beta2 debe estar en [0, 1)")
    if not 0.0 <= args.decay_frac < 1.0 or not 0.0 <= args.lr_floor <= 1.0:
        raise ValueError("--decay-frac debe estar en [0, 1) y --lr-floor en [0, 1]")
    if not 0.0 <= args.dropout_start_frac <= 1.0:
        raise ValueError("--dropout-start-frac debe estar en [0, 1]")
    if args.canon_kernel < 1:
        raise ValueError("--canon-kernel debe ser >= 1")
    if args.sliding_window < 0 or args.global_attn_stride < 1:
        raise ValueError("--sliding-window debe ser >= 0 y --global-attn-stride >= 1")
    if args.tokens < CTX:
        raise ValueError(f"--tokens debe ser >= {CTX}")
    full_steps, remainder = divmod(args.tokens, args.batch * CTX)
    if remainder:
        raise ValueError(f"--batch * {CTX} debe dividir exactamente --tokens ({args.tokens:,})")
    run_steps = full_steps if args.pasos is None else args.pasos
    if not 1 <= run_steps <= full_steps:
        raise ValueError(f"--pasos debe estar entre 1 y {full_steps}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16
    if use_bf16:
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.semilla)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.semilla)

    cfg = OuroConfig(
        vocab_size=VOCAB,
        hidden_size=args.hidden_size,
        max_position_embeddings=CTX,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        num_experts=args.num_experts,
        num_experts_per_tok=args.top_k,
        moe_intermediate_size=args.moe_dim,
        shared_intermediate_size=args.shared_dim,
        sliding_window=args.sliding_window if args.sliding_window > 0 else None,
        global_attn_stride=args.global_attn_stride,
        lexical_buckets=args.lexical_buckets,
        lexical_num_hashes=args.lexical_hashes,
        lexical_skip_bigram=not args.no_skip_bigram,
        lexical_dropout=args.lexical_dropout,
        resid_dropout=args.resid_dropout,
        copy_heads=args.copy_heads,
        copy_dim=16 * args.copy_heads,
        copy_max_suffix=args.copy_max_suffix,
        canon_kernel=args.canon_kernel,
        router_aux_loss_coef=args.router_aux_coef,
        router_z_loss_coef=args.router_z_coef,
        use_canon=not args.no_canon,
        use_vres=not args.no_vres,
        use_unet_skip=not args.no_unet,
        use_x0_res=not args.no_x0_res,
        use_attn_gate=not args.no_attn_gate,
        use_copy=not args.no_copy,
        tie_word_embeddings=args.tie_embeddings,
    )
    model = OuroForCausalLM(cfg)
    if cfg.vocab_size == VOCAB:
        init_morphology(model)
    model.to(device)
    full_rows = full_steps * args.batch
    run_rows = run_steps * args.batch
    filas_unicas = min(run_rows, args.max_unique_rows)
    filas_repetidas = max(0, run_rows - args.max_unique_rows)
    filas_repetidas_full = max(0, full_rows - args.max_unique_rows)

    grouped_mm_ok = probe_grouped_mm(device, amp_dtype, cfg.hidden_size, cfg.moe_intermediate_size)
    compile_enabled = device.type == "cuda" and not args.no_compile and use_bf16
    flex_attn_ok = (
        compile_enabled
        and not args.no_flex_attn
        and probe_flex_attention(
            device,
            amp_dtype,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.hidden_size // cfg.num_attention_heads,
            CTX,
            cfg.sliding_window,
        )
    )
    params, active, per_token = training_budget(model, args.batch, flex_attn=flex_attn_ok, microbatch=args.microbatch)
    flops_by_type = {key: math.ceil(value * args.tokens) for key, value in per_token.items()}
    flops_full = sum(flops_by_type.values())
    if flops_full > MAX_FLOPS_BUDGET:
        raise ValueError(f"Presupuesto excedido (flex_attn={flex_attn_ok}): {flops_full:,} > {MAX_FLOPS_BUDGET:,}")

    print(
        f"[{args.variante}] params={params:,} | activos={active:,} | tokens={args.tokens:,} "
        f"| filas_unicas={filas_unicas:,} | filas_rep={filas_repetidas:,}/{filas_repetidas_full:,} "
        f"| full_steps={full_steps} | run_steps={run_steps} | batch={args.batch} | mb={args.microbatch} "
        f"| flops_full={flops_full:,} | swa={cfg.sliding_window}/{cfg.global_attn_stride} | canon_k={cfg.canon_kernel} "
        f"| normuon={not args.no_normuon} | reweight={args.reponderar_perdida} | drop_start={args.dropout_start_frac} "
        f"| dtype={amp_dtype} | grouped_mm={grouped_mm_ok} | flex_attn={flex_attn_ok} | ema_every={args.ema_every} "
        f"| gpu={torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}",
        flush=True,
    )

    rows, lang_ids, is_wiki = load_rows(run_rows, reweight_loss=args.reponderar_perdida, max_unique_rows=args.max_unique_rows)

    row_avg_bytes = None
    if args.reponderar_perdida and cfg.vocab_size == VOCAB:
        byte_lengths = load_token_byte_lengths(TOK_FILE, VOCAB)
        row_avg_bytes = np.empty(len(rows), dtype=np.float32)
        for start in range(0, len(rows), 50_000):
            sl = slice(start, start + 50_000)
            row_avg_bytes[sl] = byte_lengths[rows[sl, 1:]].mean(axis=1, dtype=np.float32)

    use_row_reweight = bool(args.reponderar_perdida and (lang_ids is not None or is_wiki is not None or row_avg_bytes is not None))

    cautious_wd = not args.no_cautious_wd
    use_normuon = not args.no_normuon
    opt_muon, opt_adam, opt_lazy = build_optimizers(
        model,
        args.lr_muon,
        args.lr_adam,
        args.wd,
        lr_muon_moe=args.lr_muon_moe,
        lr_lexical=args.lr_lexical,
        lr_embed=args.lr_embed,
        use_fused=device.type == "cuda",
        cautious_wd=cautious_wd,
        normuon=use_normuon,
        normuon_beta2=args.normuon_beta2,
        compile_lazy=compile_enabled,
        compile_muon=compile_enabled,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    forward_model = torch.compile(model) if compile_enabled else model

    out = args.salida
    out.mkdir(parents=True, exist_ok=True)
    resume_path = out / "resume.pt"
    start_step, elapsed, steps_since_ema = 0, 0.0, 0
    accumulation_offset = 0
    ema_state = None
    if resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=True)
        if st.get("batch") != args.batch or st.get("tokens_total") != args.tokens or not 0 <= st["step"] <= run_steps:
            raise ValueError("Reanudación incompatible con batch, tokens o pasos. Usa otra --salida.")
        if (
            st.get("semilla", args.semilla) != args.semilla
            or st.get("reponderar_perdida", False) != args.reponderar_perdida
            or st.get("max_unique_rows", args.max_unique_rows) != args.max_unique_rows
            or st.get("bpb_row_alpha", args.bpb_row_alpha) != args.bpb_row_alpha
            or st.get("hidden_size", cfg.hidden_size) != cfg.hidden_size
            or st.get("heads", cfg.num_attention_heads) != cfg.num_attention_heads
            or st.get("kv_heads", cfg.num_key_value_heads) != cfg.num_key_value_heads
            or st.get("layers", cfg.num_hidden_layers) != cfg.num_hidden_layers
            or st.get("top_k", cfg.num_experts_per_tok) != cfg.num_experts_per_tok
            or st.get("num_experts", cfg.num_experts) != cfg.num_experts
            or st.get("moe_dim", cfg.moe_intermediate_size) != cfg.moe_intermediate_size
            or st.get("shared_dim", cfg.shared_intermediate_size) != cfg.shared_intermediate_size
            or st.get("sliding_window", cfg.sliding_window) != cfg.sliding_window
            or st.get("global_attn_stride", cfg.global_attn_stride) != cfg.global_attn_stride
            or st.get("lexical_buckets", cfg.lexical_buckets) != cfg.lexical_buckets
            or st.get("lexical_num_hashes", cfg.lexical_num_hashes) != cfg.lexical_num_hashes
            or st.get("lexical_skip_bigram", cfg.lexical_skip_bigram) != cfg.lexical_skip_bigram
            or st.get("lexical_dropout", cfg.lexical_dropout) != cfg.lexical_dropout
            or st.get("resid_dropout", cfg.resid_dropout) != cfg.resid_dropout
            or st.get("dropout_start_frac", args.dropout_start_frac) != args.dropout_start_frac
            or st.get("canon_kernel", cfg.canon_kernel) != cfg.canon_kernel
            or st.get("copy_heads", cfg.copy_heads) != cfg.copy_heads
            or st.get("copy_max_suffix", cfg.copy_max_suffix) != cfg.copy_max_suffix
            or st.get("decay_schedule", args.decay_schedule) != args.decay_schedule
            or st.get("decay_frac", args.decay_frac) != args.decay_frac
            or st.get("lr_floor", args.lr_floor) != args.lr_floor
            or st.get("normuon", use_normuon) != use_normuon
            or st.get("ema_decay", args.ema_decay) != args.ema_decay
            or st.get("ema_every") != args.ema_every
            or st.get("router_bias_lr") != args.router_bias_lr
            or st.get("router_aux_coef") != args.router_aux_coef
            or st.get("router_z_coef") != args.router_z_coef
            or st.get("flex_attn") != flex_attn_ok
            or st.get("tie_word_embeddings") != cfg.tie_word_embeddings
            or "opt_lazy" not in st
        ):
            raise ValueError("Reanudación incompatible con la arquitectura o hiperparámetros. Usa otra --salida.")
        model.load_state_dict(st["model"])
        for key, opt in (("opt_muon", opt_muon), ("opt_adam", opt_adam), ("opt_lazy", opt_lazy)):
            saved = st[key]["param_groups"]
            if len(saved) != len(opt.param_groups) or any(
                old.get(field) != group.get(field)
                for old, group in zip(saved, opt.param_groups)
                for field in ("chunks", "split_dim", "ns_steps", "expert_ns_steps", "base_lr", "weight_decay", "cautious_wd", "normuon", "beta2", "betas")
            ):
                raise ValueError(f"resume.pt incompatible con los grupos o hiperparámetros de {key}. Usa otra --salida.")
            opt.load_state_dict(st[key])
        if use_scaler and st["scaler"]:
            scaler.load_state_dict(st["scaler"])
        if args.ema_decay > 0 and st["ema"] is not None:
            ema_state = {k: v.to(device) for k, v in st["ema"].items()}
        # Reanudar la secuencia de máscaras de dropout después de inicializar modelo y kernels.
        if "rng_cpu" in st:
            torch.set_rng_state(st["rng_cpu"])
        if device.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(st["rng_cuda"], device)
        start_step, elapsed, steps_since_ema = st["step"], st["elapsed"], st["steps_since_ema"]
        # Es posible reanudar con otro microbatch. Conservar el coste de los pasos ya ejecutados.
        accumulation_offset = st["accumulations"] - start_step * (args.batch // args.microbatch - 1)
        flops_by_type["flops_accumulation"] += accumulation_offset * params
        flops_full = sum(flops_by_type.values())
        if flops_full > MAX_FLOPS_BUDGET:
            raise ValueError(f"Presupuesto excedido al reanudar: {flops_full:,} > {MAX_FLOPS_BUDGET:,}")
        del st
        print(f"Reanudando desde paso {start_step}", flush=True)

    cuts = {round(full_steps * f): round(f * 100) for f in CHECKPOINTS}
    warm_steps = max(int(full_steps * 0.02), 1)
    all_params = [p for p in model.parameters() if p.requires_grad]

    # Compactación por paso de tablas léxicas (solo filas activas -> 8x menos AccumulateGrad y menos VRAM).
    stager = (
        LexicalStager(model, args.batch, CTX)
        if (not use_scaler and not args.no_stage_lexical)
        else None
    )
    if stager is not None and not stager.active:
        stager = None
    clip_params = (
        [stager.buffers.get(p, p) for p in all_params]
        if stager is not None
        else all_params
    )
    # Parámetros de embeddings de tokens (embed_tokens si no está atado + ple) que comparten unique(batch_ids).
    token_params: list[torch.nn.Parameter] = []
    if model.lm_head.weight is not model.embed_tokens.weight and model.embed_tokens.weight.requires_grad:
        token_params.append(model.embed_tokens.weight)
    for layer in model.layers:
        if layer.ple is not None and layer.ple.weight.requires_grad:
            token_params.append(layer.ple.weight)
    profiler = _StepProfiler(args.perfilar, device, start_step, args.perfilar_pasos)

    # Doble búfer CPU pinned para transferencia H2D asíncrona sin asignaciones por paso.
    pin_bufs = (
        [torch.empty((args.batch, CTX + 1), dtype=torch.int32, pin_memory=True) for _ in range(2)]
        if device.type == "cuda"
        else None
    )
    pin_nps = [buf.numpy() for buf in pin_bufs] if pin_bufs is not None else None
    pin_w_bufs = (
        [torch.empty((2, args.batch), dtype=torch.float32, pin_memory=True) for _ in range(2)]
        if (device.type == "cuda" and use_row_reweight)
        else None
    )
    pin_w_nps = [buf.numpy() for buf in pin_w_bufs] if pin_w_bufs is not None else None
    h2d_done = [torch.cuda.Event() for _ in pin_bufs] if pin_bufs is not None else None

    ema_fp_groups: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
    ema_other_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _bind_ema_views():
        ema_fp_groups.clear()
        ema_other_pairs.clear()
        by_key: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                dst_list, src_list = by_key.setdefault((v.device, v.dtype), ([], []))
                dst_list.append(ema_state[k])
                src_list.append(v.detach())
            else:
                ema_other_pairs.append((ema_state[k], v.detach()))
        ema_fp_groups.extend(by_key.values())

    if ema_state is not None:
        _bind_ema_views()

    t0 = mark = time.time()
    acc_lm_loss = torch.zeros((), device=device, dtype=torch.float32)
    acc_aux_loss = torch.zeros((), device=device, dtype=torch.float32)
    acc_expert_counts = torch.zeros((cfg.num_hidden_layers, cfg.num_experts), device=device, dtype=torch.float32)
    acc_steps = 0
    log_f = open(out / "log.jsonl", "a", encoding="utf-8")

    for step in range(start_step, run_steps):
        prof = profiler.is_active(step)
        if prof:
            profiler.mark("step_s")
        progress = step / max(full_steps - 1, 1)
        fac = wsd_factor(
            step, full_steps, decay_frac=args.decay_frac, floor=args.lr_floor, schedule=args.decay_schedule
        )
        mu_cur = 0.85 + 0.10 * min(step / warm_steps, 1.0)
        aux_mult = router_aux_multiplier(step, full_steps)
        bias_gamma = router_bias_gamma(step, full_steps, args.router_bias_lr)
        # El lote 7813 contiene 32 filas nuevas y 32 repetidas. La forma nunca cambia.
        repeated = step * args.batch + torch.arange(args.batch, device=device) >= args.max_unique_rows
        drop = repeated[:, None, None].float() * dropout_schedule_scale(progress, args.dropout_start_frac)
        model.z_loss_coef.fill_(1e-4 * (1 - progress))
        for g in opt_muon.param_groups:
            g["lr"] = g["base_lr"] * fac
            g["momentum"] = mu_cur
        for g in opt_adam.param_groups:
            g["lr"] = g["base_lr"] * fac
        for g in opt_lazy.param_groups:
            g["lr"] = g["base_lr"] * fac

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        opt_lazy.zero_grad(set_to_none=True)

        if prof:
            profiler.mark("h2d_s")
        row_start = step * args.batch
        slot = step & 1
        batch_rows_np = _slice_cyclic(rows, row_start, args.batch)
        if pin_bufs is not None:
            if step >= start_step + 2:
                h2d_done[slot].synchronize()
            pin_nps[slot][:] = batch_rows_np
            batch_t = pin_bufs[slot].to(device, non_blocking=True).long()
        else:
            batch_t = torch.from_numpy(np.ascontiguousarray(batch_rows_np, dtype=np.int32)).to(device).long()

        if use_row_reweight:
            step_lang = _slice_cyclic(lang_ids, row_start, args.batch) if lang_ids is not None else None
            step_wiki = _slice_cyclic(is_wiki, row_start, args.batch) if is_wiki is not None else None
            step_avg_b = _slice_cyclic(row_avg_bytes, row_start, args.batch) if row_avg_bytes is not None else None
            step_w_np = compute_phase_row_weights(
                step_lang,
                step_wiki,
                progress,
                row_avg_bytes=step_avg_b,
                bpb_row_alpha=args.bpb_row_alpha,
                batch_size=args.batch,
            )
            router_np = compute_router_weights(
                step_lang if step_lang is not None else np.full(args.batch, 4),
                step_avg_b if step_avg_b is not None else np.ones(args.batch, dtype=np.float32),
            )
            if pin_w_bufs is not None:
                pin_w_nps[slot][:] = (step_w_np, router_np)
                weights = pin_w_bufs[slot].to(device, non_blocking=True)
            else:
                weights = torch.from_numpy(np.stack((step_w_np, router_np))).to(device)
            w_chunks, router_chunks = (w.split(args.microbatch) for w in weights)
        else:
            w_chunks = router_chunks = None
        drop_chunks = drop.split(args.microbatch)

        if h2d_done is not None:
            h2d_done[slot].record()
        if prof:
            profiler.mark("h2d_e")
            profiler.mark("staging_s")

        batch_ids = batch_t[:, :-1]
        if stager is not None:
            lexical_stages, stage_meta = stager.prepare_step(batch_ids, args.microbatch)
        else:
            lexical_stages, stage_meta = None, {}
        if token_params:
            unique_tok = torch.unique(batch_ids.to(torch.int32)).long()
            active_rows = {p: unique_tok for p in token_params}
        else:
            active_rows = None
        if prof:
            profiler.mark("staging_e")
            profiler.mark("fwd_bwd_s")

        n_chunks = args.batch // args.microbatch
        step_counts = torch.zeros((cfg.num_hidden_layers, cfg.num_experts), device=device, dtype=torch.float32)

        for idx_c, chunk in enumerate(batch_t.split(args.microbatch)):
            inp = chunk[:, :-1]
            tgt = chunk[:, 1:]
            bms = (
                build_flex_block_masks(inp, cfg.eos_token_id, cfg.sliding_window, compile_mask=True)
                if flex_attn_ok
                else None
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                model_out = forward_model(
                    inp,
                    output_router_stats=True,
                    next_token_ids=tgt,
                    row_weights=w_chunks[idx_c] if w_chunks is not None else None,
                    router_weights=router_chunks[idx_c] if router_chunks is not None else None,
                    dropout_scale=drop_chunks[idx_c],
                    lexical_stage=lexical_stages[idx_c] if lexical_stages is not None else None,
                    block_masks=bms,
                )
                lm_loss = model_out.loss
                if w_chunks is not None:
                    # Las filas oficiales tienen CTX objetivos. Conservar su peso global al acumular microbatches.
                    lm_loss = lm_loss * w_chunks[idx_c].mean()
                aux_loss = model_out.aux_loss * aux_mult
                total_loss = lm_loss + aux_loss

            scaled = total_loss / n_chunks
            scaler.scale(scaled).backward()
            acc_lm_loss.add_(lm_loss.detach() / n_chunks)
            acc_aux_loss.add_(aux_loss.detach() / n_chunks)
            if model_out.expert_counts is not None:
                step_counts.add_(model_out.expert_counts)

        if prof:
            profiler.mark("fwd_bwd_e")
            profiler.mark("clip_s")
        scaler.unscale_(opt_muon)
        scaler.unscale_(opt_adam)
        scaler.unscale_(opt_lazy)
        grad_norm = _clip_grad_norm_fast(clip_params, 1.0, error_if_nonfinite=not use_scaler)
        finite = not use_scaler or bool(torch.isfinite(grad_norm))
        if prof:
            profiler.mark("clip_e")
        if finite:
            if prof:
                profiler.mark("muon_s")
            scaler.step(opt_muon, expert_counts=step_counts)
            if bias_gamma > 0.0:
                update_expert_biases(model, step_counts, bias_gamma)
            if prof:
                profiler.mark("muon_e")
                profiler.mark("adamw_s")
            scaler.step(opt_adam)
            if prof:
                profiler.mark("adamw_e")
                profiler.mark("lazy_adam_s")
            staged_grads = LexicalStager.collect_staged_grads(stage_meta) if stage_meta else None
            scaler.step(opt_lazy, active_rows=active_rows, staged_grads=staged_grads)
            if prof:
                profiler.mark("lazy_adam_e")
        scaler.update()

        acc_expert_counts.add_(step_counts)
        done = step + 1
        if prof:
            profiler.mark("ema_s")
        checkpoint = done in cuts or done == run_steps
        ema_start = int(full_steps * 0.70)
        if args.ema_decay > 0 and (done >= ema_start or ema_state is not None):
            with torch.no_grad():
                if finite and ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    _bind_ema_views()
                elif finite:
                    steps_since_ema += 1
                # Si GradScaler descartó este paso aún puede haber actualizaciones válidas pendientes.
                # Una pausa intermedia (--pasos) no debe cambiar la EMA de los cortes oficiales.
                if steps_since_ema and (done in cuts or steps_since_ema >= args.ema_every):
                    decay_k = args.ema_decay**steps_since_ema
                    for dst_list, src_list in ema_fp_groups:
                        torch._foreach_mul_(dst_list, decay_k)
                        torch._foreach_add_(dst_list, src_list, alpha=1.0 - decay_k)
                    for dst, src in ema_other_pairs:
                        dst.copy_(src)
                    steps_since_ema = 0
        if prof:
            profiler.mark("ema_e")
            profiler.mark("step_e")
            profiler.finish_step(step)

        acc_steps += 1
        if done % 50 == 0 or done == run_steps:
            mean_lm = acc_lm_loss.item() / acc_steps
            mean_aux = acc_aux_loss.item() / acc_steps
            mean_per_e = acc_expert_counts.float().mean(dim=-1, keepdim=True).clamp_min(1e-6)
            rel_load = acc_expert_counts.float() / mean_per_e
            max_load = rel_load.max().item()
            dead_experts = int((rel_load < 0.10).sum().item())
            dt = max(time.time() - mark, 1e-6)
            tps = acc_steps * args.batch * CTX / dt
            rec = {
                "paso": done,
                "tokens": done * args.batch * CTX,
                "perdida": round(mean_lm, 4),
                "perdida_aux": round(mean_aux, 5),
                "moe_max_load": round(max_load, 2),
                "moe_dead": dead_experts,
                "lr_muon": round(args.lr_muon * fac, 6),
                "tokens_por_s": round(tps),
            }
            print(json.dumps(rec), file=log_f, flush=True)
            print(rec, flush=True)
            acc_lm_loss.zero_()
            acc_aux_loss.zero_()
            acc_expert_counts.zero_()
            acc_steps, mark = 0, time.time()

        if checkpoint:
            ck_name = f"ck_{cuts[done]:03d}" if done in cuts else f"ck_step_{done}"
            if ema_state is not None:
                orig = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state)
                if steps_since_ema:
                    # Refrescar solo la exportación parcial, sin alterar la EMA de resume.pt.
                    decay_k = args.ema_decay**steps_since_ema
                    for key, value in model.state_dict().items():
                        if value.is_floating_point():
                            value.mul_(decay_k).add_(orig[key].to(device), alpha=1 - decay_k)
                save_hf_checkpoint(model, out / ck_name)
                model.load_state_dict(orig)
                del orig
            else:
                save_hf_checkpoint(model, out / ck_name)
            tmp = resume_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt_muon": opt_muon.state_dict(),
                    "opt_adam": opt_adam.state_dict(),
                    "opt_lazy": opt_lazy.state_dict(),
                    "semilla": args.semilla,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "batch": args.batch,
                    "hidden_size": cfg.hidden_size,
                    "heads": cfg.num_attention_heads,
                    "kv_heads": cfg.num_key_value_heads,
                    "layers": cfg.num_hidden_layers,
                    "top_k": cfg.num_experts_per_tok,
                    "num_experts": cfg.num_experts,
                    "moe_dim": cfg.moe_intermediate_size,
                    "shared_dim": cfg.shared_intermediate_size,
                    "sliding_window": cfg.sliding_window,
                    "global_attn_stride": cfg.global_attn_stride,
                    "lexical_buckets": cfg.lexical_buckets,
                    "lexical_num_hashes": cfg.lexical_num_hashes,
                    "lexical_skip_bigram": cfg.lexical_skip_bigram,
                    "lexical_dropout": cfg.lexical_dropout,
                    "resid_dropout": cfg.resid_dropout,
                    "dropout_start_frac": args.dropout_start_frac,
                    "canon_kernel": cfg.canon_kernel,
                    "copy_heads": cfg.copy_heads,
                    "copy_max_suffix": cfg.copy_max_suffix,
                    "decay_schedule": args.decay_schedule,
                    "decay_frac": args.decay_frac,
                    "lr_floor": args.lr_floor,
                    "normuon": use_normuon,
                    "ema_decay": args.ema_decay,
                    "ema_every": args.ema_every,
                    "steps_since_ema": steps_since_ema,
                    "microbatch": args.microbatch,
                    "accumulations": accumulation_offset + done * (n_chunks - 1),
                    "router_bias_lr": args.router_bias_lr,
                    "router_aux_coef": args.router_aux_coef,
                    "router_z_coef": args.router_z_coef,
                    "flex_attn": flex_attn_ok,
                    "tie_word_embeddings": cfg.tie_word_embeddings,
                    "reponderar_perdida": args.reponderar_perdida,
                    "bpb_row_alpha": args.bpb_row_alpha,
                    "max_unique_rows": args.max_unique_rows,
                    "tokens_total": args.tokens,
                    "scaler": scaler.state_dict(),
                    "ema": ema_state,
                    "step": done,
                    "elapsed": elapsed + time.time() - t0,
                },
                tmp,
            )
            tmp.replace(resume_path)
            print(f"Guardado {ck_name} ({done * args.batch * CTX:,} tokens)", flush=True)

    profiler.print_summary()
    log_f.close()
    seconds = elapsed + time.time() - t0
    tokens = run_steps * args.batch * CTX
    perfil_summary = profiler.summary()
    flops_run = {key: math.ceil(value * tokens) for key, value in per_token.items()}
    flops_run["flops_accumulation"] += accumulation_offset * params
    summary = {
        "variante": args.variante,
        "revision_datos": REVISION,
        "contexto": CTX,
        "parcial": run_steps < full_steps,
        "semilla": args.semilla,
        "parametros": params,
        "parametros_totales": params,
        "parametros_activos": active,
        "tokens": tokens,
        "tokens_objetivo": args.tokens,
        "filas_totales": run_rows,
        "filas_objetivo": full_rows,
        "filas_unicas": filas_unicas,
        "filas_repetidas": filas_repetidas,
        "filas_repetidas_full": filas_repetidas_full,
        "max_filas_unicas": args.max_unique_rows,
        "epocas": run_rows / args.max_unique_rows,
        "epocas_objetivo": full_rows / args.max_unique_rows,
        **flops_run,
        "flops_total": sum(flops_run.values()),
        "flops_full": flops_full,
        "como_se_cuentan_los_flops": (
            "Estimación 6ND activo + 18 FLOPs por dimensión y par de atención "
            + ("en bloques Flex de 128 completos" if flex_attn_ok else "en SDPA densa")
            + " + Delta densa, copia, SplineKAN, recargos escalares, acumulación, NorMuon NS=5/3 y optimizador/EMA. "
            "Sin descuentos por <eos>, precisión ni expertos vacíos."
        ),
        "desglose_flops_full": flops_by_type,
        "num_experts": cfg.num_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "moe_intermediate_size": cfg.moe_intermediate_size,
        "shared_intermediate_size": cfg.shared_intermediate_size,
        "sliding_window": cfg.sliding_window,
        "global_attn_stride": cfg.global_attn_stride,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "lexical_buckets": cfg.lexical_buckets,
        "lexical_num_hashes": cfg.lexical_num_hashes,
        "lexical_skip_bigram": cfg.lexical_skip_bigram,
        "lexical_dropout": cfg.lexical_dropout,
        "resid_dropout": cfg.resid_dropout,
        "dropout_start_frac": args.dropout_start_frac,
        "canon_kernel": cfg.canon_kernel,
        "copy_heads": cfg.copy_heads,
        "copy_dim": cfg.copy_dim,
        "copy_max_suffix": cfg.copy_max_suffix,
        "cautious_wd": cautious_wd,
        "normuon": use_normuon,
        "normuon_beta2": args.normuon_beta2,
        "decay_schedule": args.decay_schedule,
        "decay_frac": args.decay_frac,
        "lr_floor": args.lr_floor,
        "use_canon": cfg.use_canon,
        "use_vres": cfg.use_vres,
        "use_unet": cfg.use_unet_skip,
        "use_x0_res": cfg.use_x0_res,
        "use_attn_gate": cfg.use_attn_gate,
        "use_copy": cfg.use_copy,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "reponderar_perdida": args.reponderar_perdida,
        "bpb_row_alpha": args.bpb_row_alpha,
        "grouped_mm": grouped_mm_ok,
        "flex_attn": flex_attn_ok,
        "stage_lexical": stager is not None,
        "ema_every": args.ema_every,
        "ema_decay": args.ema_decay,
        "ple_dim": cfg.ple_dim,
        "morph_buckets": cfg.morph_buckets,
        "z_loss_inicial": 1e-4,
        "microbatch": args.microbatch,
        "segundos": round(seconds),
        "tokens_por_s": round(tokens / max(seconds, 1e-6)),
        "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0.0,
        "vram_reservada_max_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2) if device.type == "cuda" else 0.0,
        **({"perfil_ms": perfil_summary} if perfil_summary is not None else {}),
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("RESUMEN:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
