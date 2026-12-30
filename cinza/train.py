#!/usr/bin/env python3
"""Entrenador limpio para Cinza en Parámetro Minigolfo.

- Usa el dataset oficial en orden estricto (rubenfb23/parametro-golfo-train @ afaac33...).
- Optimizador Muon (Newton-Schulz) en matrices 2D ocultas (con split en kv_proj y gate_up)
  + AdamW con LR diferenciado para tablas léxicas dispersas, embed_tokens y pesos densos auxiliares.
- Schedule WSD (warmup -> estable -> decay) + EMA opcional en el tramo final.
- Exporta checkpoints HF autocontenidos con el tokenizador oficial (compatibles con lm-eval).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from modeling_cinza import (
    CinzaConfig,
    CinzaForCausalLM,
    count_params,
)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOK_FILE = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"

VOCAB = 16384
CTX = 1000
MINIGOLFO_TOKENS = 500_000_000
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


@torch.no_grad()
def _zeropower_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.float()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if g.is_cuda and torch.cuda.get_device_capability(g.device)[0] >= 8:
        x = x.bfloat16()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1)
    for _ in range(steps):
        aa = x @ x.transpose(-2, -1)
        x = a * x + (b * aa + c * (aa @ aa)) @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


class SimpleMuon(torch.optim.Optimizer):
    """Muon compacto con Newton-Schulz (5 pasos), split en proyecciones fusionadas y escalado RMS."""

    def __init__(self, params, lr=2e-3, momentum=0.95, weight_decay=0.05, ns_steps=5, chunks=1):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps, chunks=chunks)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]
            ns = group["ns_steps"]
            chunks = group["chunks"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(mu).add_(g)
                u = g.add(buf, alpha=mu)  # Nesterov
                if chunks > 1:
                    rows = p.size(0) // chunks
                    orth = _zeropower_newtonschulz5(u.view(chunks, rows, p.size(1)), steps=ns).reshape_as(p)
                    scale = 0.2 * math.sqrt(max(rows, p.size(1)))
                else:
                    orth = _zeropower_newtonschulz5(u, steps=ns)
                    scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)


def load_rows(max_rows: int) -> np.ndarray:
    path = hf_hub_download(
        DATASET,
        "data/train-00000-of-00004.parquet",
        repo_type="dataset",
        revision=REVISION,
    )
    col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
    arr = col.flatten().to_numpy().reshape(-1, CTX + 1)
    if len(arr) < max_rows:
        raise ValueError(f"El primer shard solo contiene {len(arr)} filas, se necesitan {max_rows}")
    return arr[:max_rows]


def wsd_factor(step: int, total: int, warmup_frac: float = 0.02, decay_frac: float = 0.30, floor: float = 0.05) -> float:
    warm = max(int(total * warmup_frac), 1)
    decay_start = max(int(total * (1.0 - decay_frac)), warm)
    if step < warm:
        return (step + 1) / warm
    if step < decay_start:
        return 1.0
    prog = min((step - decay_start) / max(total - decay_start - 1, 1), 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))


def save_hf_checkpoint(model: CinzaForCausalLM, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.auto_map = {
        "AutoConfig": "modeling_cinza.CinzaConfig",
        "AutoModelForCausalLM": "modeling_cinza.CinzaForCausalLM",
    }
    model.save_pretrained(out_dir, safe_serialization=True)
    shutil.copy2(SCRIPT_DIR / "modeling_cinza.py", out_dir / "modeling_cinza.py")
    PreTrainedTokenizerFast(
        tokenizer_file=str(TOK_FILE),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out_dir)


def build_optimizers(
    model: CinzaForCausalLM,
    lr_muon: float,
    lr_adam: float,
    wd: float,
    lr_lexical: float | None = None,
    lr_embed: float | None = None,
    use_fused: bool = False,
):
    if lr_lexical is None:
        lr_lexical = 8.0 * lr_adam
    if lr_embed is None:
        lr_embed = 3.0 * lr_adam

    tied = model.lm_head.weight is model.embed_tokens.weight
    muon_params, muon_split2 = [], []
    adam_decay, adam_nodecay, adam_embed, adam_lexical = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name in {"lexical.bigram.weight", "lexical.trigram.weight"}:
            adam_lexical.append(p)
        elif name == "embed_tokens.weight" and not tied:
            adam_embed.append(p)
        elif p.ndim != 2 or name in {"embed_tokens.weight", "lm_head.weight", "copy_head.gate.weight"}:
            adam_nodecay.append(p)
        elif name.startswith("layers.") and (name.endswith(".kv_proj.weight") or name.endswith(".gate_up.weight")):
            muon_split2.append(p)
        elif name.startswith("layers.") and not name.endswith(".attn_gate.weight"):
            muon_params.append(p)
        else:  # Proyecciones léxica (gate_proj/proj), de copia (qkv) y attn_gate de los bloques.
            adam_decay.append(p)

    muon_groups = [{"params": muon_params, "chunks": 1, "base_lr": lr_muon}]
    if muon_split2:
        muon_groups.append({"params": muon_split2, "chunks": 2, "base_lr": lr_muon})
    opt_muon = SimpleMuon(muon_groups, lr=lr_muon, momentum=0.95, weight_decay=wd)

    adam_groups = [
        {"params": adam_decay, "lr": lr_adam, "base_lr": lr_adam, "weight_decay": wd},
        {"params": adam_nodecay, "lr": lr_adam, "base_lr": lr_adam, "weight_decay": 0.0},
    ]
    if adam_embed:
        adam_groups.append({"params": adam_embed, "lr": lr_embed, "base_lr": lr_embed, "weight_decay": 0.0})
    if adam_lexical:
        adam_groups.append({"params": adam_lexical, "lr": lr_lexical, "base_lr": lr_lexical, "weight_decay": 0.0})
    opt_adam = torch.optim.AdamW(
        adam_groups,
        lr=lr_adam,
        betas=(0.9, 0.95),
        fused=use_fused,
    )
    return opt_muon, opt_adam


def training_budget(model: CinzaForCausalLM):
    cfg = model.config
    d, layers = cfg.hidden_size, cfg.num_hidden_layers
    heads, kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
    kv_d = kv_heads * (d // heads)
    t, w, r = cfg.max_position_embeddings, cfg.lexical_dim, cfg.copy_dim
    total = count_params(model)
    # Solo las tablas de lookup son dispersas (1 fila activa/token): bigram, trigram y embed_tokens si es independiente.
    # lm_head es una proyección densa sobre todo el vocabulario y siempre cuenta completo en active.
    sparse = 2 * (cfg.lexical_buckets - 1) * w
    if not cfg.tie_word_embeddings:
        sparse += (cfg.vocab_size - 1) * d
    active = total - sparse
    # Estimación algorítmica estricta de entrenamiento (3× forward). Además de 6N_activo, cargamos
    # de nuevo Canon, gates, normas y proyecciones auxiliares para hacer explícito su coste.
    per_token = {
        "flops_6nd": 6 * active,
        # QK y AV causales: T(T+1)/2 pares por cabeza. La copia calcula la matriz completa.
        "flops_sdpa": 6 * (t + 1) * layers * d,
        "flops_sdpa_softmax": 9 * (t + 1) * layers * heads,
        "flops_canon": 12 * layers * d * cfg.canon_kernel if cfg.use_canon else 0,
        "flops_skips": 6 * model.half_layers * d if cfg.use_unet_skip else 0,
        "flops_vres": (9 * kv_d + 12 * kv_heads) * (layers - 1) if cfg.use_vres else 0,
        "flops_x0_res": 9 * (layers - 1) * d if cfg.use_x0_res else 0,
        "flops_attn_gate": layers * (6 * d * heads + 15 * heads + 6 * d) if cfg.use_attn_gate else 0,
        "flops_norm": 18 * ((2 * layers + 1) * d + layers * (d + kv_d) + 2 * w + (2 * r if cfg.use_copy else 0)),
        "flops_rope": 12 * layers * (d + kv_d),
        "flops_swiglu": 18 * layers * cfg.intermediate_size,
        "flops_residual": 6 * layers * d,
        "flops_ce": 18 * cfg.vocab_size,
        "flops_token_lookup": 6 * d,
        "flops_lexical_hash_lookup": 3 * (16 + 4 * w),
        "flops_lexical_proj": 6 * (4 * w * d + 6 * w + d),
        "flops_copy_proj_gate": 6 * (3 * r * d + d + 6) if cfg.use_copy else 0,
        "flops_copy_scores": 6 * t * r if cfg.use_copy else 0,
        # Sufijos 1-3, decaimiento de recencia, máscara, softmax con opción nula, puerta, mezcla y log.
        "flops_copy_mix": 3 * (2 * r + 24 * (t + 1) + 12 + 3 * cfg.vocab_size) if cfg.use_copy else 0,
    }
    return total, active, per_token


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", default="cinza")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--batch", type=int, default=32, help="filas por paso (32 -> 15.625 pasos en Minigolfo)")
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--pasos", type=int, default=None, help="detener en este paso (útil para ablación al 10%)")
    ap.add_argument("--lr-muon", type=float, default=2e-3)
    ap.add_argument("--lr-adam", type=float, default=1.5e-3)
    ap.add_argument("--lr-embed", type=float, default=4.5e-3, help="LR AdamW para embed_tokens desacoplado")
    ap.add_argument("--lr-lexical", type=float, default=1.2e-2, help="LR AdamW para tablas hash dispersas")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--no-canon", action="store_true")
    ap.add_argument("--no-vres", action="store_true")
    ap.add_argument("--no-unet", action="store_true")
    ap.add_argument("--no-x0-res", action="store_true")
    ap.add_argument("--no-attn-gate", action="store_true")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--tie-embeddings", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="0 para desactivar EMA en el tramo de decay")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.batch <= 0 or args.microbatch <= 0 or args.batch % args.microbatch:
        raise ValueError("--batch y --microbatch deben ser positivos y el primero múltiplo del segundo")
    full_steps, remainder = divmod(MINIGOLFO_TOKENS, args.batch * CTX)
    if remainder:
        raise ValueError("--batch debe dividir las 500.000 filas de Minigolfo")
    run_steps = full_steps if args.pasos is None else args.pasos
    if not 1 <= run_steps <= full_steps:
        raise ValueError(f"--pasos debe estar entre 1 y {full_steps}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Solo usar BF16 en GPUs Ampere+ (CC >= 8.0) con Tensor Cores nativos para BF16;
    # en Turing (T4, CC 7.5) FP16 + GradScaler usa Tensor Cores y es ~4-6x más rápido.
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16

    torch.manual_seed(args.semilla)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.semilla)
        torch.set_float32_matmul_precision("high")

    cfg = CinzaConfig(
        vocab_size=VOCAB,
        max_position_embeddings=CTX,
        use_canon=not args.no_canon,
        use_vres=not args.no_vres,
        use_unet_skip=not args.no_unet,
        use_x0_res=not args.no_x0_res,
        use_attn_gate=not args.no_attn_gate,
        use_copy=not args.no_copy,
        tie_word_embeddings=args.tie_embeddings,
    )
    model = CinzaForCausalLM(cfg).to(device)
    params, active, per_token = training_budget(model)
    flops_full = sum(per_token.values()) * MINIGOLFO_TOKENS
    if flops_full > 295_000_000_000_000_000:
        raise ValueError(f"Presupuesto excedido: {flops_full:,} > 2,95e17")
    print(
        f"[{args.variante}] params={params:,} | activos={active:,} | full_steps={full_steps} | run_steps={run_steps} "
        f"| flops_full={flops_full:,} | dtype={amp_dtype} | gpu={torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}",
        flush=True,
    )

    rows = load_rows(run_steps * args.batch)
    opt_muon, opt_adam = build_optimizers(
        model,
        args.lr_muon,
        args.lr_adam,
        args.wd,
        lr_lexical=args.lr_lexical,
        lr_embed=args.lr_embed,
        use_fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    forward_model = model
    if device.type == "cuda" and not args.no_compile and use_bf16:
        forward_model = torch.compile(model)

    out = args.salida
    out.mkdir(parents=True, exist_ok=True)
    resume_path = out / "resume.pt"
    start_step, elapsed = 0, 0.0
    ema_state = None
    if resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=True)
        if st.get("batch") != args.batch or not 0 <= st["step"] <= run_steps:
            raise ValueError("Reanudación incompatible con el batch o los pasos. Usa otra --salida.")
        model.load_state_dict(st["model"])
        for key, opt in (("opt_muon", opt_muon), ("opt_adam", opt_adam)):
            saved = st[key]["param_groups"]
            if len(saved) != len(opt.param_groups) or any(
                old.get(field) != group.get(field)
                for old, group in zip(saved, opt.param_groups)
                for field in ("chunks", "base_lr", "weight_decay")
            ):
                raise ValueError(f"resume.pt incompatible con los grupos o hiperparámetros de {key}. Usa otra --salida.")
            opt.load_state_dict(st[key])
        if use_scaler and st["scaler"]:
            scaler.load_state_dict(st["scaler"])
        if args.ema_decay > 0 and st["ema"] is not None:
            ema_state = {k: v.to(device) for k, v in st["ema"].items()}
        start_step, elapsed = st["step"], st["elapsed"]
        del st
        print(f"Reanudando desde paso {start_step}", flush=True)

    cuts = {round(full_steps * f): round(f * 100) for f in CHECKPOINTS}
    ema_start = int(full_steps * 0.80)
    warm_steps = max(int(full_steps * 0.02), 1)

    t0 = mark = time.time()
    acc_loss = 0.0
    acc_steps = 0
    log_f = open(out / "log.jsonl", "a", encoding="utf-8")

    for step in range(start_step, run_steps):
        fac = wsd_factor(step, full_steps)
        # Calentamiento suave de momentum en Muon (0.85 -> 0.95) durante la rampa inicial.
        mu_cur = 0.85 + 0.10 * min(step / warm_steps, 1.0)
        for g in opt_muon.param_groups:
            g["lr"] = g["base_lr"] * fac
            g["momentum"] = mu_cur
        for g in opt_adam.param_groups:
            g["lr"] = g["base_lr"] * fac

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        batch_np = rows[step * args.batch : (step + 1) * args.batch]
        batch_t = torch.from_numpy(np.ascontiguousarray(batch_np, dtype=np.int32)).to(device, non_blocking=True).long()
        n_chunks = args.batch // args.microbatch

        for chunk in batch_t.split(args.microbatch):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = forward_model(chunk[:, :-1]).logits
                loss = F.nll_loss(logits.reshape(-1, VOCAB), chunk[:, 1:].reshape(-1))
            scaled = loss / n_chunks
            scaler.scale(scaled).backward()
            acc_loss += scaled.detach()

        scaler.unscale_(opt_muon)
        scaler.unscale_(opt_adam)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not use_scaler)
        # El clipping es global: un overflow en un grupo invalida el paso de ambos.
        finite = not use_scaler or bool(torch.isfinite(grad_norm))
        if finite:
            scaler.step(opt_muon)
            scaler.step(opt_adam)
        scaler.update()

        done = step + 1
        if finite and args.ema_decay > 0 and done >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        ema_state[k].mul_(args.ema_decay).add_(v.detach(), alpha=1.0 - args.ema_decay)

        acc_steps += 1
        if done % 50 == 0 or done == run_steps:
            mean_loss = acc_loss.item() / acc_steps
            dt = max(time.time() - mark, 1e-6)
            tps = acc_steps * args.batch * CTX / dt
            rec = {
                "paso": done,
                "tokens": done * args.batch * CTX,
                "perdida": round(mean_loss, 4),
                "lr_muon": round(args.lr_muon * fac, 6),
                "tokens_por_s": round(tps),
            }
            print(json.dumps(rec), file=log_f, flush=True)
            print(rec, flush=True)
            acc_loss, acc_steps, mark = 0.0, 0, time.time()

        if done in cuts or done == run_steps:
            ck_name = f"ck_{cuts[done]:03d}" if done in cuts else f"ck_step_{done}"
            if done == full_steps and ema_state is not None:
                orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state)
                save_hf_checkpoint(model, out / ck_name)
                model.load_state_dict(orig)
            else:
                save_hf_checkpoint(model, out / ck_name)
            tmp = resume_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt_muon": opt_muon.state_dict(),
                    "opt_adam": opt_adam.state_dict(),
                    "batch": args.batch,
                    "scaler": scaler.state_dict(),
                    "ema": ema_state,
                    "step": done,
                    "elapsed": elapsed + time.time() - t0,
                },
                tmp,
            )
            tmp.replace(resume_path)
            print(f"Guardado {ck_name} ({done * args.batch * CTX:,} tokens)", flush=True)

    log_f.close()
    seconds = elapsed + time.time() - t0
    tokens = run_steps * args.batch * CTX
    summary = {
        "variante": args.variante,
        "parcial": run_steps < full_steps,
        "semilla": args.semilla,
        "parametros": params,
        "parametros_totales": params,
        "parametros_activos": active,
        "tokens": tokens,
        **{key: value * tokens for key, value in per_token.items()},
        "flops_total": sum(per_token.values()) * tokens,
        "flops_full": flops_full,
        "desglose_flops_full": {key: value * MINIGOLFO_TOKENS for key, value in per_token.items()},
        "use_canon": not args.no_canon,
        "use_vres": not args.no_vres,
        "use_unet": not args.no_unet,
        "use_x0_res": not args.no_x0_res,
        "use_attn_gate": not args.no_attn_gate,
        "use_copy": cfg.use_copy,
        "tie_word_embeddings": args.tie_embeddings,
        "segundos": round(seconds),
        "tokens_por_s": round(tokens / max(seconds, 1e-6)),
        "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0.0,
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("RESUMEN:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
