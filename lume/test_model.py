"""Tests locales sin GPU para Canon-ResFormer:
1. Conteo de parámetros y presupuesto de FLOPs <= 3e17.
2. Invarianza causal estricta en FP32 (cambiar tokens futuros no altera logits pasados).
3. Guardado y recarga con AutoModelForCausalLM(..., trust_remote_code=True).
"""
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from modeling_canon_resformer import (
    CanonResFormerConfig,
    CanonResFormerForCausalLM,
    count_params,
)
from train import save_hf_checkpoint


def test_params_and_flops():
    cfg = CanonResFormerConfig()
    m = CanonResFormerForCausalLM(cfg)
    n = count_params(m)
    flops = 6 * n * 500_000_000
    print(f"Params: {n:,} | 6ND@500M: {flops:.3e}")
    assert n < 98_500_000, f"Demasiados parámetros: {n}"
    assert flops < 3e17, f"Excede 3e17 FLOPs: {flops}"


def test_strict_causality():
    torch.manual_seed(0)
    cfg = CanonResFormerConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=32,
    )
    m = CanonResFormerForCausalLM(cfg).eval()
    # Perturbar pesos de Canon Conv1d para probar los 4 taps del kernel
    with torch.no_grad():
        for mod in m.modules():
            if hasattr(mod, "conv"):
                torch.nn.init.normal_(mod.conv.weight, std=0.2)
        if m.skip_weights is not None:
            m.skip_weights.fill_(0.25)

    x1 = torch.randint(0, 256, (2, 16))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(0, 256, (2, 6))

    with torch.no_grad():
        y1 = m(x1).logits
        y2 = m(x2).logits

    diff = (y1[:, :10] - y2[:, :10]).abs().max().item()
    print(f"Max causal diff (pos < 10): {diff:.2e}")
    assert diff < 1e-5, f"Fuga causal detectada: {diff}"


def test_hf_roundtrip():
    cfg = CanonResFormerConfig(
        vocab_size=16384,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=32,
    )
    m = CanonResFormerForCausalLM(cfg).eval()
    x = torch.randint(0, 16384, (1, 12))
    with torch.no_grad():
        y_ref = m(x).logits

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ck"
        save_hf_checkpoint(m, p)
        loaded = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True).eval()
        with torch.no_grad():
            y_new = loaded(x).logits
        diff = (y_ref - y_new).abs().max().item()
        print(f"HF roundtrip max diff: {diff:.2e}")
        assert diff < 1e-5


if __name__ == "__main__":
    test_params_and_flops()
    test_strict_causality()
    test_hf_roundtrip()
    print("ALL TESTS PASSED")
