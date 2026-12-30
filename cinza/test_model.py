"""Pruebas CPU de presupuesto, copia probabilística estricta, gradientes y recarga HF de Cinza."""
import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from modeling_cinza import CinzaConfig, CinzaForCausalLM
from train import MINIGOLFO_TOKENS, build_optimizers, save_hf_checkpoint, training_budget


def small_model(use_copy=True):
    return CinzaForCausalLM(CinzaConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        lexical_buckets=128,
        lexical_dim=8,
        copy_dim=8,
        max_position_embeddings=32,
        use_copy=use_copy,
        tie_word_embeddings=False,
    ))


def test_params_and_flops():
    with torch.device("meta"):
        m = CinzaForCausalLM(CinzaConfig())
        plain = CinzaForCausalLM(CinzaConfig(use_copy=False))
    assert m.lm_head.weight is not m.embed_tokens.weight
    total, active, costs = training_budget(m)
    assert total == sum(p.numel() for p in m.parameters()) == 121_302_776
    assert active == total - 2 * (262144 - 1) * 48 - (16384 - 1) * 640 == 85_651_928
    assert costs["flops_6nd"] == 6 * active
    full = sum(costs.values()) * MINIGOLFO_TOKENS
    print(f"Params: {total:,} | activos: {active:,} | FLOPs@500M: {full:,}")
    assert full == 290_997_642_000_000_000 <= 2.95e17 < 3e17
    total, active, costs = training_budget(plain)
    assert (total, active) == (121_179_121, 85_528_273)
    assert sum(costs.values()) * MINIGOLFO_TOKENS == 289_952_973_000_000_000


@torch.no_grad()
def test_copy():
    m = small_model().eval()
    head = m.copy_head
    assert not head.gate.weight.any()
    assert math.isclose(head.gate.bias.item(), -2.0, rel_tol=1e-6)
    assert abs(m.lexical.proj.weight.std().item() - 0.001) < 0.0005
    assert abs(m.lm_head.weight.std().item() - 0.005) < 0.001

    # Fijamos puerta en 0 (g = 0.5*(1-1e-4)), recency = 0 (logit muy negativo) y null_bias = 1.5.
    head.gate.bias.fill_(0.0)
    head.recency_logit.fill_(-30.0)
    g = (1.0 - 1e-4) * 0.5
    ids = torch.tensor([[-1, 7, 8, 9, 7, 8, 13]])
    base_logits = torch.zeros(1, 7, 16)
    out = head(torch.zeros(1, 7, 64), ids, base_logits, has_padding=True)

    # Log-probabilidades exactamente normalizadas en toda la secuencia (compatible con nll_loss y cross_entropy).
    torch.testing.assert_close(torch.logsumexp(out, dim=-1), torch.zeros(1, 7), rtol=0, atol=1e-5)
    # Sin pasado válido (t=0 padding, t=1 primer token válido), la distribución es exactamente la del LM base.
    torch.testing.assert_close(out[:, :2], torch.full((1, 2, 16), -math.log(16)), rtol=1e-5, atol=1e-5)

    # En t=5 (n_valid=4 -> j=1..4: tokens 7,8,9,7), solo j=3 (token 9) continúa (7,8) con bono 3+5=8.
    # Ningún otro j coincide con sufijo 8, y el token 13 (j=6) aún no existe.
    null_w = 4.0 * math.exp(1.5)
    denom = math.exp(8.0) + 3.0 + null_w
    p_null = null_w / denom
    base_mass = 1.0 - g + g * p_null
    expected = torch.full((16,), base_mass / 16.0)
    expected[7] += g * (2.0 / denom)
    expected[8] += g * (1.0 / denom)
    expected[9] += g * (math.exp(8.0) / denom)
    torch.testing.assert_close(out[0, 5].exp(), expected, rtol=1e-5, atol=1e-5)

    # Las continuaciones 5, 6 y 7 coinciden en los últimos 3, 2 y 1 tokens, respectivamente.
    ids = torch.tensor([[-1, 2, 3, 4, 5, 3, 4, 6, 4, 7, 2, 3, 4]])
    p = head(torch.zeros(1, 13, 64), ids, torch.zeros(1, 13, 16))[0, -1].exp()
    bonus = torch.tensor([12.0, 8.0, 3.0]).exp()
    denom = bonus.sum() + 8 + 11 * math.exp(1.5)
    torch.testing.assert_close(p[5:8] - p[0], g * bonus / denom, rtol=1e-4, atol=1e-7)

    # Coincidencia de sufijo de longitud 3 a distancia 996: incluso si el LM base asigna -12 al token raro,
    # la mezcla probabilística lo rescata con >45% de probabilidad total.
    ids_long = torch.ones(1, 1000, dtype=torch.long)
    ids_long[0, :4] = torch.tensor([7, 8, 9, 14])
    ids_long[0, -3:] = torch.tensor([7, 8, 9])
    rare_logits = torch.zeros(1, 1000, 16)
    rare_logits[0, -1, 14] = -12.0
    out_long = head(torch.zeros(1, 1000, 64), ids_long, rare_logits, has_padding=False)
    torch.testing.assert_close(torch.logsumexp(out_long, dim=-1), torch.zeros(1, 1000), rtol=0, atol=1e-5)
    assert out_long[0, -1, 14].exp().item() > 0.45

    # Con exponente 1, dos continuaciones sin coincidencias pesan en razón inversa a la distancia.
    head.recency_logit.fill_(math.log(math.expm1(1.0)))
    scores = head(torch.zeros(1, 3, 64), torch.tensor([[2, 3, 4]]), torch.zeros(1, 3, 16))
    p = scores[0, -1].exp()
    torch.testing.assert_close(p[3] - p[0], 2 * (p[2] - p[0]))


@torch.no_grad()
def test_lexical_edges():
    m = small_model()
    mem = m.lexical
    ids = torch.tensor([[-1, 16383, 16382, 16381]])
    emb = m.embed_tokens(ids.clamp_min(0))
    out = mem(ids, emb)
    assert not out[:, :2].any()
    a, b, c = ids[0, 1:].tolist()
    bi = mem.bi_norm(mem.bigram.weight[[(a * 81013 + b) % 128, (b * 81013 + c) % 128]])
    tri = torch.zeros_like(bi)
    tri[1] = mem.tri_norm(mem.trigram.weight[(a * 104729 + b * 54449 + c) % 128])
    expected = mem.proj(torch.cat((bi, tri), dim=-1) * mem.gate_proj(emb[0, 2:]).sigmoid())
    torch.testing.assert_close(out[0, 2:], expected)


@torch.no_grad()
def test_strict_causality():
    torch.manual_seed(0)
    m = small_model().float().eval()
    for mod in m.modules():
        if hasattr(mod, "conv"):
            mod.conv.weight.normal_(std=0.2)
    m.skip_weights.fill_(0.25)
    m.x0_lambdas.fill_(0.2)
    for p in [*m.lexical.parameters(), *m.copy_head.parameters()]:
        p.normal_(std=0.1)
    m.copy_head.gate.bias.fill_(1.0)
    m.copy_head.match_bonus.add_(2.0)

    ids = torch.tensor([[8, 9, 3, 5, 6, 3, 5, 7, 3, 5, 6, 3], [4, 3, 4, 2, 5, 2, 5, 3, 4, 2, 5, 1]])
    valid = torch.arange(ids.size(1)) >= torch.tensor([[2], [4]])
    for mask in (None, valid.long()):
        ref = m(ids, attention_mask=mask).logits
        assert torch.isfinite(ref).all()
        torch.testing.assert_close(torch.logsumexp(ref, dim=-1), torch.zeros_like(ids, dtype=ref.dtype), rtol=0, atol=1e-5)
        for cut in (1, 5, 7, 10, 11):
            other = ids.clone()
            other[:, cut:] += 100
            changed = m(other, attention_mask=mask).logits
            assert torch.equal(ref[:, :cut], changed[:, :cut]), f"Fuga antes de {cut}"
    padded = m(ids.masked_fill(~valid, 99), attention_mask=valid).logits
    assert torch.equal(ref[valid], padded[valid])
    for row, keep, output in zip(ids, valid, padded):
        compact = m(row[keep][None]).logits
        torch.testing.assert_close(output[keep], compact[0], rtol=1e-5, atol=1e-5)
    assert torch.isfinite(m(ids[:, :1], attention_mask=valid[:, :1]).logits).all()


def test_training():
    m = small_model()
    muon, adam = build_optimizers(m, 0.002, 0.0015, 0.05, lr_lexical=0.012, lr_embed=0.0045)
    groups = {id(p): g for opt in (muon, adam) for g in opt.param_groups for p in g["params"]}
    assert len(groups) == sum(len(g["params"]) for opt in (muon, adam) for g in opt.param_groups)
    for name, p in m.named_parameters():
        group = groups[id(p)]
        assert group["base_lr"] == group["lr"]
        if p.ndim != 2 or name.startswith(
            ("embed_tokens.", "lm_head.", "lexical.bigram.", "lexical.trigram.", "copy_head.gate.")
        ):
            assert group["weight_decay"] == 0
        else:
            assert group["weight_decay"] == 0.05
        if p.ndim == 2 and name.startswith("layers.") and not name.endswith(".attn_gate.weight"):
            assert group["chunks"] == (2 if name.endswith((".kv_proj.weight", ".gate_up.weight")) else 1)
        else:
            assert "chunks" not in group
    assert groups[id(m.lexical.bigram.weight)]["lr"] == 0.012
    assert groups[id(m.lexical.trigram.weight)]["lr"] == 0.012
    assert groups[id(m.embed_tokens.weight)]["lr"] == 0.0045
    assert groups[id(m.lm_head.weight)]["lr"] == 0.0015

    ids = torch.tensor([[7, 8, 9, 10, 7, 8, 9, 10, 7]])
    out = m(ids, labels=ids)
    loss = out.loss
    ce = F.cross_entropy(out.logits[:, :-1].reshape(-1, out.logits.size(-1)), ids[:, 1:].reshape(-1))
    torch.testing.assert_close(loss, ce, rtol=1e-5, atol=1e-5)
    assert torch.isfinite(loss)
    loss.backward()
    for p in [*m.lexical.parameters(), *m.copy_head.parameters(), m.embed_tokens.weight, m.lm_head.weight]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    muon.step()
    adam.step()
    assert all(p.isfinite().all() for p in m.parameters())


def test_loss_modes():
    ids = torch.tensor([[0, 7, 8, 7, 8, 9]])
    labels = ids.masked_fill(ids == 7, -100)
    for use_copy in (True, False):
        m = small_model(use_copy)
        assert (m.copy_head is not None) == use_copy
        out = m(ids, labels=labels)
        logits = m(ids[:, :-1]).logits.flatten(0, 1)
        targets = labels[:, 1:].flatten()
        torch.testing.assert_close(out.loss, F.nll_loss(logits, targets))
        torch.testing.assert_close(out.loss, F.cross_entropy(logits, targets))
        out.loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())

    for dtype in (torch.float16, torch.bfloat16):
        head = small_model().copy_head.to(dtype)
        logits = torch.zeros(1, 6, 16, dtype=dtype)
        logits[..., -1] = -1000
        scores = head(torch.zeros(1, 6, 64, dtype=dtype), ids, logits.requires_grad_(), has_padding=False)
        assert scores.dtype == torch.float32 and scores.isfinite().all()
        torch.testing.assert_close(scores[..., -1], torch.full((1, 6), math.log(1e-20)))
        scores.sum().backward()
        assert logits.grad.isfinite().all()


@torch.no_grad()
def test_hf_roundtrip():
    m = small_model().eval()
    m.copy_head.gate.bias.fill_(1.0)
    m.copy_head.match_bonus.add_(0.5)
    ids = torch.tensor([[0, 7, 8, 9, 7, 8, 9, 10]])
    mask = ids.ne(0)
    ref = m(ids, attention_mask=mask).logits
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ck"
        save_hf_checkpoint(m, path)
        loaded = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True).eval()
        assert loaded.config.model_type == "cinza"
        assert loaded.config.num_key_value_heads == 2
        assert not loaded.config.tie_word_embeddings
        assert loaded.lm_head.weight is not loaded.embed_tokens.weight
        torch.testing.assert_close(loaded.state_dict(), m.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(loaded(ids, attention_mask=mask).logits, ref, rtol=0, atol=1e-5)


if __name__ == "__main__":
    test_params_and_flops()
    test_copy()
    test_lexical_edges()
    test_strict_causality()
    test_training()
    test_loss_modes()
    test_hf_roundtrip()
    print("ALL TESTS PASSED")
