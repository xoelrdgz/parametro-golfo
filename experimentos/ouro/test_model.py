"""Pruebas CPU de Ouro v3 con el tokenizador oficial, sin datos ni red."""
import io
import json
import math
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

import train
import modeling_ouro
from modeling_ouro import (
    OuroConfig,
    OuroForCausalLM,
    SplineKAN,
    _TargetLogProbFn,
    build_flex_block_masks,
    document_positions,
    document_positions_and_ids,
)
from train import (
    CTX,
    MAX_FLOPS_BUDGET,
    MAX_UNIQUE_ROWS,
    OURO_TOKENS,
    TOK_FILE,
    LazyRowAdam,
    LexicalStager,
    SimpleMuon,
    _StepProfiler,
    _clip_grad_norm_fast,
    _ns5_core,
    _slice_cyclic,
    _zeropower_newtonschulz5,
    build_optimizers,
    compute_phase_row_weights,
    dropout_schedule_scale,
    load_token_byte_lengths,
    reweight_ramp,
    router_aux_multiplier,
    router_bias_gamma,
    save_hf_checkpoint,
    training_budget,
    update_expert_biases,
    wsd_factor,
)


def small_model(use_copy=True, lexical_dropout=0.0, resid_dropout=0.0, sliding_window=None, global_attn_stride=2):
    return OuroForCausalLM(OuroConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        shared_intermediate_size=32, moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
        sliding_window=sliding_window, global_attn_stride=global_attn_stride,
        lexical_buckets=128, lexical_dim=8, lexical_dropout=lexical_dropout,
        copy_dim=16, max_position_embeddings=32, resid_dropout=resid_dropout, use_copy=use_copy,
    ))


def test_params_and_flops():
    with torch.device("meta"):
        m = OuroForCausalLM(OuroConfig())
    total, active, terms = training_budget(m)
    cost = sum(math.ceil(v * OURO_TOKENS) for v in terms.values())
    print(f"{total=:,} {active=:,} FLOPs={cost:,}")
    assert (total, active) == (446091555, 54976851)
    assert cost == 291519900724028400 <= MAX_FLOPS_BUDGET
    assert sum(terms.values()) * 750_080_000 == 316353077452371560 > 300_000_000_000_000_000
    assert [i for i in range(18) if m.config.is_global_layer(i)] == [2, 5, 8, 11, 14, 17]
    # Bloques por capa sin EOS: triángulo de 8 bloques, o diagonal y subdiagonal.
    assert terms["flops_sdpa"] * CTX == 18 * (6 * 36 + 12 * 15) * 128**2 * 512
    assert (terms["flops_delta"] - 12 * 512) * CTX == (18 * 32 + 24) * 1024**2
    dense = training_budget(m, flex_attn=False)[2]
    assert dense["flops_sdpa"] * CTX == 18 * 18 * 1024**2 * 512
    assert sum(dense.values()) * OURO_TOKENS > MAX_FLOPS_BUDGET
    assert m.lm_head.weight.shape == (16384, 512)
    assert m.layers[0].moe.w_up.shape == (48, 512, 288)
    assert m.layers[0].moe.shared_up.out_features == 640
    assert m.layers[0].moe.top_k == 4
    assert m.layers[0].kv_proj.out_features == 256
    assert m.layers[0].ple is None and all(l.ple.embedding_dim == 48 for l in m.layers[1:])
    steps = OURO_TOKENS // (64 * CTX)
    assert steps == 10800 and steps * 64 - MAX_UNIQUE_ROWS == 191200
    assert [round(f * steps) for f in train.CHECKPOINTS] == [1080, 2700, 5400, 8100, 10800]
    with patch("sys.argv", ["train", "--salida", "unused"]):
        args = train.parse_args()
    assert (args.lr_muon, args.lr_muon_moe, args.lr_embed, args.lr_lexical, args.lr_adam, args.wd) == (
        0.016, 0.014, 0.01, 0.0085, 0.002, 0.02)
    assert (args.ema_decay, args.ema_every, args.decay_frac, args.lr_floor) == (0.9975, 8, 0.4, 0.005)
    assert (args.microbatch, args.top_k, args.moe_dim, args.shared_dim, args.sliding_window, args.global_attn_stride) == (
        8, 4, 288, 640, 128, 3)


def test_spline():
    act = SplineKAN(5)
    x = torch.linspace(-2, 2, 35).view(7, 5).requires_grad_()
    y = act(x)
    assert act.knots.shape == act.weights.shape == (7, 5)
    ref = F.silu(x) + sum(w * (x - k).relu().square() for k, w in zip(act.knots, act.weights))
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(y, F.silu(x), atol=0.005, rtol=0.001)
    inputs = (x, act.knots, act.weights)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), inputs), torch.autograd.grad(ref.sum(), inputs))
    torch.manual_seed(42)
    with torch.no_grad():
        act.weights.normal_()
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        x = torch.randn(124, 5, dtype=dtype).requires_grad_()
        xf = x.float()
        ref = F.silu(xf)
        for k, w in zip(act.knots, act.weights):
            ref = ref + w * (xf - k).relu().square()
        grad = torch.randn_like(x)
        args = (x, act.knots, act.weights)
        torch.testing.assert_close(torch.autograd.grad(act(x), args, grad),
                                   torch.autograd.grad(ref.to(dtype), args, grad), rtol=0, atol=0)


def test_morphology():
    m = small_model()
    train.init_morphology(m)
    canonical, grams = m.morph.canon_id, m.morph.morph_ngrams
    assert canonical.unique().numel() == 12507
    for group in ([469, 760, 1231, 3337, 5095, 5787, 11196, 14368], [7269, 12934]):
        assert canonical[group].unique().numel() == 1
        assert torch.equal(grams[group], grams[group[0]].expand(len(group), -1))
    assert grams[7269, :4].ne(0).all() and grams[7269, 4:].count_nonzero() == 6
    ids = torch.tensor([[7269, 1504, 469, 760], [12934, 5020, 1231, 3337]])
    indices = m.lexical_in.compute_hash_indices(ids, canonical[ids], grams[ids])
    assert not torch.equal(indices[0][0], indices[0][1])
    for idx in indices[2:7]:
        torch.testing.assert_close(idx[0], idx[1])
    m(ids, next_token_ids=ids.flip(1)).loss.backward()
    for p in (m.morph.table.weight, m.layers[1].ple.weight, m.layers[1].ple_gate, m.delta.out.weight, m.logit_calib):
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0


@torch.no_grad()
def test_documents_and_batch():
    torch.manual_seed(130)
    m = small_model().eval()
    train.init_morphology(m)
    for layer in m.layers:
        layer.canon_attn.conv.weight.normal_(std=0.15)
        layer.canon_mlp.conv.weight.normal_(std=0.15)
    ids = torch.tensor([[1, 7269, 1504, 1, 7269, 1504, 7269, 1, 9],
                        [1, 1, 3, 5, 1, 1, 1, 2, 3]])
    assert document_positions(ids, 1).tolist() == [[0, 1, 2, 3, 0, 1, 2, 3, 0], [0, 1, 0, 1, 2, 0, 0, 0, 1]]
    out = m(ids).logits
    for i, row in enumerate(ids):
        torch.testing.assert_close(out[i], m(row[None]).logits[0], atol=2e-5, rtol=1e-5)
    changed = ids.clone()
    changed[0, :3] = torch.tensor([5, 2, 5])
    changed[1] = 77
    torch.testing.assert_close(out[0, 4:], m(changed).logits[0, 4:])
    torch.testing.assert_close(out[0, 4:], m(ids[:1, 4:]).logits[0])
    # lm-eval: el prefijo 1 cuenta como contexto real incluso con padding izquierdo.
    padded = F.pad(ids, (3, 0), value=1)
    mask = torch.arange(padded.size(1)).expand_as(padded) >= 3
    torch.testing.assert_close(out, m(padded, attention_mask=mask).logits[:, 3:])
    assert not torch.allclose(out[0, 1], m(ids[:1, 1:2]).logits[0, 0])


def test_copy():
    m = small_model().eval()
    train.init_morphology(m)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 9, 2, 3, 4, 5, 6, 7, 9, 2, 3, 4, 5, 6, 7]])
    targets = torch.full_like(ids, 9)
    out = m(ids).logits
    torch.testing.assert_close(out.logsumexp(-1), torch.zeros_like(ids).float(), atol=2e-6, rtol=0)
    fast = m(ids, next_token_ids=targets)
    torch.testing.assert_close(fast.loss, -out[..., 9].mean())
    grad = torch.autograd.grad(fast.loss, m.copy_head.discount)[0]
    assert grad.isfinite().all() and grad.ne(0).all()
    # Dos ocurrencias de la misma continuación: (2 - D) / 2 con D=0,5.
    head = m.copy_head
    with torch.no_grad():
        head.gate.context.bias.fill_(-100)
        head.gate.context.bias[1 + head.heads + 5] = 100
        x = torch.zeros(1, ids.size(1), 64)
        allowed = torch.ones(1, ids.size(1), ids.size(1), dtype=torch.bool).tril(-1)
        logp = torch.full((1, ids.size(1), 16), -math.log(16))
        mixed = head(x, x, ids, ids, allowed, logp, logp[..., 0])
        expected = 0.9999 * 0.75
        torch.testing.assert_close(mixed[0, -1, 9].exp(), torch.tensor(expected + (1 - expected) / 16))
        # La inducción desde j puede apuntar al token observado j+1, nunca al objetivo.
        head.gate.context.bias.fill_(-100)
        head.gate.context.bias[head.heads] = 100
        mixed = head(x, x, ids, ids, allowed, logp, logp[..., 0])
        assert mixed[0, 1, 2] > mixed[0, 1, 1]
        torch.testing.assert_close(mixed[:, 0], logp[:, 0])


def test_canon_equivalence():
    torch.manual_seed(3)
    canon = small_model().layers[0].canon_attn
    assert canon.k == 8
    with torch.no_grad():
        canon.conv.weight.normal_(std=0.25)
    for length in (1, 5, 13):
        x = torch.randn(2, length, 64, requires_grad=True)
        mask = (torch.arange(length) < (2 if length > 2 else 0)).view(1, length, 1).expand(2, length, 1)
        out = canon(x, padding_mask=mask)
        x_ref = x.masked_fill(mask, 0)
        x_ref_p = F.pad(x_ref, (0, 0, canon.k - 1, 0))
        ref = F.conv1d(x_ref_p.transpose(1, 2), canon.conv.weight, groups=canon.conv.groups).transpose(1, 2)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        grad = torch.randn_like(out)
        g_out = torch.autograd.grad(out, (x, canon.conv.weight), grad)
        g_ref = torch.autograd.grad(ref, (x, canon.conv.weight), grad)
        torch.testing.assert_close(g_out, g_ref, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_moe_routing_and_balancing():
    torch.manual_seed(7)
    m = small_model().eval()
    ids = torch.randint(0, 100, (2, 16))
    out = m(ids, output_router_stats=True)
    assert out.aux_loss is not None and torch.isfinite(out.aux_loss)
    assert out.expert_counts is not None and out.expert_counts.shape == (4, 8)
    assert (out.expert_counts.sum(dim=-1) == 2 * 16 * 2).all()

    mask = torch.arange(16) >= 5
    padded = m(ids, attention_mask=mask.expand_as(ids), labels=ids, output_router_stats=True)
    compact = m(ids[:, 5:], labels=ids[:, 5:], output_router_stats=True)
    for field in ("expert_counts", "aux_loss", "loss"):
        torch.testing.assert_close(getattr(padded, field), getattr(compact, field))
    empty = m(ids, attention_mask=torch.zeros_like(ids), labels=ids, output_router_stats=True)
    assert not empty.expert_counts.any() and empty.aux_loss == empty.loss == 0

    skewed = torch.zeros((4, 8), dtype=torch.int64)
    skewed[:, 0] = 64
    update_expert_biases(m, skewed, gamma=0.1)
    for layer in m.layers:
        bias = layer.moe.expert_bias
        assert bias[0].item() < 0.0
        assert (bias[1:] > 0.0).all()
        assert abs(bias.mean().item()) < 1e-5

    before = m.layers[0].moe.expert_bias.clone()
    update_expert_biases(m, empty.expert_counts, gamma=0.1)
    assert torch.equal(before, m.layers[0].moe.expert_bias)
    assert not m.layers[0].moe.expert_bias.requires_grad
    assert "layers.0.moe.expert_bias" in m.state_dict()

    moe = m.layers[0].moe
    x = torch.randn(2, 10, 64)
    out_vec, _, _ = moe(x)
    x_flat = x.reshape(-1, 64)
    scores = torch.sigmoid(F.linear(x_flat.float(), moe.router.weight.float()))
    topk_idx = torch.topk(scores + moe.expert_bias.float(), moe.top_k, dim=-1).indices
    topk_w = scores.gather(-1, topk_idx)
    topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)
    ref = torch.zeros_like(x_flat)
    for i in range(x_flat.size(0)):
        for j in range(moe.top_k):
            e = int(topk_idx[i, j].item())
            h = x_flat[i : i + 1] @ moe.w_up[e]
            ref[i] += topk_w[i, j] * (moe.act(h) @ moe.w_down[e]).squeeze(0)
    ref = ref * moe.routed_scale
    sg = moe.shared_up(x_flat)
    ref = ref + moe.shared_down(moe.shared_act(sg)) * torch.sigmoid(moe.shared_gate(x_flat))
    torch.testing.assert_close(out_vec, ref.view_as(x), rtol=1e-5, atol=1e-5)


def test_dispatch_gradients():
    torch.manual_seed(19)
    moe = small_model().layers[0].moe
    moe.expert_bias[:2] = 2.0
    for length in (11, 128):
        x = torch.randn(1, length, 64, requires_grad=True)
        actual, _, counts = moe(x, return_stats=True)
        assert counts.tolist() == [length, length] + [0] * 6
        scores = moe.router(x)[..., :2].sigmoid()
        weights = scores / (scores.sum(-1, keepdim=True) + 1e-6)
        ref = moe.shared_down(moe.shared_act(moe.shared_up(x))) * moe.shared_gate(x).sigmoid()
        for e in range(2):
            h = moe.act(x @ moe.w_up[e])
            ref = ref + weights[..., e : e + 1] * (h @ moe.w_down[e]) * moe.routed_scale
        torch.testing.assert_close(actual, ref)
        inputs = (x, moe.w_up, moe.w_down, moe.router.weight)
        grad = torch.randn_like(ref)
        grads = torch.autograd.grad(actual, inputs, grad)
        torch.testing.assert_close(grads, torch.autograd.grad(ref, inputs, grad), atol=1e-6, rtol=1e-4)
        assert not grads[1][2:].any() and not grads[2][2:].any()


def test_muon_experts():
    torch.manual_seed(12)
    for shape in [(8, 16), (16, 8), (3, 8, 16), (3, 16, 8)]:
        p = torch.nn.Parameter(torch.randn(shape))
        opt = SimpleMuon([p], weight_decay=0)
        expert = p.ndim == 3
        axis = -2 if expert else -1
        rows, cols = shape[-2:]
        scale = max(1.0, math.sqrt(cols / rows if expert else rows / cols))
        v = None
        buf = torch.zeros_like(p)
        for step in range(2):
            p.grad = torch.randn_like(p)
            old = p.detach().clone()
            buf = 0.95 * buf + p.grad
            orth = _zeropower_newtonschulz5(p.grad + 0.95 * buf, steps=3 if expert else 5)
            cur = orth.square().mean(axis, keepdim=True)
            v = cur if v is None else 0.95 * v + 0.05 * cur
            expected = orth * v.clamp_min(1e-10).pow(-0.25)
            expected *= orth.norm(dim=(-2, -1), keepdim=True) / expected.norm(dim=(-2, -1), keepdim=True)
            opt.step()
            torch.testing.assert_close(p, old - 0.016 * scale * expected)
        if expert:
            state = (p, opt.state[p]["buf"], opt.state[p]["v_row"])
            before = [x[1].detach().clone() for x in state]
            opt.step(expert_counts=torch.tensor([[1, 0, 1]]))
            for x, saved in zip(state, before):
                assert torch.equal(x[1].view(torch.int32), saved.view(torch.int32))


def test_lazy_row_adam():
    torch.manual_seed(23)
    p = torch.nn.Parameter(torch.randn(10, 4))
    p.detach()[7].fill_(-0.0)
    before = p.detach().clone()
    opt = LazyRowAdam([p], lr=0.05, betas=(0.85, 0.99), eps=1e-8, row_chunk=3)

    # Paso 1: solo filas 1 y 4 tienen gradiente.
    g1 = torch.zeros_like(p)
    g1[1] = torch.tensor([1.0, -2.0, 0.5, 0.25])
    g1[4] = torch.tensor([-0.5, 0.5, -1.0, 2.0])
    p.grad = g1.clone()
    opt.step()

    # Fila 7 (y demás filas sin gradiente) intactas bit a bit, incluyendo signo de -0.0 y hit_count == 0.
    assert torch.equal(p[7].view(torch.int32), before[7].view(torch.int32))
    assert opt.state[p]["hit_count"].tolist() == [0, 1, 0, 0, 1, 0, 0, 0, 0, 0]

    # Paso 2: solo fila 1 vuelve a aparecer; fila 4 ausente NO debe sufrir deriva fantasma.
    row4_after_s1 = p[4].detach().clone()
    m4_after_s1 = opt.state[p]["exp_avg"][4].clone()
    v4_after_s1 = opt.state[p]["exp_avg_sq"][4].clone()
    g2 = torch.zeros_like(p)
    g2[1] = torch.tensor([0.2, 0.4, -0.6, 0.8])
    p.grad = g2.clone()
    opt.step()

    assert torch.equal(p[4], row4_after_s1)
    assert torch.equal(opt.state[p]["exp_avg"][4], m4_after_s1)
    assert torch.equal(opt.state[p]["exp_avg_sq"][4], v4_after_s1)
    assert opt.state[p]["hit_count"][1].item() == 2 and opt.state[p]["hit_count"][4].item() == 1

    # Verificar equivalencia exacta con Adam sobre la fila 1 (que tuvo 2 pasos reales).
    b1, b2, lr, eps = 0.85, 0.99, 0.05, 1e-8
    ref_w = before[1].clone()
    m = torch.zeros_like(ref_w)
    v = torch.zeros_like(ref_w)
    for t_step, g in ((1, g1[1]), (2, g2[1])):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g.square()
        ref_w = ref_w - (lr / (1 - b1**t_step)) * m / ((v / (1 - b2**t_step)).sqrt() + eps)
    torch.testing.assert_close(p[1], ref_w, rtol=1e-5, atol=1e-6)

    # El contador supera la precisión entera de FP32 y debe sobrevivir a load_state_dict.
    opt.state[p]["hit_count"][9] = 2**24 + 1
    saved = io.BytesIO()
    torch.save(opt.state_dict(), saved)
    saved.seek(0)
    opt2 = LazyRowAdam([p], lr=0.05, betas=(0.85, 0.99))
    opt2.load_state_dict(torch.load(saved, weights_only=True))
    assert opt2.state[p]["hit_count"].dtype == torch.int32
    torch.testing.assert_close(opt2.state[p], opt.state[p], rtol=0, atol=0)
    opt2.step(active_rows={p: torch.tensor([1, 7])})
    assert torch.signbit(p[7]).all() and opt2.state[p]["hit_count"][7] == 0
    assert opt2.state[p]["hit_count"][1] == 3 and torch.equal(p[4], row4_after_s1)


def test_lazy_amp():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compile_lazy = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    p = torch.nn.Parameter(torch.zeros(5, 4, device=device))
    opt = LazyRowAdam([p], row_chunk=3, compile_kernel=compile_lazy)
    scaler = torch.amp.GradScaler(device.type, init_scale=8.0)
    for step in (0, 1, 2, 999):
        opt.zero_grad(set_to_none=True)
        lr = 0.01 * wsd_factor(step, 1000)
        opt.param_groups[0]["lr"] = lr
        factor = {1: float("inf"), 2: float("nan")}.get(step, 1.0)
        scaler.scale(p[0].sum() * factor).backward()
        scaler.unscale_(opt)
        norm = _clip_grad_norm_fast([p], max_norm=2.0, error_if_nonfinite=False)
        if torch.isfinite(norm):
            scaler.step(opt, active_rows={p: torch.tensor([0], device=device)})
        scaler.update()
        hits = 1 if step != 999 else 2
        assert opt.state[p]["hit_count"].tolist() == [hits, 0, 0, 0, 0]
        assert not p[1:].any()
        torch.testing.assert_close(p[0], torch.full_like(p[0], -0.0005 - (hits - 1) * 0.00005), atol=1e-8, rtol=1e-5)
    assert scaler.get_scale() == 2.0


def test_wsd_schedule():
    total = 1000
    assert math.isclose(wsd_factor(0, total), 1 / 20, rel_tol=1e-6)
    assert math.isclose(wsd_factor(19, total), 1.0, rel_tol=1e-6)
    assert math.isclose(wsd_factor(599, total), 1.0, rel_tol=1e-6)
    assert math.isclose(wsd_factor(600, total, schedule="inv_sqrt"), 1.0, rel_tol=1e-6)
    assert math.isclose(wsd_factor(999, total, schedule="inv_sqrt"), 0.005, rel_tol=1e-6)
    mid_inv = wsd_factor(800, total, schedule="inv_sqrt")
    mid_cos = wsd_factor(800, total, schedule="cosine")
    assert 0.25 < mid_inv < 0.35 and 0.45 < mid_cos < 0.55
    assert math.isclose(wsd_factor(999, total, schedule="cosine"), 0.005, rel_tol=1e-6)


@torch.no_grad()
def test_strict_causality():
    torch.manual_seed(0)
    m = small_model(lexical_dropout=0.1, resid_dropout=0.03).float().eval()
    for mod in m.modules():
        if hasattr(mod, "conv"):
            mod.conv.weight.normal_(std=0.2)
    m.skip_weights.normal_(std=0.25)
    m.x0_lambdas.normal_(std=0.2)
    for p in [*m.lexical_in.parameters(), *m.copy_head.parameters()]:
        p.normal_(std=0.1)
    ids = torch.tensor([[8, 9, 3, 5, 6, 3, 5, 7, 3, 5, 6, 3], [4, 3, 4, 2, 5, 2, 5, 3, 4, 2, 5, 1]])
    valid = torch.arange(ids.size(1)) >= torch.tensor([[2], [4]])
    for mask in (None, valid.long()):
        ref = m(ids, attention_mask=mask).logits
        assert torch.isfinite(ref).all()
        torch.testing.assert_close(
            torch.logsumexp(ref, dim=-1), torch.zeros_like(ids, dtype=ref.dtype), rtol=0, atol=1e-5
        )
        for cut in (1, 5, 7, 10, 11):
            other = ids.clone()
            other[:, cut:] += 100
            changed = m(other, attention_mask=mask).logits
            torch.testing.assert_close(ref[:, :cut], changed[:, :cut], rtol=1e-5, atol=1e-5)
    padded = m(ids.masked_fill(~valid, 99), attention_mask=valid).logits
    torch.testing.assert_close(ref[valid], padded[valid], rtol=1e-5, atol=1e-5)
    for row, keep, output in zip(ids, valid, padded):
        compact = m(row[keep][None]).logits
        torch.testing.assert_close(output[keep], compact[0], rtol=1e-5, atol=1e-5)
    assert torch.isfinite(m(ids[:, :1], attention_mask=valid[:, :1]).logits).all()


def test_training():
    m = small_model()
    muon, adam, lazy = build_optimizers(m, 0.016, 0.002, 0.02)
    groups = [(p, opt, g) for opt in (muon, adam, lazy) for g in opt.param_groups for p in g["params"]]
    assert len(groups) == len(set(m.parameters())) == len({p for p, _, _ in groups})
    lookup = {p: (opt, g["lr"]) for p, opt, g in groups}
    moe = m.layers[0].moe
    assert lookup[moe.w_up] == lookup[moe.w_down] == (muon, 0.014)
    assert lookup[moe.shared_up.weight] == (muon, 0.016)
    assert lookup[moe.act.knots] == (adam, 0.002)
    assert lookup[m.lexical_in.tables[0].weight] == (lazy, 0.0085)
    assert lookup[m.layers[1].ple.weight] == (lazy, 0.01)
    ids = torch.randint(0, 500, (2, 12))
    out = m(ids, next_token_ids=ids, output_router_stats=True)
    (out.loss + out.aux_loss).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    muon.step(expert_counts=out.expert_counts)
    adam.step()
    lazy.step()
    assert all(p.isfinite().all() for p in m.parameters())


def test_loss_modes():
    ids = torch.tensor([[0, 7, 8, 7, 8, 9]])
    labels = ids.masked_fill(ids == 7, -100)
    for use_copy in (True, False):
        m = small_model(use_copy=use_copy)
        assert (m.copy_head is not None) == use_copy
        out = m(ids, labels=labels)
        logits = m(ids[:, :-1]).logits.flatten(0, 1)
        targets = labels[:, 1:].flatten()
        torch.testing.assert_close(out.loss, F.nll_loss(logits, targets))
        torch.testing.assert_close(out.loss, F.cross_entropy(logits, targets))
        fast = m(ids[:, :-1], next_token_ids=labels[:, 1:])
        torch.testing.assert_close(fast.loss, out.loss)
        out.loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())

def test_copy_autocast():
    m = small_model().eval()
    ids = torch.tensor([[1, 2, 3, 2, 3, 1, 2, 3]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(ids).logits
        fast = m(ids, next_token_ids=ids)
    assert out.dtype == fast.loss.dtype == torch.float32
    torch.testing.assert_close(fast.loss, -out.gather(-1, ids[..., None]).mean())
    fast.loss.backward()
    assert all(p.grad.isfinite().all() for p in m.parameters())


def test_low_precision_xsa():
    torch.manual_seed(42)
    ids = torch.tensor([[1, 1, 1, 2, 1], [0, 1, 2, 1, 1]])
    for dtype in (torch.float16, torch.bfloat16):
        model = small_model().to(dtype).eval()
        with torch.no_grad():
            model.layers[0].kv_proj.weight[32:].zero_()
            model.layers[1].kv_proj.weight[32:].fill_(4000)
        loss = model(ids, attention_mask=ids.ne(0), next_token_ids=ids).loss
        loss.backward()
        assert loss.isfinite() and all(p.grad.isfinite().all() for p in model.parameters())


def test_target_loss():
    torch.manual_seed(41)
    rows = torch.tensor([[2, 3, 4, 5, 6, 2, 3, 4, 5, 6], [1, 2, 3, 2, 3, 2, 3, 2, 3, 2]])
    ids, targets = rows[:, :-1], rows[:, 1:]
    weights = torch.tensor([1.125, 0.875])
    for use_copy in (True, False):
        m = small_model(use_copy=use_copy)
        full = m(ids)
        assert full[0] is full.logits and list(full.keys()) == ["logits"]
        ref = -(full.logits.gather(-1, targets[..., None]).squeeze(-1).mean(1) * weights).mean()
        fast = m(ids, next_token_ids=targets, row_weights=weights, output_router_stats=True)
        assert fast.logits is None and fast.expert_counts.shape == (4, 8)
        torch.testing.assert_close(fast.loss, ref)
        params = tuple(m.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(fast.loss, params), torch.autograd.grad(ref, params), atol=2e-6, rtol=1e-4
        )
        graphs = []

        def backend(graph, inputs):
            graphs.append(graph)
            return graph.forward

        compiled = torch.compile(m, backend=backend)
        out = compiled(ids, next_token_ids=targets, row_weights=weights, output_router_stats=True)
        torch.testing.assert_close(out.loss, ref)
        torch.testing.assert_close(out.expert_counts, fast.expert_counts)
        (out.loss + out.aux_loss).backward()
        n_graphs = len(graphs)
        late = compiled(ids, next_token_ids=targets, row_weights=weights.flip(0), output_router_stats=True)
        assert n_graphs > 0 and len(graphs) == n_graphs and late.loss.isfinite()
        torch.compiler.reset()

        padded = rows.clone()
        padded[0, :4] = -1
        padded[1, :1] = -1
        mask = padded.ge(0)
        ref = m(padded, attention_mask=mask, labels=padded).loss
        fast = m(padded[:, :-1], attention_mask=mask[:, :-1], next_token_ids=padded[:, 1:]).loss
        torch.testing.assert_close(fast, ref)
        torch.testing.assert_close(
            torch.autograd.grad(fast, params), torch.autograd.grad(ref, params), atol=2e-6, rtol=1e-4
        )
        empty = torch.zeros_like(mask[:, :-1])
        assert m(padded[:, :-1], attention_mask=empty, next_token_ids=padded[:, 1:]).loss == 0


def test_copy_delta_boundaries():
    torch.manual_seed(78)
    m = small_model(sliding_window=4).eval()
    with torch.no_grad():
        m.copy_head.gate.context.weight.normal_(std=0.1)
        m.copy_head.gate.stats.weight.fill_(0.3)
    for ids in (torch.tensor([[1], [3], [-1]]),
                torch.tensor([[-1, -1, 1, 2, 2, 2, 2, 1, 1, 1, 3, 1],
                              [1, 1, 1, 4, 5, 4, 5, 4, 5, 4, 5, 1]])):
        valid = ids >= 0
        targets = ids.roll(-1, 1).clamp_min(0)
        ref = m(ids, attention_mask=valid).logits
        loss = -ref.gather(-1, targets[..., None]).squeeze(-1)[valid].mean()
        fast = m(ids, attention_mask=valid, next_token_ids=targets).loss
        torch.testing.assert_close(fast, loss)
        params = tuple(m.parameters())
        grads = torch.autograd.grad(fast, params)
        assert ref.isfinite().all() and all(g.isfinite().all() for g in grads)
        torch.testing.assert_close(grads, torch.autograd.grad(loss, params), atol=2e-6, rtol=1e-4)


def test_compiled_masks():
    flex, create = modeling_ouro._get_flex_attention_fns()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    builder = torch.compile(create, backend=backend, fullgraph=True)
    pos = torch.arange(CTX)
    dist = pos[:, None] - pos
    ids = torch.full((2, CTX), 7)
    ids[:, 0] = 1
    with patch.object(modeling_ouro, "_compiled_mask_builder", return_value=builder):
        for i in range(3):
            ids[0, 127 + i:129 + i] = 1
            g, s = build_flex_block_masks(ids, 1, 128, compile_mask=True)
            same = (dist >= 0) & (dist <= document_positions(ids, 1)[..., None])
            for bm, mask in ((g, same), (s, same & (dist < 128))):
                assert torch.equal(bm.mask_mod(torch.arange(2)[:, None, None], 0, pos[:, None], pos), mask)
                blocks = F.pad(mask, (0, 24, 0, 24)).view(2, 8, 128, 8, 128).any((2, 4))
                assert torch.equal(bm.to_dense()[:, 0].bool(), blocks)
            if i == 0:
                n_graphs = len(graphs)
            assert n_graphs > 0 and len(graphs) == n_graphs
    # GQA real 8:2 y último bloque parcial. El backward de Flex solo se prueba en el sondeo CUDA.
    ids = ids[:1, :139]
    q, k, v = [torch.randn(1, h, 139, 64) for h in (8, 2, 2)]
    for bm in build_flex_block_masks(ids, 1, 128):
        mask = bm.mask_mod(0, 0, pos[:139, None], pos[:139])
        actual = flex(q, k, v, block_mask=bm, enable_gqa=True)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-5)
    torch.compiler.reset()


@torch.no_grad()
def test_flex_attention_and_swa():
    torch.manual_seed(131)
    m = small_model(sliding_window=4, global_attn_stride=2).eval()
    train.init_morphology(m)
    assert [l.is_global for l in m.layers] == [False, True, False, True]
    assert [l.sliding_window for l in m.layers] == [4, None, 4, None]

    ids = torch.tensor([
        [1, 7269, 1504, 1, 7269, 1504, 7269, 1, 9, 12, 15, 18, 21, 24, 27, 30],
        [1, 1, 3, 5, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    ])
    pos, doc_id = document_positions_and_ids(ids, 1)
    assert torch.equal(pos, document_positions(ids, 1))
    # Verifica equivalencia exacta entre BlockMask FlexAttention (global + SWA + <eos>) y SDPA enmascarada.
    ref = m(ids).logits
    bms = build_flex_block_masks(ids, 1, m.config.sliding_window, compile_mask=False, block_size=8)
    out_flex = m(ids, block_masks=bms).logits
    torch.testing.assert_close(out_flex, ref, atol=2e-5, rtol=1e-5)

    # Verifica que con SWA-4 una capa local no atiende más allá de distancia 3 (sin Canon ni Copy ni Delta).
    m_swa1 = OuroForCausalLM(OuroConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        shared_intermediate_size=16, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2,
        sliding_window=4, global_attn_stride=2, lexical_buckets=64, lexical_dim=8, copy_dim=8,
        max_position_embeddings=32, use_canon=False, use_vres=False, use_unet_skip=False,
        use_x0_res=False, use_copy=False,
    )).eval()
    m_swa1.delta.out.weight.zero_()
    m_swa1.lexical_in.proj.weight.zero_()
    seq = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
    seq_mod = seq.clone()
    seq_mod[0, 0] = 99
    # En capa 0 (SWA-4), el token 5 solo ve [2..5], así que cambiar el token 0 no debe cambiar h0[:, 5].
    x_a = m_swa1.embed_tokens(seq)
    x_b = m_swa1.embed_tokens(seq_mod)
    p0 = document_positions(seq, 1)
    d0 = torch.arange(8)[:, None] - torch.arange(8)
    swa_m = ((d0 >= 0) & (d0 < 4))[None, None]
    cos, sin = m_swa1.rope_cos[p0][:, None], m_swa1.rope_sin[p0][:, None]
    h_a, *_ = m_swa1.layers[0](x_a, cos, sin, None, ids_safe=seq, attn_mask=swa_m, positions=p0)
    h_b, *_ = m_swa1.layers[0](x_b, cos, sin, None, ids_safe=seq_mod, attn_mask=swa_m, positions=p0)
    torch.testing.assert_close(h_a[:, 4:], h_b[:, 4:], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(h_a[:, 3], h_b[:, 3])

    # Verifica 0 recompilaciones al pasar BlockMasks distintos en torch.compile.
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(m, backend=backend)
    y1 = compiled(ids, block_masks=bms).logits
    n_graphs = len(graphs)
    ids2 = ids.flip(0)
    bms2 = build_flex_block_masks(ids2, 1, m.config.sliding_window, compile_mask=False, block_size=8)
    y2 = compiled(ids2, block_masks=bms2).logits
    assert n_graphs > 0 and len(graphs) == n_graphs
    torch.testing.assert_close(y1, ref, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(y2, m(ids2).logits, atol=2e-5, rtol=1e-5)
    torch.compiler.reset()

    # Padding izquierdo con SWA + <eos> mantiene equivalencia exacta con compacto.
    padded = F.pad(ids, (3, 0), value=1)
    mask = torch.arange(padded.size(1)).expand_as(padded) >= 3
    torch.testing.assert_close(ref, m(padded, attention_mask=mask).logits[:, 3:], atol=2e-5, rtol=1e-5)


@torch.no_grad()
def test_hf_roundtrip():
    m = small_model(sliding_window=4, global_attn_stride=2).eval()
    m.layers[0].canon_attn.conv.weight.normal_(std=0.25)
    train.init_morphology(m)
    m.layers[0].moe.expert_bias.copy_(torch.linspace(-0.5, 0.5, 8))
    ids = torch.tensor([[0, 1, 7269, 1504, 1231, 1, 12934, 5020]])
    mask = ids.ne(0)
    ref = m(ids, attention_mask=mask).logits
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ck"
        save_hf_checkpoint(m, path)
        (path / "tokenizer.json").unlink()
        loaded = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True).eval()
        assert loaded.config.model_type == "ouro"
        assert loaded.config.num_key_value_heads == 2
        assert loaded.config.num_experts == 8
        assert loaded.config.sliding_window == 4 and loaded.config.global_attn_stride == 2
        assert loaded.config.copy_heads == 4 and loaded.config.copy_max_suffix == 6
        assert loaded.config.ple_dim == 48
        assert loaded.config.max_position_embeddings == 32
        assert not loaded.config.tie_word_embeddings
        assert loaded.lm_head.weight is not loaded.embed_tokens.weight
        torch.testing.assert_close(loaded.state_dict(), m.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(loaded(ids, attention_mask=mask).logits, ref, rtol=1e-5, atol=1e-5)


def test_target_logprob_exact():
    torch.manual_seed(77)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        logits = torch.tensor([[60000., 60000.], [15., 0.], [float("nan"), 1.]], dtype=dtype, requires_grad=True)
        fast, _, _ = _TargetLogProbFn.apply(logits, torch.tensor([0, 0, -100]))
        ref = F.log_softmax(logits[:2].float(), dim=-1)[:, 0]
        torch.testing.assert_close(fast[:2], ref, atol=1e-10, rtol=1e-6)
        g = torch.autograd.grad(fast.sum(), logits)[0]
        assert g[1, 0] > 0 and not g[2].any() and fast[2] == 0
        torch.testing.assert_close(g[:2, 0].float(), -ref.expm1(), atol=1e-9, rtol=1e-5)
    x = torch.randn(4, 17, requires_grad=True)
    target = torch.tensor([2, 8, 1, 4])
    logp, conf, z = _TargetLogProbFn.apply(x, target)
    ref = x.log_softmax(-1)
    loss = -logp + 0.3 * conf + 1e-4 * z.square()
    expected = -ref.gather(1, target[:, None]).squeeze(1) + 0.3 * ref.max(-1).values + 1e-4 * x.logsumexp(-1).square()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss.sum(), x), torch.autograd.grad(expected.sum(), x))
    for n, vocab, dtype in ((16, 64, torch.float32), (2100, 32, torch.float32), (32, 64, torch.bfloat16)):
        logits = torch.randn(n, vocab, dtype=dtype)
        # Incluir casos extremos (p -> 1 y p -> 0) para verificar estabilidad numérica de -expm1(logp).
        logits[0, 3] = 15.0
        logits[1, 5] = -15.0
        targets = torch.randint(0, vocab, (n,))
        targets[0] = 3
        targets[1] = 5
        targets[2] = -100
        if n > 2050:
            targets[2050] = -100

        l_ref = logits.clone().requires_grad_(True)
        l_fast = logits.clone().requires_grad_(True)
        ref = -F.cross_entropy(l_ref.float(), targets, reduction="none")
        fast, _, _ = _TargetLogProbFn.apply(l_fast, targets)
        assert fast.dtype == torch.float32
        torch.testing.assert_close(fast, ref, rtol=1e-5, atol=1e-5)

        w = torch.randn_like(ref)
        g_ref = torch.autograd.grad((ref * w).sum(), l_ref)[0]
        g_fast = torch.autograd.grad((fast * w).sum(), l_fast)[0]
        assert g_fast.dtype == dtype
        tol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
        torch.testing.assert_close(g_fast, g_ref, rtol=tol[0], atol=tol[1])
        assert not g_fast[2].any()


def test_staged_lexical_and_sparse_lazy_adam():
    torch.manual_seed(88)
    cfg = OuroConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        shared_intermediate_size=16,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        lexical_buckets=2048,
        lexical_dim=8,
        lexical_num_hashes=2,
        lexical_skip_bigram=True,
        lexical_dropout=0.0,
        copy_dim=8,
        copy_heads=2,
        copy_max_suffix=4,
        max_position_embeddings=16,
        resid_dropout=0.0,
        use_copy=True,
        tie_word_embeddings=False,
    )
    m_ref = OuroForCausalLM(cfg)
    m_opt = OuroForCausalLM(cfg)
    m_opt.load_state_dict(m_ref.state_dict())
    # Colocar -0.0 en filas de tabla para comprobar preservación bit a bit de filas no tocadas.
    with torch.no_grad():
        m_ref.lexical_in.tables[0].weight[-1].fill_(-0.0)
        m_opt.lexical_in.tables[0].weight[-1].fill_(-0.0)

    muon_r, adam_r, lazy_r = build_optimizers(m_ref, 0.0025, 0.002, 0.05)
    muon_o, adam_o, lazy_o = build_optimizers(m_opt, 0.0025, 0.002, 0.05)

    batch_size, seq_len = 64, 8
    stager = LexicalStager(m_opt, batch_size, seq_len)
    assert stager.active and len(stager.buffers) == 8
    try:
        stager.prepare_step(torch.ones(80, seq_len, dtype=torch.long), 16)
        raise AssertionError("El lote excede la reserva")
    except ValueError:
        pass
    larger = LexicalStager(m_opt, 80, seq_len)
    assert all(buf.size(0) == 80 * seq_len * 2 for buf in larger.buffers.values())

    all_ref = [p for p in m_ref.parameters() if p.requires_grad]
    clip_opt = [stager.buffers.get(p, p) for p in m_opt.parameters() if p.requires_grad]
    embed_ve_opt = [m_opt.embed_tokens.weight] + [l.ple.weight for l in m_opt.layers if l.ple is not None]
    fwd_opt = torch.compile(m_opt, backend="eager")

    for microbatch in (8, 16):
        n_chunks = batch_size // microbatch
        rows = torch.randint(1, 50, (batch_size, seq_len + 1))
        for opt in (muon_r, adam_r, lazy_r, muon_o, adam_o, lazy_o):
            opt.zero_grad(set_to_none=True)

        # Referencia densa sin compactación
        counts_r = torch.zeros((cfg.num_hidden_layers, cfg.num_experts), dtype=torch.int64)
        loss_r = 0.0
        for chunk in rows.split(microbatch):
            out_r = m_ref(chunk[:, :-1], output_router_stats=True, next_token_ids=chunk[:, 1:])
            ((out_r.loss + out_r.aux_loss) / n_chunks).backward()
            loss_r += out_r.loss.item() / n_chunks
            counts_r.add_(out_r.expert_counts)
        dense = {name: p.grad.clone() for name, p in m_ref.named_parameters() if ".tables." in name}
        gn_r = torch.nn.utils.clip_grad_norm_(all_ref, 0.1)
        muon_r.step(expert_counts=counts_r)
        adam_r.step()
        lazy_r.step()

        # Ruta optimizada: LexicalStager + active_rows + _clip_grad_norm_fast
        stages, stage_meta = stager.prepare_step(rows[:, :-1], microbatch)
        unique_tok = torch.unique(rows[:, :-1].to(torch.int32)).long()
        active_rows = {p: unique_tok for p in embed_ve_opt}
        counts_o = torch.zeros((cfg.num_hidden_layers, cfg.num_experts), dtype=torch.int64)
        loss_o = 0.0
        for idx_c, chunk in enumerate(rows.split(microbatch)):
            out_o = fwd_opt(
                chunk[:, :-1],
                output_router_stats=True,
                next_token_ids=chunk[:, 1:],
                lexical_stage=stages[idx_c],
            )
            ((out_o.loss + out_o.aux_loss) / n_chunks).backward()
            loss_o += out_o.loss.item() / n_chunks
            counts_o.add_(out_o.expert_counts)
        # Las tablas léxicas compactadas nunca deben asignar .grad denso.
        for tbl in m_opt.lexical_in.tables:
            assert tbl.weight.grad is None
        for name, p in m_opt.named_parameters():
            if p in stage_meta:
                idx, buf = stage_meta[p]
                restored = torch.zeros_like(p).index_copy_(0, idx, buf.grad[:idx.numel()])
                torch.testing.assert_close(restored, dense[name], rtol=0, atol=0)
        gn_o = _clip_grad_norm_fast(clip_opt, 0.1)
        muon_o.step(expert_counts=counts_o)
        adam_o.step()
        lazy_o.step(active_rows=active_rows, staged_grads=LexicalStager.collect_staged_grads(stage_meta))

        assert abs(loss_r - loss_o) < 1e-5
        torch.testing.assert_close(gn_o, gn_r, rtol=1e-5, atol=1e-5)
        assert torch.equal(counts_o, counts_r)

    for (name, pr), (_, po) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
        torch.testing.assert_close(po, pr, rtol=1e-5, atol=1e-5, msg=f"Divergencia en parámetro {name}")

    for pr, po in zip(
        [p for g in lazy_r.param_groups for p in g["params"]],
        [p for g in lazy_o.param_groups for p in g["params"]],
    ):
        torch.testing.assert_close(lazy_o.state[po]["exp_avg"], lazy_r.state[pr]["exp_avg"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(lazy_o.state[po]["exp_avg_sq"], lazy_r.state[pr]["exp_avg_sq"], rtol=1e-5, atol=1e-5)
        assert torch.equal(lazy_o.state[po]["hit_count"], lazy_r.state[pr]["hit_count"])

    frozen = m_opt.lexical_in.tables[0].weight.requires_grad_(False)
    stages, meta = stager.prepare_step(rows[:, :-1], 16)
    assert frozen not in meta and stager.buffers[frozen].grad is None
    assert frozen not in LexicalStager(m_opt, batch_size, seq_len).buffers
    ids = rows[:16, :-1]
    mask = torch.arange(seq_len)[None, :].expand_as(ids) >= 2
    loss = m_opt(ids, attention_mask=mask, next_token_ids=rows[:16, 1:], lexical_stage=stages[0]).loss
    loss.backward()
    assert frozen.grad is None and stager.buffers[frozen].grad is None
    with torch.no_grad():
        m_opt.eval()
        torch.testing.assert_close(loss, m_opt(ids, attention_mask=mask, next_token_ids=rows[:16, 1:]).loss)


def test_muon_3d_tiling_and_profiler():
    torch.manual_seed(91)
    # El bloque final contiene una sola matriz y también debe completar las cinco iteraciones.
    x = F.normalize(torch.randn(193, 8, 12), dim=(-2, -1))
    torch.testing.assert_close(_ns5_core(x.clone(), tile=192), _ns5_core(x, tile=0))

    p = torch.nn.Parameter(torch.randn(48, 12, 16))
    p_ref = p.detach().clone()
    g = torch.randn_like(p)
    p.grad = g.clone()
    opt = SimpleMuon([p], lr=0.02, momentum=0.9, weight_decay=0.05, chunks=2, split_dim=-1, cautious_wd=True, normuon=False, ns_tile=19)
    counts = torch.ones(1, 48)
    counts[0, 1] = 0
    opt.step(expert_counts=counts)
    for e in (0, 2, 47):
        branches = g[e].chunk(2, dim=-1)
        orth = torch.cat([_zeropower_newtonschulz5(1.9 * b, steps=3) for b in branches], dim=-1)
        scale = 1.0
        wd_mask = ((orth * p_ref[e]) >= 0).to(p_ref.dtype)
        expected = p_ref[e] - (0.02 * 0.05) * p_ref[e] * wd_mask - 0.02 * scale * orth
        torch.testing.assert_close(p[e], expected, rtol=1e-4, atol=1e-5)
    assert torch.equal(p[1], p_ref[1])

    # Verifica que el perfilador descarta el primer paso (warmup) y agrega todas las fases.
    prof = _StepProfiler(enabled=True, device=torch.device("cpu"), start_step=0, max_steps=3)
    for s in range(3):
        assert prof.is_active(s)
        prof.mark("step_s")
        for ph in _StepProfiler.PHASES:
            prof.mark(f"{ph}_s")
            prof.mark(f"{ph}_e")
        prof.mark("step_e")
        prof.finish_step(s)
    assert not prof.is_active(3)
    summary = prof.summary()
    assert summary is not None and summary["muestras"] == 2
    for key in (*_StepProfiler.PHASES, "total"):
        assert key in summary and summary[key] >= 0.0


def test_multi_epoch_and_cyclic_rows():
    # Verifica envoltura cíclica secuencial sin barajar (incluyendo cruce exacto de frontera).
    arr = np.arange(10, dtype=np.uint16).reshape(10, 1)
    assert _slice_cyclic(arr, 0, 4).ravel().tolist() == [0, 1, 2, 3]
    assert _slice_cyclic(arr, 8, 4).ravel().tolist() == [8, 9, 0, 1]
    assert _slice_cyclic(arr, 13, 5).ravel().tolist() == [3, 4, 5, 6, 7]
    official = np.arange(MAX_UNIQUE_ROWS)
    assert np.shares_memory(_slice_cyclic(official, 750_016, 64), official)
    assert np.array_equal(_slice_cyclic(official, 499_968, 64), np.r_[499_968:500_000, 0:32])

    # Guardrail de <= 500.000 filas únicas.
    try:
        train.load_rows(100, max_unique_rows=MAX_UNIQUE_ROWS + 1)
        raise AssertionError("Debía rechazar max_unique_rows > 500.000")
    except ValueError:
        pass

    # Ejecución multi-época completa (40 filas totales sobre 25 filas únicas -> 15 filas repetidas = 1,6 épocas).
    cfg = small_model().config
    cfg.vocab_size = 64
    unique_rows = 25
    rows_25 = torch.randint(0, 64, (unique_rows, 9), dtype=torch.int32).numpy().astype(np.uint16)
    langs_25 = np.array([i % 4 for i in range(unique_rows)], dtype=np.uint8)
    wiki_25 = np.array([1 if i % 5 == 0 else 0 for i in range(unique_rows)], dtype=np.uint8)

    with (
        tempfile.TemporaryDirectory() as td,
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.multiple(
            train,
            CTX=8,
            OuroConfig=lambda **kw: cfg,
            save_hf_checkpoint=lambda m, p: None,
            load_rows=lambda total_rows, reweight_loss=True, max_unique_rows=MAX_UNIQUE_ROWS: (
                rows_25[: min(total_rows, max_unique_rows)],
                langs_25[: min(total_rows, max_unique_rows)] if reweight_loss else None,
                wiki_25[: min(total_rows, max_unique_rows)] if reweight_loss else None,
            ),
        ),
        redirect_stdout(io.StringIO()),
    ):
        argv = [
            "train",
            "--salida",
            td,
            "--batch",
            "4",
            "--microbatch",
            "2",
            "--tokens",
            "320",  # 40 filas totales
            "--max-unique-rows",
            str(unique_rows),
            "--no-stage-lexical",
            "--ema-decay",
            "0",
        ]
        with patch("sys.argv", argv):
            train.main()
        summary = json.loads((Path(td) / "resumen.json").read_text(encoding="utf-8"))
        assert summary["filas_totales"] == 40
        assert summary["filas_unicas"] == 25
        assert summary["filas_repetidas"] == 15
        assert summary["filas_repetidas_full"] == 15
        assert math.isclose(summary["epocas"], 1.6, rel_tol=1e-4)
        assert summary["reponderar_perdida"] is True
        assert summary["revision_datos"] == "afaac338583a34e7437504a26f2bfb12f7424285"
        assert summary["flops_full"] == summary["flops_total"] == sum(summary["desglose_flops_full"].values())
        assert summary["flops_full"] <= MAX_FLOPS_BUDGET


def test_reweighting_bytes_and_weighted_router():
    # 1. Longitudes exactas en bytes UTF-8 del tokenizador oficial spanislm-16k-baseline.
    assert TOK_FILE.exists()
    raw_bytes = load_token_byte_lengths(TOK_FILE, 16384)
    assert raw_bytes.shape == (16384,)
    assert raw_bytes[0] == 0 and raw_bytes[1] == 0  # <bos>, <eos>
    assert (raw_bytes[2:] >= 1).all()
    assert raw_bytes.max() >= 100  # existen tokens largos de espacios que deben acotarse
    langs = np.array([0, 1, 2, 3, 0])
    wiki = np.array([0, 0, 0, 0, 1])
    avg = np.array([4, 4, 4, 4, 4], dtype=np.float32)
    assert [reweight_ramp(t) for t in (0, 0.55, 0.80, 1)] == [0, 0.25, 0.85, 1]
    np.testing.assert_array_equal(compute_phase_row_weights(langs, wiki, 0, avg), np.ones(5))
    w = compute_phase_row_weights(langs, wiki, 1, avg)
    np.testing.assert_allclose(w / w[0], [1, 3.5, 3.5, 3.5, 4], rtol=1e-6)
    assert math.isclose(w.mean(), 1, abs_tol=1e-6)
    avg[2] *= 2
    router = train.compute_router_weights(langs, avg)
    np.testing.assert_allclose(router / router[0], [1, 3.5, 3.5 * 2**0.35, 3.5, 1], rtol=1e-6)
    m = small_model()
    ids = torch.randint(0, 100, (5, 9))
    weights = torch.from_numpy(w)
    r = torch.from_numpy(router)
    out = m(ids, next_token_ids=ids, row_weights=weights, router_weights=r, output_router_stats=True)
    other = m(ids, next_token_ids=ids, row_weights=weights.flip(0), router_weights=r, output_router_stats=True)
    torch.testing.assert_close(out.expert_counts, other.expert_counts)
    torch.testing.assert_close(out.aux_loss, other.aux_loss)
    torch.testing.assert_close(out.expert_counts.sum(-1), torch.full((4,), 90.0))
    empty = m(ids, next_token_ids=torch.full_like(ids, -100),
              router_weights=r, output_router_stats=True)
    assert empty.aux_loss == empty.loss == 0 and not empty.expert_counts.any()
    assert router_bias_gamma(0, 1000, 4e-3) == 8e-3
    assert router_bias_gamma(200, 1000, 4e-3) == 4e-3
    assert 0.0 < router_bias_gamma(775, 1000, 4e-3) < 4e-3
    assert router_bias_gamma(850, 1000, 4e-3) == 0.0
    assert router_aux_multiplier(0, 1000) == 2.5
    assert router_aux_multiplier(400, 1000) == 1.0
    assert router_aux_multiplier(800, 1000) == 0.5
    update_expert_biases(m, out.expert_counts, gamma=10)
    assert all(layer.moe.expert_bias.abs().max() <= 0.75 for layer in m.layers)


def test_anti_overfit_dropout():
    torch.manual_seed(55)
    m = small_model(lexical_dropout=0.25, resid_dropout=0.10)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10], [10, 9, 8, 7, 6, 5, 4, 3]])

    # En train() el dropout introduce estocasticidad real y gradientes finitos.
    m.train()
    torch.manual_seed(1)
    out1 = m(ids, labels=ids)
    torch.manual_seed(2)
    out2 = m(ids, labels=ids)
    assert not torch.allclose(out1.logits, out2.logits)
    out1.loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    stages, meta = LexicalStager(m, *ids.shape).prepare_step(ids, 2)
    assert len(meta) == 8
    torch.manual_seed(1)
    staged = m(ids, labels=ids, lexical_stage=stages[0])
    torch.testing.assert_close(staged.logits, out1.logits, rtol=0, atol=0)
    staged.loss.backward()
    assert all(buf.grad.isfinite().all() for _, buf in meta.values())

    # En eval() es 100 % determinista e idéntico a un modelo sin dropout con los mismos pesos.
    m.eval()
    m_nodrop = small_model(lexical_dropout=0.0, resid_dropout=0.0).eval()
    m_nodrop.load_state_dict(m.state_dict())
    with torch.no_grad():
        ref_eval = m(ids).logits
        torch.testing.assert_close(ref_eval, m_nodrop(ids).logits, rtol=0, atol=0)

    # Escala dinámica 0 -> 1: en época 1 (scale=0) es identidad exacta en train() y no recompila torch.compile.
    assert dropout_schedule_scale(0.0) == 0.0 and dropout_schedule_scale(0.59) == 0.0
    assert math.isclose(dropout_schedule_scale(0.625), 0.5, rel_tol=1e-6)
    assert dropout_schedule_scale(0.65) == 1.0 and dropout_schedule_scale(1.0) == 1.0
    m.train()
    mixed = m(ids, dropout_scale=torch.tensor([0., 1.])[:, None, None]).logits
    torch.testing.assert_close(mixed[0], ref_eval[0], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(mixed[1], ref_eval[1])
    m.set_dropout_scale(0.0)
    with torch.no_grad():
        torch.testing.assert_close(m(ids).logits, ref_eval, rtol=0, atol=0)
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(m, backend=backend)
    out_ep1 = compiled(ids[:, :-1], next_token_ids=ids[:, 1:])
    n_graphs = len(graphs)
    m.set_dropout_scale(0.5)
    out_ramp = compiled(ids[:, :-1], next_token_ids=ids[:, 1:])
    m.set_dropout_scale(1.0)
    out_ep2 = compiled(ids[:, :-1], next_token_ids=ids[:, 1:])
    assert n_graphs > 0 and len(graphs) == n_graphs
    assert out_ep1.loss.isfinite() and out_ramp.loss.isfinite() and out_ep2.loss.isfinite()
    assert not torch.allclose(out_ep1.loss, out_ep2.loss)
    torch.compiler.reset()
    m.eval()

    # Sobrevive al roundtrip HF con config intacta (sin guardar _dropout_scale en state_dict).
    assert "_dropout_scale" not in m.state_dict()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ck"
        save_hf_checkpoint(m, p)
        loaded = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True).eval()
        assert math.isclose(loaded.config.lexical_dropout, 0.25)
        assert math.isclose(loaded.config.resid_dropout, 0.10)
        with torch.no_grad():
            torch.testing.assert_close(loaded(ids).logits, m(ids).logits, rtol=1e-5, atol=1e-5)


def test_ema_resume():
    cfg = small_model(lexical_dropout=0.10, resid_dropout=0.03).config
    cfg.vocab_size = 64
    rows = torch.randint(0, 64, (25, 9)).numpy()
    exported = {}

    def capture(model, path):
        exported[path.name] = model.lm_head.weight.detach().clone()

    with (
        tempfile.TemporaryDirectory() as td,
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.multiple(
            train,
            CTX=8,
            OuroConfig=lambda **kw: cfg,
            save_hf_checkpoint=capture,
            load_rows=lambda *args, **kw: (rows, None, None),
        ),
        redirect_stdout(io.StringIO()),
    ):
        args = ["train", "--salida", td, "--batch", "4", "--tokens", "320", "--perfilar", "--no-reponderar-perdida", "--max-unique-rows", "25"]
        path = Path(td) / "resume.pt"
        with patch("sys.argv", args + ["--pasos", "8", "--microbatch", "2", "--no-stage-lexical"]):
            train.main()
        old = torch.load(path, weights_only=True)
        assert old["ema_every"] == 8
        assert set(exported) == {"ck_010", "ck_025", "ck_050", "ck_075"}
        torch.testing.assert_close(exported["ck_075"], old["ema"]["lm_head.weight"], rtol=0, atol=0)
        assert not torch.equal(exported["ck_075"], old["model"]["lm_head.weight"])
        assert old["steps_since_ema"] == 0
        with patch("sys.argv", args + ["--microbatch", "2", "--router-bias-lr", "0"]):
            try:
                train.main()
                raise AssertionError("Reanudación con router incompatible")
            except ValueError as exc:
                assert "Reanudación incompatible" in str(exc)
        with patch("sys.argv", args + ["--microbatch", "4"]):
            train.main()
        new = torch.load(path, weights_only=True)
        assert new["ema_every"] == 8 and new["step"] == 10
        assert new["accumulations"] == 8 and new["microbatch"] == 4
        summary = json.loads((Path(td) / "resumen.json").read_text())
        assert summary["flops_accumulation"] == 8 * summary["parametros_totales"]
        assert summary["flops_full"] == summary["flops_total"]
        key = "lm_head.weight"
        decay = 0.9975**2
        expected = old["ema"][key].mul(decay).add_(new["model"][key], alpha=1 - decay)
        torch.testing.assert_close(new["ema"][key], expected, rtol=0, atol=0)
        torch.testing.assert_close(exported["ck_100"], expected, rtol=0, atol=0)
        assert not torch.equal(new["model"][key], expected)
        # Con el mismo microbatch, reanudar conserva las máscaras de dropout de una ejecución continua.
        torch.save(old, path)
        with patch("sys.argv", args + ["--microbatch", "2", "--pasos", "9"]):
            train.main()
        partial = torch.load(path, weights_only=True)
        assert partial["steps_since_ema"] == 1
        expected = old["ema"][key].mul(0.9975).add_(partial["model"][key], alpha=1 - 0.9975)
        torch.testing.assert_close(exported["ck_step_9"], expected, rtol=0, atol=0)
        with patch("sys.argv", args + ["--microbatch", "2"]):
            train.main()
        resumed = torch.load(path, weights_only=True)
        with patch("sys.argv", args + ["--microbatch", "2", "--salida", str(Path(td) / "continuous")]):
            train.main()
        continuous = torch.load(Path(td) / "continuous/resume.pt", weights_only=True)
        torch.testing.assert_close(resumed["model"], continuous["model"], rtol=0, atol=0)
        torch.testing.assert_close(resumed["ema"], continuous["ema"], rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_params_and_flops()
    test_copy()
    test_spline()
    test_morphology()
    test_documents_and_batch()
    test_copy_delta_boundaries()
    test_compiled_masks()
    test_flex_attention_and_swa()
    test_canon_equivalence()
    test_moe_routing_and_balancing()
    test_dispatch_gradients()
    test_muon_experts()
    test_lazy_row_adam()
    test_lazy_amp()
    test_wsd_schedule()
    test_strict_causality()
    test_training()
    test_loss_modes()
    test_copy_autocast()
    test_low_precision_xsa()
    test_target_loss()
    test_target_logprob_exact()
    test_staged_lexical_and_sparse_lazy_adam()
    test_muon_3d_tiling_and_profiler()
    test_multi_epoch_and_cyclic_rows()
    test_reweighting_bytes_and_weighted_router()
    test_anti_overfit_dropout()
    test_ema_resume()
    test_hf_roundtrip()
    print("ALL TESTS PASSED")
