"""Ouro v3. Transformer MoE causal autocontenido para HF y lm-eval."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


_GROUPED_MM_CACHE: dict[tuple[str, int, torch.dtype, int, int], bool] = {}
_FLEX_ATTN_CACHE: dict[tuple[str, int, torch.dtype, int, int, int, int, int | None], bool] = {}
# Pares de primos independientes (H0, H1) por profundidad.
# En 2-gramas y skip2: det([[p1, 1], [q1, 2*q2]]) es impar -> aplicación biyectiva mod 2^k (0 colisiones conjuntas).
_LEXICAL_PRIMES_IN: tuple[dict[int | str, tuple[int, ...]], ...] = (
    {
        2: (81013, 1),
        3: (104729, 54449, 1),
        4: (1299709, 104729, 54449, 1),
        "skip2": (65521, 1),
    },
    {
        2: (97577, 2 * 37199),
        3: (15485863, 79193, 2 * 41117),
        4: (179424673, 15485863, 79193, 2 * 41117),
        "skip2": (111119, 2 * 47353),
    },
)


def _get_grouped_mm_fn():
    fn = getattr(F, "grouped_mm", None)
    if fn is not None:
        return fn
    return getattr(torch, "_grouped_mm", None)


def _get_flex_attention_fns():
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except (ImportError, AttributeError):
        return None, None
    return flex_attention, create_block_mask


def probe_grouped_mm(device: torch.device, dtype: torch.dtype, d: int = 512, d_exp: int = 288) -> bool:
    """Comprueba una vez si grouped_mm funciona en forward+backward (con grupos vacíos e impares)."""
    if device.type != "cuda" or dtype != torch.bfloat16 or d % 16 or d_exp % 16:
        return False
    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    key = (device.type, dev_idx, dtype, d, d_exp)
    if key in _GROUPED_MM_CACHE:
        return _GROUPED_MM_CACHE[key]

    fn = _get_grouped_mm_fn()
    if fn is None or torch.cuda.get_device_capability(device)[0] < 8:
        _GROUPED_MM_CACHE[key] = False
        return False

    ok = False
    try:
        # lm-eval puede entrar por primera vez bajo inference_mode y autocast.
        with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast("cuda", enabled=False):
            rng = torch.Generator(device=device).manual_seed(0)
            for sizes in ([0, 16, 0, 16, 0], [5, 0, 11, 13, 0]):
                counts = torch.tensor(sizes, device=device, dtype=torch.int32)
                x = torch.randn(sum(sizes), d, device=device, dtype=dtype, generator=rng, requires_grad=True)
                w1 = (torch.randn(len(sizes), d, d_exp, device=device, dtype=dtype, generator=rng) * 0.05).requires_grad_()
                w2 = (torch.randn(len(sizes), d_exp, d, device=device, dtype=dtype, generator=rng) * 0.05).requires_grad_()
                act = SplineKAN(d_exp).to(device)
                out = _dispatch_experts_grouped_mm(x, w1, w2, counts, act)
                parts = []
                for xe, up, down in zip(x.split(sizes), w1.unbind(), w2.unbind()):
                    parts.append(act(xe @ up) @ down)
                ref = torch.cat(parts)
                grad = torch.randn(ref.shape, device=device, dtype=dtype, generator=rng)
                grads = torch.autograd.grad(out, (x, w1, w2), grad)
                expected = torch.autograd.grad(ref, (x, w1, w2), grad)
                torch.testing.assert_close(out, ref, rtol=0.02, atol=0.02)
                torch.testing.assert_close(grads, expected, rtol=0.02, atol=0.0625)
                for dw in grads[1:]:
                    if dw[counts == 0].count_nonzero():
                        raise RuntimeError("Gradiente no nulo para un experto vacío")
        ok = True
    except (RuntimeError, AssertionError, TypeError, ValueError):
        ok = False

    _GROUPED_MM_CACHE[key] = ok
    return ok


@cache
def _compiled_mask_builder():
    # Solo se conserva la función compilada. Cada BlockMask conserva su propio doc_id.
    return torch.compile(_get_flex_attention_fns()[1], fullgraph=True)


def build_flex_block_masks(
    ids: torch.Tensor,
    eos_token_id: int,
    sliding_window: int | None = None,
    *,
    compile_mask: bool = False,
    block_size: int = 128,
):
    """Construye BlockMasks <eos>-safe (global y SWA opcional) para FlexAttention sin sincronizar CPU-GPU."""
    _, create_block_mask = _get_flex_attention_fns()
    if create_block_mask is None:
        raise RuntimeError("torch.nn.attention.flex_attention no está disponible")
    if compile_mask:
        create_block_mask = _compiled_mask_builder()
    _, doc_id = document_positions_and_ids(ids, eos_token_id)
    doc_id = doc_id.to(dtype=torch.int32)
    b, t = doc_id.shape

    def global_mask_mod(bi, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc_id[bi, q_idx] == doc_id[bi, kv_idx])

    global_bm = create_block_mask(
        global_mask_mod, B=b, H=None, Q_LEN=t, KV_LEN=t, device=doc_id.device, BLOCK_SIZE=block_size
    )
    swa_bm = None
    if sliding_window is not None and sliding_window < t:
        w = int(sliding_window)

        def swa_mask_mod(bi, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w) & (doc_id[bi, q_idx] == doc_id[bi, kv_idx])

        swa_bm = create_block_mask(
            swa_mask_mod, B=b, H=None, Q_LEN=t, KV_LEN=t, device=doc_id.device, BLOCK_SIZE=block_size
        )
    return global_bm, swa_bm


def probe_flex_attention(
    device: torch.device,
    dtype: torch.dtype,
    heads: int = 8,
    kv_heads: int = 2,
    head_dim: int = 64,
    seq_len: int = 1000,
    sliding_window: int | None = 128,
) -> bool:
    """Comprueba una vez si FlexAttention compilada funciona en forward+backward con GQA, <eos> y SWA."""
    if device.type != "cuda" or dtype != torch.bfloat16:
        return False
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    win_key = None if (sliding_window is None or sliding_window >= seq_len) else int(sliding_window)
    key = (device.type, dev_idx, dtype, heads, kv_heads, head_dim, seq_len, win_key)
    if key in _FLEX_ATTN_CACHE:
        return _FLEX_ATTN_CACHE[key]

    flex_fn, create_block_mask = _get_flex_attention_fns()
    if flex_fn is None or create_block_mask is None or torch.cuda.get_device_capability(device)[0] < 8:
        _FLEX_ATTN_CACHE[key] = False
        return False

    ok = False
    try:
        with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast("cuda", enabled=False):
            b, t_probe = 2, seq_len
            w_probe = win_key
            rng = torch.Generator(device=device).manual_seed(0)
            ids = torch.randint(2, 100, (b, t_probe), device=device, generator=rng)
            ids[:, 0] = 1  # Prefijo <eos> de lm-eval (no cierra documento)
            ids[0, 37:39] = 1  # <eos> consecutivos
            ids[1, 129:130] = 1
            positions, _ = document_positions_and_ids(ids, 1)
            pos = torch.arange(t_probe, device=device)
            dist = pos[:, None] - pos
            same_doc = (dist >= 0) & (dist <= positions[..., None])
            global_bm, swa_bm = build_flex_block_masks(ids, 1, w_probe, compile_mask=True)
            enable_gqa = heads != kv_heads
            compiled_flex = torch.compile(lambda q, k, v, bm: flex_fn(q, k, v, block_mask=bm, enable_gqa=enable_gqa))

            for bm, mask_ref in ((global_bm, same_doc), *(([(swa_bm, same_doc & (dist < w_probe))] if swa_bm is not None else []))):
                q = torch.randn(b, heads, t_probe, head_dim, device=device, dtype=dtype, generator=rng, requires_grad=True)
                k = torch.randn(b, kv_heads, t_probe, head_dim, device=device, dtype=dtype, generator=rng, requires_grad=True)
                v = torch.randn(b, kv_heads, t_probe, head_dim, device=device, dtype=dtype, generator=rng, requires_grad=True)
                out = compiled_flex(q, k, v, bm)
                ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_ref[:, None], enable_gqa=enable_gqa)
                torch.testing.assert_close(out, ref, rtol=0.02, atol=0.02)
                grad = torch.randn(ref.shape, device=device, dtype=dtype, generator=rng)
                grads = torch.autograd.grad(out, (q, k, v), grad)
                expected = torch.autograd.grad(ref, (q, k, v), grad)
                torch.testing.assert_close(grads, expected, rtol=0.03, atol=0.05)
        ok = True
    except (RuntimeError, AssertionError, TypeError, ValueError, NotImplementedError):
        ok = False

    _FLEX_ATTN_CACHE[key] = ok
    return ok


@dataclass
class OuroCausalLMOutput(CausalLMOutputWithPast):
    """Salida causal estándar compatible con HF/lm-eval con estadísticas MoE opcionales."""

    aux_loss: torch.Tensor | None = None
    expert_counts: torch.Tensor | None = None


class OuroConfig(PretrainedConfig):
    model_type = "ouro"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_hidden_layers: int = 18,
        num_attention_heads: int = 8,
        num_key_value_heads: int | None = 2,
        shared_intermediate_size: int = 640,
        moe_intermediate_size: int = 288,
        num_experts: int = 48,
        num_experts_per_tok: int = 4,
        sliding_window: int | None = 128,
        global_attn_stride: int = 3,
        ple_dim: int = 48,
        morph_buckets: int = 32768,
        router_aux_loss_coef: float = 2e-3,
        router_z_loss_coef: float = 5e-4,
        lexical_buckets: int = 262144,
        lexical_dim: int = 64,
        lexical_num_hashes: int = 2,
        lexical_skip_bigram: bool = True,
        lexical_dropout: float = 0.10,
        copy_dim: int = 64,
        copy_heads: int = 4,
        copy_max_suffix: int = 6,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        canon_kernel: int = 8,
        resid_dropout: float = 0.03,
        use_canon: bool = True,
        use_vres: bool = True,
        use_unet_skip: bool = True,
        use_x0_res: bool = True,
        use_attn_gate: bool = True,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_copy: bool = True,
        **kwargs,
    ):
        if max_position_embeddings > 1000:
            raise ValueError("max_position_embeddings no puede superar 1000 en Parámetro Minigolfo")
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads // 2 if num_attention_heads % 2 == 0 else num_attention_heads
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size debe ser múltiplo de num_attention_heads")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads debe ser múltiplo de num_key_value_heads")
        if moe_intermediate_size <= 0 or shared_intermediate_size < 0:
            raise ValueError("moe_intermediate_size debe ser positivo y shared_intermediate_size no negativo")
        if num_experts < 1 or not (1 <= num_experts_per_tok <= num_experts):
            raise ValueError("num_experts_per_tok debe estar entre 1 y num_experts")
        if ple_dim < 1 or morph_buckets < 2 or num_hidden_layers < 1 or (hidden_size // num_attention_heads) % 2:
            raise ValueError("Dimensiones de PLE, morfología, capas o RoPE inválidas")
        if lexical_num_hashes not in (1, 2) or lexical_dim < 1 or lexical_dim % lexical_num_hashes:
            raise ValueError("lexical_num_hashes debe ser 1 o 2 y dividir lexical_dim")
        if lexical_buckets <= 0 or lexical_buckets & (lexical_buckets - 1):
            raise ValueError("lexical_buckets debe ser una potencia de dos positiva")
        if copy_heads < 2 or copy_dim <= 0 or copy_dim % copy_heads != 0:
            raise ValueError("copy_dim debe ser positivo y múltiplo de copy_heads")
        if copy_max_suffix < 1:
            raise ValueError("copy_max_suffix debe ser >= 1")
        if not (0.0 <= lexical_dropout < 1.0):
            raise ValueError("lexical_dropout debe estar en [0, 1)")
        if not (0.0 <= resid_dropout < 1.0):
            raise ValueError("resid_dropout debe estar en [0, 1)")
        if sliding_window is not None and sliding_window <= 0:
            sliding_window = None
        if global_attn_stride < 1:
            raise ValueError("global_attn_stride debe ser >= 1")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.sliding_window = sliding_window
        self.global_attn_stride = global_attn_stride
        self.ple_dim = ple_dim
        self.morph_buckets = morph_buckets
        self.router_aux_loss_coef = router_aux_loss_coef
        self.router_z_loss_coef = router_z_loss_coef
        self.lexical_buckets = lexical_buckets
        self.lexical_dim = lexical_dim
        self.lexical_num_hashes = lexical_num_hashes
        self.lexical_skip_bigram = lexical_skip_bigram
        self.lexical_dropout = float(lexical_dropout)
        self.copy_dim = copy_dim
        self.copy_heads = copy_heads
        self.copy_max_suffix = copy_max_suffix
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.canon_kernel = canon_kernel
        self.resid_dropout = float(resid_dropout)
        self.use_canon = use_canon
        self.use_vres = use_vres
        self.use_unet_skip = use_unet_skip
        self.use_x0_res = use_x0_res
        self.use_attn_gate = use_attn_gate
        self.use_copy = use_copy
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

    def is_global_layer(self, layer_idx: int) -> bool:
        if self.sliding_window is None or self.sliding_window >= self.max_position_embeddings:
            return True
        return (layer_idx + 1) % self.global_attn_stride == 0 or layer_idx == self.num_hidden_layers - 1


def document_positions_and_ids(ids: torch.Tensor, eos: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Devuelve (posición intra-documento, id de documento). El primer token válido puede ser el prefijo EOS."""
    pos = torch.arange(ids.size(1), device=ids.device)
    valid = ids >= 0
    close = (ids == eos) & (valid.cumsum(1) > 1)
    start = F.pad((close | ~valid)[:, :-1], (1, 0), value=True)
    return pos - (start * pos).cummax(1).values, start.cumsum(1)


def document_positions(ids: torch.Tensor, eos: int) -> torch.Tensor:
    """Distancia al inicio de documento. El primer token válido puede ser el prefijo EOS de lm-eval."""
    return document_positions_and_ids(ids, eos)[0]


def _rope_cache(length: int, head_dim: int, theta: float, device: torch.device):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    ang = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    return ang.cos(), ang.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if cos.dtype != x.dtype:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)
        orig = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig)


def _dynamic_dropout(
    x: torch.Tensor, max_p: float, scale: torch.Tensor | None, training: bool
) -> torch.Tensor:
    """Dropout dinámico escalado por un tensor 0-D (0..1) sin recompilaciones en torch.compile.

    Cuando scale == 0.0 devuelve x exacto (máscara toda True, inv_keep = 1.0); cuando scale == 1.0
    aplica dropout invertido con probabilidad max_p guardando solo la máscara bool (1 B/elem).
    """
    if not training or max_p <= 0.0:
        return x
    if scale is None:
        return F.dropout(x, p=max_p, training=True)
    p = scale.to(device=x.device, dtype=torch.float32) * max_p
    inv_keep = (1.0 / (1.0 - p).clamp_min(1e-6)).to(x.dtype)
    mask = torch.rand(x.shape, device=x.device, dtype=torch.float32) >= p
    return (x * mask) * inv_keep


class CausalCanon1d(nn.Module):
    """Convolución causal depthwise residual (k=8) para mezclar subtokens locales."""

    def __init__(self, dim: int, kernel_size: int = 8):
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=False)
        # Inicialización identidad causal: peso 1 en t, 0 en t-1..t-k+1 (arranque neutro)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor, padding_mask=None, positions=None) -> torch.Tensor:
        if padding_mask is not None:
            x = x.masked_fill(padding_mask, 0)
        # Suma desplazada directa en layout [B, T, D]: evita transposiciones y cuDNN depthwise, fusible en Inductor.
        t = x.size(1)
        xp = F.pad(x, (0, 0, self.k - 1, 0))
        w = self.conv.weight[:, 0, :].to(x.dtype)
        y = xp[:, self.k - 1 :] * w[:, self.k - 1]
        for offset in range(self.k - 1):
            part = xp[:, offset : offset + t]
            if positions is not None:
                part = part * (positions >= self.k - 1 - offset).unsqueeze(-1)
            y = y + part * w[:, offset]
        return y


class _SplineResidual(torch.autograd.Function):
    """SiLU + spline cuadrático C1 (7 nudos), fusible por Inductor sin guardar 7 activaciones FP32."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, knots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, knots, weights)
        xf = x.float()
        k0, k1, k2, k3, k4, k5, k6 = knots.unbind(0)
        w0, w1, w2, w3, w4, w5, w6 = weights.unbind(0)
        y = (
            F.silu(xf)
            + w0 * (xf - k0).relu().square()
            + w1 * (xf - k1).relu().square()
            + w2 * (xf - k2).relu().square()
            + w3 * (xf - k3).relu().square()
            + w4 * (xf - k4).relu().square()
            + w5 * (xf - k5).relu().square()
            + w6 * (xf - k6).relu().square()
        )
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, knots, weights = ctx.saved_tensors
        width = knots.size(1)
        xf = x.reshape(-1, width).float()
        g = grad.reshape(-1, width).float()
        # Acumular en el mismo orden que autograd, incluido el último sumando SiLU.
        dx = 0
        need_k = ctx.needs_input_grad[1]
        need_w = ctx.needs_input_grad[2]
        dk = [] if need_k else None
        dw = [] if need_w else None
        for i in range(6, -1, -1):
            hinge = (xf - knots[i]).relu()
            slope = (g * weights[i]) * (2.0 * hinge)
            dx = dx + slope
            if need_k:
                dk.append(-slope.sum(dim=0))
            if need_w:
                dw.append((g * hinge.square()).sum(dim=0))
        return (
            (dx + torch.ops.aten.silu_backward.default(g, xf)).to(x.dtype).view_as(x),
            torch.stack(dk[::-1]) if need_k else None,
            torch.stack(dw[::-1]) if need_w else None,
        )


class SplineKAN(nn.Module):
    """SiLU + spline cuadrático C1, con siete nudos y coeficientes aprendibles por canal."""

    def __init__(self, width):
        super().__init__()
        self.knots = nn.Parameter(torch.linspace(-1.5, 1.5, 7)[:, None].repeat(1, width))
        self.weights = nn.Parameter(torch.full((7, width), 1e-4))

    def forward(self, x):
        return _SplineResidual.apply(x, self.knots.float(), self.weights.float())


def _dispatch_experts_grouped_mm(x_sorted, w_up, w_down, counts, act):
    fn = _get_grouped_mm_fn()
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    h = act(fn(x_sorted, w_up.to(x_sorted.dtype), offs=offs))
    return fn(h, w_down.to(h.dtype), offs=offs)


@torch.compiler.disable
def _dispatch_experts_fallback(x_sorted, w_up, w_down, counts, act):
    """Sin relleno ni límite por experto. La activación se comparte entre expertos de una capa."""
    sizes = counts.tolist()

    def project(x, bank):
        return torch.cat([part @ w for part, w in zip(x.split(sizes), bank.to(x.dtype).unbind())])

    return project(act(project(x_sorted, w_up)), w_down)


class _BijectiveGather(torch.autograd.Function):
    """Gather por permutación biyectiva: backward usa gather inverso (order) sin atomics."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, inv_order: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(order)
        return x.index_select(0, inv_order)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (order,) = ctx.saved_tensors
        return grad_out.index_select(0, order), None, None


class OuroMoE(nn.Module):
    """MoE ultra-fino con enrutamiento sigmoide, balanceo aux-loss-free y experto compartido con compuerta."""

    def __init__(self, cfg: OuroConfig):
        super().__init__()
        d = cfg.hidden_size
        e = cfg.num_experts
        d_exp = cfg.moe_intermediate_size
        d_shared = cfg.shared_intermediate_size
        self.hidden_size = d
        self.num_experts = e
        self.top_k = cfg.num_experts_per_tok
        self.moe_intermediate_size = d_exp
        self.shared_intermediate_size = d_shared
        self.aux_loss_coef = cfg.router_aux_loss_coef
        self.z_loss_coef = cfg.router_z_loss_coef
        self.down_init_std = 0.02 / (2 * cfg.num_hidden_layers) ** 0.5

        self.router = nn.Linear(d, e, bias=False)
        # Sesgo de balanceo DeepSeek-V3 (no optimizado por gradiente; persistente en checkpoints).
        self.register_buffer("expert_bias", torch.zeros(e, dtype=torch.float32), persistent=True)
        self.routed_scale = nn.Parameter(torch.ones(1))

        # grouped_mm almacena [E, entrada, salida], al revés que nn.Linear.
        self.act = SplineKAN(d_exp)
        self.w_up = nn.Parameter(torch.empty(e, d, d_exp))
        self.w_down = nn.Parameter(torch.empty(e, d_exp, d))

        if d_shared > 0:
            self.shared_act = SplineKAN(d_shared)
            self.shared_up = nn.Linear(d, d_shared, bias=False)
            self.shared_down = nn.Linear(d_shared, d, bias=False)
            self.shared_down.init_std = self.down_init_std
            self.shared_gate = nn.Linear(d, 1, bias=True)
            self.shared_gate.init_std = 0.0
            self.shared_gate.bias_init = 0.5
        else:
            self.shared_up = None
            self.shared_down = None
            self.shared_gate = None

    def _can_use_grouped_mm(self, x: torch.Tensor) -> bool:
        if x.device.type != "cuda" or x.dtype != torch.bfloat16 or self.hidden_size % 16 or self.moe_intermediate_size % 16:
            return False
        dev_idx = 0 if x.device.index is None else int(x.device.index)
        key = (x.device.type, dev_idx, x.dtype, self.hidden_size, self.moe_intermediate_size)
        cached = _GROUPED_MM_CACHE.get(key)
        if cached is not None:
            return cached
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
            return False
        return probe_grouped_mm(x.device, x.dtype, self.hidden_size, self.moe_intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_stats: bool = False,
        token_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        b, t, d = x.shape
        n = b * t
        x_flat = x.reshape(n, d)
        if padding_mask is not None:
            valid_flat = ~padding_mask.reshape(n)
            x_flat = x_flat.masked_fill(~valid_flat.unsqueeze(-1), 0)
        else:
            valid_flat = None

        # Enrutamiento sigmoide en FP32 estricto incluso bajo autocast BF16/FP16 (estilo DeepSeek-V3)
        amp_dev = "cuda" if x.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            router_logits = F.linear(x_flat.float(), self.router.weight.float())
        scores = torch.sigmoid(router_logits)
        scores_for_choice = scores + self.expert_bias.float()
        topk_idx = torch.topk(scores_for_choice, self.top_k, dim=-1).indices  # [N, k]
        topk_w = scores.gather(-1, topk_idx)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)

        flat_idx = topk_idx.reshape(-1)
        m = flat_idx.numel()
        _, order = torch.sort(flat_idx.to(torch.int32))
        token_order = order // self.top_k
        # token_order repite cada token k veces. Durante el entrenamiento hay que acumular en FP32.
        amp = x_flat.is_cuda and torch.is_autocast_enabled()
        x_act = x_flat
        if amp and not torch.is_grad_enabled():
            x_act = x_flat.to(torch.get_autocast_dtype("cuda"))
        gather_input = x_act.float() if torch.is_grad_enabled() else x_act
        x_sorted = gather_input.index_select(0, token_order).to(torch.get_autocast_dtype("cuda") if amp else x_act.dtype)
        # Tamaño fijo para evitar la sincronización de bincount y las formas dinámicas en compile.
        counts = flat_idx.new_zeros(self.num_experts, dtype=torch.int32)
        counts.scatter_add_(0, flat_idx, flat_idx.new_ones(1, dtype=torch.int32).expand(m))

        if self._can_use_grouped_mm(x_sorted):
            y_sorted = _dispatch_experts_grouped_mm(x_sorted, self.w_up, self.w_down, counts, self.act)
        else:
            y_sorted = _dispatch_experts_fallback(x_sorted, self.w_up, self.w_down, counts, self.act)

        # Inversión de permutación 100 % funcional; backward usa gather por order (sin index_add_ atómico).
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(m, device=order.device, dtype=order.dtype)
        y_unsorted = _BijectiveGather.apply(y_sorted, inv_order, order)
        routed = (y_unsorted.view(n, self.top_k, d) * topk_w.to(y_sorted.dtype).unsqueeze(-1)).sum(dim=1)
        routed = routed * self.routed_scale.to(routed.dtype)

        if self.shared_up is not None:
            shared = self.shared_down(self.shared_act(self.shared_up(x_act)))
            shared = shared * torch.sigmoid(self.shared_gate(x_act)).to(shared.dtype)
            out = routed + shared
        else:
            out = routed

        aux_loss = None
        expert_counts = None
        if return_stats:
            if token_weights is not None and token_weights.dtype == torch.bool:
                # La máscara de objetivos no debe alterar el enrutamiento del contexto.
                keep = token_weights.reshape(n)
                valid_flat = keep if valid_flat is None else valid_flat & keep
                token_weights = None
            if token_weights is not None:
                w_flat = token_weights.reshape(n).float()
                if valid_flat is not None:
                    w_flat = w_flat.masked_fill(~valid_flat, 0.0)
                w_sum_raw = w_flat.sum()
                has_mass = w_sum_raw > 0
                w_sum = w_sum_raw.clamp_min(1e-6)
                w_routes = w_flat[:, None].expand_as(topk_idx).reshape(-1)
                expert_counts = flat_idx.new_zeros(self.num_experts, dtype=torch.float32)
                expert_counts.scatter_add_(0, flat_idx, w_routes)
                aux_loss = router_logits.new_zeros(())
                if self.aux_loss_coef > 0:
                    norm_scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-6)
                    p_e = (norm_scores * w_flat[:, None]).sum(dim=0) / w_sum
                    f_e = expert_counts * (self.num_experts / (self.top_k * w_sum))
                    aux_loss = torch.where(has_mass, self.aux_loss_coef * (f_e * p_e).sum(), aux_loss)
                if self.z_loss_coef > 0:
                    z = router_logits.square().mean(dim=-1)
                    z_term = self.z_loss_coef * (z * w_flat).sum() / w_sum
                    aux_loss = torch.where(has_mass, aux_loss + z_term, aux_loss)
            else:
                if valid_flat is None:
                    n_valid = n
                    expert_counts = counts
                else:
                    n_valid = valid_flat.sum().clamp_min(1)
                    valid_routes = valid_flat[:, None].expand_as(topk_idx).reshape(-1)
                    expert_counts = torch.zeros_like(counts).scatter_add_(0, flat_idx, valid_routes.int())
                aux_loss = router_logits.new_zeros(())
                if self.aux_loss_coef > 0:
                    norm_scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-6)
                    if valid_flat is not None:
                        norm_scores = norm_scores * valid_flat[:, None]
                    p_e = norm_scores.sum(dim=0) / n_valid
                    f_e = expert_counts.float() * (self.num_experts / (self.top_k * n_valid))
                    aux_loss = self.aux_loss_coef * (f_e * p_e).sum()
                if self.z_loss_coef > 0:
                    # Regularización L2 centrada en 0 (apropiada para enrutamiento sigmoide sin sesgar logits a -log(E)).
                    z = router_logits.square().mean(dim=-1)
                    if valid_flat is not None:
                        z = z * valid_flat
                    aux_loss = aux_loss + self.z_loss_coef * z.sum() / n_valid

        return out.view(b, t, d), aux_loss, expert_counts


class OuroBlock(nn.Module):
    def __init__(self, cfg: OuroConfig, layer_idx: int):
        super().__init__()
        d = cfg.hidden_size
        h = cfg.num_attention_heads
        h_kv = cfg.num_key_value_heads
        hd = d // h
        kv_d = h_kv * hd
        self.heads = h
        self.num_kv_heads = h_kv
        self.kv_groups = h // h_kv
        self.head_dim = hd
        self.layer_idx = layer_idx
        self.is_global = cfg.is_global_layer(layer_idx)
        self.sliding_window = None if self.is_global else cfg.sliding_window
        self.use_canon = cfg.use_canon
        self.use_vres = cfg.use_vres and layer_idx > 0
        self.xsa = nn.Parameter(torch.full((1, h, 1, 1), -2.0))
        self.resid_dropout = cfg.resid_dropout

        self.norm1 = RMSNorm(d, cfg.rms_norm_eps)
        self.canon_attn = CausalCanon1d(d, cfg.canon_kernel) if cfg.use_canon else None
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * kv_d, bias=False)
        self.q_norm = RMSNorm(hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_norm_eps)
        self.attn_gate = nn.Linear(d, h, bias=True) if cfg.use_attn_gate else None
        self.proj = nn.Linear(d, d, bias=False)
        self.proj.init_std = 0.02 / (2 * cfg.num_hidden_layers) ** 0.5

        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, h_kv, 1, 1), -2.0))

        self.ple = nn.Embedding(cfg.vocab_size, cfg.ple_dim) if layer_idx else None
        if layer_idx:
            self.ple_proj = nn.Linear(cfg.ple_dim, kv_d, bias=False)
            self.ple_gate = nn.Parameter(torch.full((1, h_kv, 1, 1), -1.0))

        self.norm2 = RMSNorm(d, cfg.rms_norm_eps)
        self.canon_mlp = CausalCanon1d(d, cfg.canon_kernel) if cfg.use_canon else None
        self.moe = OuroMoE(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        ids_safe: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        block_mask=None,
        positions=None,
        return_stats: bool = False,
        router_token_weights: torch.Tensor | None = None,
        dropout_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        b, t, c = x.shape
        h_in = self.norm1(x)
        if self.canon_attn is not None:
            h_in = self.canon_attn(h_in, padding_mask, positions)

        q = self.q_proj(h_in).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(h_in).chunk(2, dim=-1)
        k = k.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _rotate(self.q_norm(q), cos, sin)
        k = _rotate(self.k_norm(k), cos, sin)

        if v0 is None:
            v0 = v
        elif self.use_vres:
            lam = torch.sigmoid(self.v_lambda).to(v.dtype)
            v = torch.lerp(v, v0, lam)

        if self.ple is not None:
            ple = self.ple_proj(self.ple(ids_safe)).view(b, t, self.num_kv_heads, self.head_dim)
            v = v + ple.transpose(1, 2).to(v.dtype) * self.ple_gate.sigmoid().to(v.dtype)

        if block_mask is not None:
            flex_fn, _ = _get_flex_attention_fns()
            attn = flex_fn(q, k, v, block_mask=block_mask, enable_gqa=self.kv_groups > 1)
        elif self.kv_groups > 1:
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None, enable_gqa=True
            )
        else:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None)

        # Soft-XSA: normaliza solo los H_kv cabezales y proyecta por grupo sin expandir K/V a H cabezales.
        unit_v = F.normalize(v.float(), dim=-1, eps=1e-6)
        if self.kv_groups > 1:
            attn_g = attn.view(b, self.num_kv_heads, self.kv_groups, t, self.head_dim)
            uv = unit_v.unsqueeze(2)
            xsa_w = self.xsa.sigmoid().to(attn.dtype).view(1, self.num_kv_heads, self.kv_groups, 1, 1)
            attn = (attn_g - xsa_w * (attn_g * uv).sum(-1, keepdim=True) * uv).reshape(b, self.heads, t, self.head_dim)
        else:
            attn = attn - self.xsa.sigmoid().to(attn.dtype) * (attn * unit_v).sum(-1, keepdim=True) * unit_v
        attn = attn.to(v.dtype).transpose(1, 2)
        if self.attn_gate is not None:
            attn = attn * torch.sigmoid(self.attn_gate(h_in)).to(attn.dtype).unsqueeze(-1)
        attn_out = self.proj(attn.reshape(b, t, c))
        attn_out = _dynamic_dropout(attn_out, self.resid_dropout, dropout_scale, self.training)
        x = x + attn_out

        m_in = self.norm2(x)
        if self.canon_mlp is not None:
            m_in = self.canon_mlp(m_in, padding_mask, positions)
        moe_out, aux_loss, expert_counts = self.moe(
            m_in, padding_mask=padding_mask, return_stats=return_stats, token_weights=router_token_weights
        )
        moe_out = _dynamic_dropout(moe_out, self.resid_dropout, dropout_scale, self.training)
        x = x + moe_out
        return x, v0, aux_loss, expert_counts


class MorphEmbed(nn.Module):
    """Los mapas se construyen una vez en train.py y viajan en el state_dict."""

    def __init__(self, cfg):
        super().__init__()
        self.register_buffer("canon_id", torch.arange(cfg.vocab_size))
        self.register_buffer("morph_ngrams", torch.zeros(cfg.vocab_size, 48, dtype=torch.long))
        self.table = nn.EmbeddingBag(cfg.morph_buckets, cfg.ple_dim, mode="mean", padding_idx=0)
        self.proj = nn.Linear(cfg.ple_dim, cfg.hidden_size, bias=False)

    def forward(self, grams):
        return self.proj(self.table(grams.flatten(0, 1))).view(*grams.shape[:2], -1)


class LexicalMemory(nn.Module):
    """Banco único de contextos crudos, canónicos, discontinuos y afijos."""

    def __init__(self, cfg):
        super().__init__()
        buckets, lexical_dim = cfg.lexical_buckets, cfg.lexical_dim
        num_hashes = cfg.lexical_num_hashes
        self.specs = ("raw2", "raw3", "canon2", "canon3", "canon4", "prefix", "suffix")
        if cfg.lexical_skip_bigram:
            self.specs += ("skip2",)
        self.orders = (2, 3, 2, 3, 4, 1, 1) + ((3,) if cfg.lexical_skip_bigram else ())
        self.buckets = buckets
        self.lexical_dim = lexical_dim
        self.num_hashes = num_hashes
        self.head_dim = lexical_dim // num_hashes
        self.dropout = cfg.lexical_dropout
        self.tables = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in self.specs:
            emb = nn.Embedding(buckets * num_hashes, self.head_dim)
            emb.init_std = 0.1
            self.tables.append(emb)
            self.norms.append(RMSNorm(self.head_dim, cfg.rms_norm_eps))

        total_w = len(self.specs) * lexical_dim
        self.gate_proj = nn.Linear(cfg.hidden_size, total_w, bias=False)
        self.proj = nn.Linear(total_w, cfg.hidden_size, bias=False)
        self.proj.init_std = 0.001

    def compute_hash_indices(self, ids, canon, grams):
        def shifts(x):
            padded = F.pad(x, (3, 0))
            return [padded[:, i:i + x.size(1)] for i in range(4)]

        raw, norm = shifts(ids), shifts(canon)
        fields = [raw[-2:], raw[-3:], norm[-2:], norm[-3:], norm,
                  [grams[..., 0], grams[..., 1]], [grams[..., 2], grams[..., 3]]]
        if "skip2" in self.specs:
            fields.append([raw[-3], raw[-1]])
        out = []
        for spec, field in zip(self.specs, fields):
            hashes = []
            for h in range(self.num_hashes):
                mults = _LEXICAL_PRIMES_IN[h]["skip2" if spec == "skip2" else len(field)]
                idx = sum(x * m for x, m in zip(field, mults))
                hashes.append((idx & (self.buckets - 1)) + h * self.buckets)
            out.append(hashes[0] if self.num_hashes == 1 else torch.stack(hashes, dim=-1))
        return out

    def forward(self, ids, canon, grams, positions, query, staged_tables, dropout_scale):
        need_hashes = staged_tables is None or any(entry is None for entry in staged_tables)
        raw_indices = self.compute_hash_indices(ids, canon, grams) if need_hashes else None
        feats = []
        for idx_t, (spec, table, norm) in enumerate(zip(self.specs, self.tables, self.norms)):
            stage_entry = staged_tables[idx_t] if staged_tables is not None else None
            if stage_entry is not None:
                idx, w_stage = stage_entry
                emb = F.embedding(idx, w_stage)
            else:
                emb = table(raw_indices[idx_t])
            val = norm(emb)
            if self.num_hashes > 1:
                val = val.flatten(-2)
            valid = positions >= self.orders[idx_t] - 1
            if spec in ("prefix", "suffix"):
                valid = valid & grams[..., 0 if spec == "prefix" else 2].ne(0)
            val = val.masked_fill(~valid.unsqueeze(-1), 0)
            feats.append(val)

        feat = torch.cat(feats, dim=-1)
        feat = feat * torch.sigmoid(self.gate_proj(query)).to(feat.dtype)
        feat = _dynamic_dropout(feat, self.dropout, dropout_scale, self.training)
        return self.proj(feat)


class CausalDeltaReadout(nn.Module):
    """Recupera el error de predicción de la continuación j+1 para claves j < t."""

    def __init__(self, d, rank):
        super().__init__()
        self.query = nn.Linear(d, rank, bias=False)
        self.key_pred = nn.Linear(d, 2 * rank, bias=False)
        self.value = nn.Linear(d, rank, bias=False)
        self.out = nn.Linear(rank, d, bias=False)
        self.out.init_std = 0.001

    def forward(self, x, mid, allowed, diag=None):
        key, pred = self.key_pred(mid).chunk(2, -1)
        delta = F.pad(self.value(x[:, 1:]), (0, 0, 0, 1)) - pred
        # Garantiza al menos una clave activa (diagonal) en posiciones sin predecesor para evitar NaN en CUDA SDPA.
        has_prev = allowed.any(dim=-1)
        if diag is None:
            diag = torch.eye(x.size(1), device=x.device, dtype=torch.bool)
        mask = allowed | (~has_prev.unsqueeze(-1) & diag)
        read = F.scaled_dot_product_attention(
            self.query(x)[:, None], key[:, None], delta[:, None], attn_mask=mask[:, None]
        ).squeeze(1)
        read = read.masked_fill(~has_prev.unsqueeze(-1), 0)
        return x + self.out(read)


class CopyAbstain(nn.Module):
    """Mezcla generador y ramas según confianza, acuerdo y soporte local."""

    def __init__(self, d, branches):
        super().__init__()
        self.context = nn.Linear(d, branches + 1)
        self.context.init_std = 0.0
        self.context.bias_init = (2.0,) + (-0.5,) * branches
        self.stats = nn.Linear(3, 1, bias=False)

    def forward(self, x, confidence, agreement, support):
        logits = F.linear(x, self.context.weight.float(), self.context.bias.float())
        features = torch.stack((confidence[..., None].expand_as(support), agreement, support.log1p()), -1)
        adjusted = logits[..., 1:] + F.linear(features, self.stats.weight.float()).squeeze(-1)
        return torch.cat((logits[..., :1], adjusted), -1).softmax(-1)[..., 1:] * 0.9999


class CausalCopy(nn.Module):
    """Punteros + descuento absoluto por continuación distinta con retroceso al generador."""

    def __init__(self, cfg):
        super().__init__()
        d, r, h = cfg.hidden_size, cfg.copy_dim, cfg.copy_heads
        self.heads, self.width = h, r // h
        self.max_suffix = cfg.copy_max_suffix
        self.query = nn.Linear(d, r, bias=False)
        self.keys = nn.Linear(d, r - self.width, bias=False)
        self.induction = nn.Linear(d, self.width, bias=False)
        self.recency = nn.Parameter(torch.linspace(-2, 0, h))
        self.discount = nn.Parameter(torch.zeros(self.max_suffix + 1))
        self.gate = CopyAbstain(d, h + self.max_suffix + 1)

    def suffix_matches(self, ids, canon, candidates):
        # Columnas j representan tokens observados, precedidos por el contexto que termina en j-1.
        for tokens, order in ((ids, self.max_suffix), (canon, 1)):
            same = (tokens[:, :, None] == F.pad(tokens[:, :-1], (1, 0), value=-1)[:, None, :]) & candidates
            match = same
            for k in range(order):
                if k:
                    match = same & F.pad(match[:, :-1, :-1], (1, 0, 1, 0))
                yield match

    def forward(self, x, mid, ids, canon, allowed, logp, confidence, targets=None):
        b, t = ids.shape
        # FP32 también al cargar el checkpoint en BF16.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q = F.linear(x.float(), self.query.weight.float()).view(b, t, self.heads, self.width)
            semantic = F.linear(x.float(), self.keys.weight.float())
            induction = F.linear(mid.float(), self.induction.weight.float())
            keys = torch.cat((semantic, F.pad(induction[:, :-1], (0, 0, 1, 0))), -1).view_as(q)
            scores = q.transpose(1, 2) @ keys.transpose(1, 2).transpose(-1, -2) * self.width**-0.5
            pos = torch.arange(t, device=x.device)
            dist = (pos[:, None] - pos).clamp_min(1).float().log()
            scores = scores - F.softplus(self.recency.float())[None, :, None, None] * dist
            candidates = F.pad(allowed[:, :, :-1], (1, 0))
            mask = torch.cat((allowed[:, None].expand(-1, self.heads - 1, -1, -1), candidates[:, None]), 1)
            pointers = scores.masked_fill(~mask, -torch.inf)
            # Votar antes del softmax evita elegir una columna enmascarada si toda la masa va al nulo.
            votes = [ids.gather(1, idx) for idx in pointers.argmax(-1).unbind(1)]
            # La columna nula evita softmax de una fila vacía y devuelve masa al LM.
            p_full = F.pad(pointers, (0, 1)).softmax(-1)
            pointers = p_full[..., :-1]
            p_mass = (1.0 - p_full[..., -1]).transpose(1, 2)
            support = [allowed.sum(-1, keepdim=True).float().expand(-1, -1, self.heads)]
            if targets is not None:
                # Ruta target-only (entrenamiento): reduce los 7 sufijos en no_grad a [B, T, S] sin guardar [B, T, T].
                with torch.no_grad():
                    is_target = ids[:, None, :] == targets[..., None]
                    same_token = ids[:, :, None] == ids[:, None, :]
                    s_counts, s_uniqs, s_hit_counts, s_hit_uniqs = [], [], [], []
                    for match in self.suffix_matches(ids, canon, candidates):
                        # Para el token j, buscar ocurrencias anteriores hasta j-1 del mismo contexto + token.
                        seen = (match[:, :-1] & same_token[:, 1:]).any(-1)
                        first = F.pad(~seen, (1, 0))
                        cnt = match.sum(-1, dtype=torch.float32)
                        uniq = (match & first[:, None, :]).sum(-1, dtype=torch.float32)
                        hit = match & is_target
                        h_cnt = hit.sum(-1, dtype=torch.float32)
                        h_uniq = (hit & first[:, None, :]).sum(-1, dtype=torch.float32)
                        s_counts.append(cnt)
                        s_uniqs.append(uniq)
                        s_hit_counts.append(h_cnt)
                        s_hit_uniqs.append(h_uniq)
                        support.append(cnt.unsqueeze(-1))
                        votes.append(ids.gather(1, match.byte().argmax(-1)))
                    s_count_t = torch.stack(s_counts, dim=-1)
                    s_uniq_t = torch.stack(s_uniqs, dim=-1)
                    s_hcnt_t = torch.stack(s_hit_counts, dim=-1)
                    s_huniq_t = torch.stack(s_hit_uniqs, dim=-1)
                    support_t = torch.cat(support, -1)
                    votes_t = torch.stack(votes, -1).masked_fill(support_t == 0, -1)
                    agreement = ((votes_t[..., None] == votes_t.unsqueeze(-2)) & (votes_t[..., None] >= 0)).float().mean(-1)
                gates = self.gate(x.float(), confidence, agreement, support_t)
                g_ptr = gates[..., :self.heads]
                g_suf = gates[..., self.heads:]
                disc = self.discount.float().sigmoid()
                suf_scale = g_suf / s_count_t.clamp_min(1.0)
                total_mass = (g_ptr * p_mass).sum(-1) + (suf_scale * (s_count_t - disc * s_uniq_t)).sum(-1)
                base = (1.0 - total_mass).clamp_min(1e-8)
                p_hit = (pointers * is_target[:, None]).sum(-1).transpose(1, 2)
                copied = (g_ptr * p_hit).sum(-1) + (suf_scale * (s_hcnt_t - disc * s_huniq_t)).sum(-1)
                return (logp.exp() * base + copied).clamp_min(1e-30).log()

            suffixes = []
            same_token = ids[:, :, None] == ids[:, None, :]
            for match in self.suffix_matches(ids, canon, candidates):
                # Para el token j, buscar ocurrencias anteriores hasta j-1 del mismo contexto + token.
                seen = (match[:, :-1] & same_token[:, 1:]).any(-1)
                first = F.pad(~seen, (1, 0))
                count = match.sum(-1, keepdim=True).float()
                suffixes.append((match, first, count))
                support.append(count)
                votes.append(ids.gather(1, match.byte().argmax(-1)))
            support_t = torch.cat(support, -1)
            votes_t = torch.stack(votes, -1).masked_fill(support_t == 0, -1)
            agreement = ((votes_t[..., None] == votes_t.unsqueeze(-2)) & (votes_t[..., None] >= 0)).float().mean(-1)
            gates = self.gate(x.float(), confidence, agreement, support_t)
            mass = (pointers * gates[..., :self.heads].transpose(1, 2).unsqueeze(-1)).sum(1)
            disc = self.discount.float().sigmoid()
            for i, (match, first, count) in enumerate(suffixes):
                # (c(contexto, token) - D_k) / c(contexto), descontando solo la primera aparición.
                scale = gates[..., self.heads + i, None] / count.clamp_min(1)
                mass = mass + scale * match * (1 - disc[i] * first[:, None])
            base = (1 - mass.sum(-1)).clamp_min(1e-8)
            probs = logp.exp() * base.unsqueeze(-1)
            probs.scatter_add_(2, ids.clamp_min(0)[:, None].expand_as(mass), mass)
            return probs.clamp_min(1e-30).log()


class _TargetLogProbFn(torch.autograd.Function):
    """Calcula log_softmax(logits.float())[target] en FP32 sin guardar [N, V] FP32 ni recomputar lm_head."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = logits.size(0)
        valid = targets.ne(-100)
        safe_t = targets.masked_fill(~valid, 0)
        # Separar el máximo del logaritmo evita perder log(p) al restar dos logits grandes.
        chunk = max(n, 1) if torch.compiler.is_compiling() else 2048
        peak = logits.new_empty(n, dtype=torch.float32)
        log_z = torch.empty_like(peak)
        logp = torch.empty_like(peak)
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            x = logits[sl].float()
            peak[sl] = x.amax(dim=-1)
            shifted = x - peak[sl, None]
            log_z[sl] = shifted.exp().sum(dim=-1).log()
            tgt = shifted.gather(-1, safe_t[sl, None]).squeeze(-1)
            logp[sl] = (tgt - log_z[sl]).masked_fill(~valid[sl], 0.0)
        ctx.save_for_backward(logits, peak, log_z, logp, safe_t, valid)
        return logp, -log_z, peak + log_z

    @staticmethod
    def backward(ctx, grad_logp, grad_conf, grad_z):
        logits, peak, log_z, logp, safe_t, valid = ctx.saved_tensors
        n = logits.size(0)
        chunk = max(n, 1) if torch.compiler.is_compiling() else 2048
        g_eff = grad_logp.float().masked_fill(~valid, 0.0)
        target_grad = -torch.expm1(logp) * g_eff
        grad_logits = torch.empty_like(logits)
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            probs = (logits[sl].float() - peak[sl, None] - log_z[sl, None]).exp()
            dl = -probs * g_eff[sl, None]
            dl.scatter_(-1, safe_t[sl, None], target_grad[sl, None])
            dl += probs * (grad_z[sl] - grad_conf[sl])[:, None]
            dl.scatter_add_(-1, logits[sl].argmax(-1, keepdim=True), grad_conf[sl, None])
            dl = dl.masked_fill(~valid[sl, None], 0).to(logits.dtype)
            grad_logits[sl] = dl
        return grad_logits, None


class OuroForCausalLM(PreTrainedModel):
    config_class = OuroConfig
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    def __init__(self, config: OuroConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.morph = MorphEmbed(config)
        self.lexical_in = LexicalMemory(config)
        self.logit_calib = nn.Parameter(torch.zeros(()))
        self.delta = CausalDeltaReadout(config.hidden_size, 32)
        self.layers = nn.ModuleList(OuroBlock(config, i) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if not config.tie_word_embeddings:
            self.lm_head.init_std = 0.005
        self.copy_head = CausalCopy(config) if config.use_copy else None

        self.half_layers = config.num_hidden_layers // 2
        if config.use_unet_skip and self.half_layers > 0:
            self.skip_weights = nn.Parameter(torch.zeros(self.half_layers, config.hidden_size))
        else:
            self.skip_weights = None

        if config.use_x0_res and config.num_hidden_layers > 1:
            self.resid_lambdas = nn.Parameter(torch.ones(config.num_hidden_layers - 1, config.hidden_size))
            self.x0_lambdas = nn.Parameter(torch.zeros(config.num_hidden_layers - 1, config.hidden_size))
        else:
            self.resid_lambdas = None
            self.x0_lambdas = None

        cos, sin = self._make_rope_cache(config.max_position_embeddings, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("_dropout_scale", torch.ones((), dtype=torch.float32), persistent=False)
        self.register_buffer("z_loss_coef", torch.zeros((), dtype=torch.float32), persistent=False)
        self.post_init()

    def set_dropout_scale(self, scale: float) -> None:
        """Actualiza in-place el escalar 0-D de dropout (0..1) sin provocar recompilaciones."""
        self._dropout_scale.fill_(max(0.0, min(1.0, float(scale))))

    def _make_rope_cache(self, length, device):
        return _rope_cache(
            length, self.config.hidden_size // self.config.num_attention_heads, self.config.rope_theta, device
        )

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=getattr(module, "init_std", 0.02))
            if module.bias is not None:
                bias_init = getattr(module, "bias_init", 0.0)
                if isinstance(bias_init, (tuple, list)):
                    if not module.bias.is_meta:
                        with torch.no_grad():
                            module.bias.copy_(
                                torch.as_tensor(bias_init, device=module.bias.device, dtype=module.bias.dtype)
                            )
                else:
                    nn.init.constant_(module.bias, bias_init)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=getattr(module, "init_std", 0.02))
        elif isinstance(module, OuroMoE):
            nn.init.normal_(module.w_up, mean=0.0, std=0.02)
            nn.init.normal_(module.w_down, mean=0.0, std=module.down_init_std)
            nn.init.ones_(module.routed_scale)
            module.expert_bias.zero_()
        elif isinstance(module, nn.EmbeddingBag):
            nn.init.normal_(module.weight, std=0.1)
            with torch.no_grad():
                module.weight[0].zero_()
        elif module is self:
            self.rope_cos, self.rope_sin = self._make_rope_cache(self.config.max_position_embeddings, self.rope_cos.device)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_router_stats: bool = False,
        next_token_ids: torch.Tensor | None = None,
        row_weights: torch.Tensor | None = None,
        router_weights: torch.Tensor | None = None,
        dropout_scale: torch.Tensor | None = None,
        lexical_stage: tuple | None = None,
        block_masks: tuple | None = None,
        **kwargs,
    ) -> OuroCausalLMOutput:
        """Con next_token_ids ya desplazados [B,T], calcula solo la pérdida de entrenamiento."""
        if next_token_ids is not None and (labels is not None or next_token_ids.shape != input_ids.shape):
            raise ValueError("next_token_ids debe coincidir con input_ids y excluye labels")
        if row_weights is not None and (next_token_ids is None or row_weights.shape != input_ids.shape[:1]):
            raise ValueError("row_weights requiere next_token_ids y un peso por fila")
        if router_weights is not None and (next_token_ids is None or router_weights.shape != input_ids.shape[:1]):
            raise ValueError("router_weights requiere next_token_ids y un peso por fila")
        t = input_ids.shape[1]
        if t > self.rope_cos.shape[0] or self.rope_cos.device != input_ids.device:
            cos, sin = self._make_rope_cache(t, input_ids.device)
        else:
            cos, sin = self.rope_cos[:t], self.rope_sin[:t]

        padding_mask = None
        has_padding = attention_mask is not None
        ids = input_ids.long()
        if has_padding:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask debe tener forma [batch, tiempo]")
            valid = attention_mask.to(device=ids.device, dtype=torch.bool)
            padding_mask = ~valid.unsqueeze(-1)
            ids = ids.masked_fill(~valid, -1)
        ids_safe = ids.masked_fill(~valid, 0) if has_padding else ids
        positions = document_positions(ids, self.config.eos_token_id)
        pos = torch.arange(t, device=ids.device)
        distance = pos[:, None] - pos
        diag = distance == 0
        same_doc = (distance >= 0) & (distance <= positions[..., None])
        if has_padding:
            same_doc = same_doc & valid[:, None, :]
        allowed = same_doc & (distance > 0)
        use_flex = block_masks is not None and not has_padding
        if use_flex:
            global_bm, swa_bm = block_masks
            global_attn_mask = None
            swa_attn_mask = None
        else:
            global_bm = swa_bm = None
            # En filas de padding (~valid), habilita la diagonal para evitar softmax de filas vacías (NaN en CUDA).
            pad_diag = (~valid.unsqueeze(-1) & diag) if has_padding else None
            global_attn_mask = (same_doc | pad_diag)[:, None] if has_padding else same_doc[:, None]
            win = self.config.sliding_window
            if win is not None and win < t:
                swa_doc = same_doc & (distance < win)
                swa_attn_mask = (swa_doc | pad_diag)[:, None] if has_padding else swa_doc[:, None]
            else:
                swa_attn_mask = global_attn_mask
        canon = self.morph.canon_id[ids_safe]
        grams = self.morph.morph_ngrams[ids_safe]
        token_emb = self.embed_tokens(ids_safe) + self.morph(grams)
        if token_emb.device.type == "cuda" and torch.is_autocast_enabled():
            rot_dtype = (
                torch.get_autocast_dtype("cuda")
                if hasattr(torch, "get_autocast_dtype")
                else torch.get_autocast_gpu_dtype()
            )
        else:
            rot_dtype = token_emb.dtype
        cos, sin = cos.to(rot_dtype), sin.to(rot_dtype)

        cos, sin = cos[positions][:, None], sin[positions][:, None]
        drop_scale = self._dropout_scale if dropout_scale is None else dropout_scale
        x = token_emb + self.lexical_in(ids_safe, canon, grams, positions, token_emb, lexical_stage, drop_scale)
        router_tok_w = None
        if next_token_ids is not None:
            if has_padding:
                next_token_ids = next_token_ids.masked_fill(~valid, -100)
            keep = next_token_ids.ne(-100)
            if output_router_stats:
                router_tok_w = keep if router_weights is None else torch.where(keep, router_weights.float()[:, None], 0.0)
        x0 = x
        v0 = None
        skips: list[torch.Tensor] = []
        aux_losses: list[torch.Tensor] = []
        all_counts: list[torch.Tensor] = []

        for i, layer in enumerate(self.layers):
            if self.resid_lambdas is not None and i > 0:
                r = self.resid_lambdas[i - 1].to(x.dtype)
                a = self.x0_lambdas[i - 1].to(x.dtype)
                x = torch.addcmul(x * r, a, x0)
            if self.skip_weights is not None and i >= self.half_layers:
                s_idx = i - self.half_layers
                if s_idx < len(skips):
                    x = torch.addcmul(x, self.skip_weights[s_idx].to(x.dtype), skips[-(s_idx + 1)])
            layer_bm = (global_bm if (layer.is_global or swa_bm is None) else swa_bm) if use_flex else None
            layer_mask = None if use_flex else (global_attn_mask if layer.is_global else swa_attn_mask)
            x, v0, layer_aux, layer_counts = layer(
                x,
                cos,
                sin,
                v0,
                ids_safe=ids_safe,
                padding_mask=padding_mask,
                attn_mask=layer_mask,
                block_mask=layer_bm,
                positions=positions,
                return_stats=output_router_stats,
                router_token_weights=router_tok_w,
                dropout_scale=drop_scale,
            )
            if i == max(self.half_layers - 1, 0):
                mid = x
            if output_router_stats:
                if layer_aux is not None:
                    aux_losses.append(layer_aux)
                if layer_counts is not None:
                    all_counts.append(layer_counts)
            if self.skip_weights is not None and i < self.half_layers:
                skips.append(x)

        x = self.norm(x)
        x = self.delta(x, mid, allowed, diag=diag) * self.logit_calib.exp().to(x.dtype)
        loss = None
        if next_token_ids is not None:
            logp, confidence, log_z = _TargetLogProbFn.apply(
                self.lm_head(x.flatten(0, 1)), next_token_ids.reshape(-1)
            )
            logp = logp.view_as(ids)
            if self.copy_head is not None:
                logp = self.copy_head(x, mid, ids, canon, allowed, logp, confidence.view_as(ids), next_token_ids)
            tok_nll = (-logp + self.z_loss_coef * log_z.view_as(ids).square()).masked_fill(~keep, 0)
            nll, counts = tok_nll.sum(1), keep.sum(1)
            if row_weights is not None:
                nll, counts = nll * row_weights, counts * row_weights
            loss = nll.sum() / counts.sum().clamp_min(1e-6)
            logits = None
        else:
            logits = F.log_softmax(self.lm_head(x).float(), dim=-1)
            if self.copy_head is not None:
                logits = self.copy_head(x, mid, ids, canon, allowed, logits, logits.max(-1).values)
            if labels is not None:
                targets = labels[:, 1:]
                if has_padding:
                    targets = targets.masked_fill(~(valid[:, :-1] & valid[:, 1:]), -100)
                nll = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
                loss = nll / targets.ne(-100).sum().clamp_min(1)

        aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        expert_counts = torch.stack(all_counts, dim=0) if all_counts else None
        return OuroCausalLMOutput(loss=loss, logits=logits, aux_loss=aux_loss, expert_counts=expert_counts)


def count_params(model: nn.Module) -> int:
    # parameters() ya deduplica pesos compartidos, incluso en meta.
    return sum(p.numel() for p in model.parameters())
