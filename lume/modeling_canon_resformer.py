"""Canon-ResFormer: Transformer causal minimalista con Canon Conv1d (k=4),
Value Residual (v_0), puerta de salida por cabeza (SDPA), residual x_0 y U-Net skips simétricos.

Autocontenido para entrenamiento y carga directa en Hugging Face / lm-eval
con trust_remote_code=True.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class CanonResFormerConfig(PretrainedConfig):
    model_type = "canon_resformer"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 2048,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        canon_kernel: int = 4,
        use_canon: bool = True,
        use_vres: bool = True,
        use_unet_skip: bool = True,
        use_x0_res: bool = True,
        use_attn_gate: bool = True,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.canon_kernel = canon_kernel
        self.use_canon = use_canon
        self.use_vres = use_vres
        self.use_unet_skip = use_unet_skip
        self.use_x0_res = use_x0_res
        self.use_attn_gate = use_attn_gate
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )


def _rope_cache(length: int, head_dim: int, theta: float, device: torch.device):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    ang = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if cos.dtype != x.dtype:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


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


class CausalCanon1d(nn.Module):
    """Convolución causal depthwise residual (k=4) para mezclar subtokens locales."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=False)
        # Inicialización identidad causal: peso 1 en t, 0 en t-1..t-k+1 (arranque neutro)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if padding_mask is not None:
            x = x.masked_fill(padding_mask, 0)
        # Pad solo a la izquierda en [B,T,C]. El filtro 1×k conserva channels_last y los pesos Conv1d.
        x = F.pad(x, (0, 0, self.k - 1, 0))
        y = F.conv2d(x.transpose(1, 2).unsqueeze(2), self.conv.weight.unsqueeze(2), groups=self.conv.groups)
        return y.squeeze(2).transpose(1, 2)


class CanonBlock(nn.Module):
    def __init__(self, cfg: CanonResFormerConfig, layer_idx: int):
        super().__init__()
        d = cfg.hidden_size
        h = cfg.num_attention_heads
        hd = d // h
        self.heads = h
        self.head_dim = hd
        self.layer_idx = layer_idx
        self.use_canon = cfg.use_canon
        self.use_vres = cfg.use_vres and layer_idx > 0

        self.norm1 = RMSNorm(d, cfg.rms_norm_eps)
        self.canon_attn = CausalCanon1d(d, cfg.canon_kernel) if cfg.use_canon else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_norm_eps)
        # Puerta escalar por cabeza sobre la salida de SDPA (elimina sumideros de atención)
        self.attn_gate = nn.Linear(d, h, bias=True) if cfg.use_attn_gate else None
        self.proj = nn.Linear(d, d, bias=False)

        if self.use_vres:
            # Mezcla aprendible por cabeza entre v_l y v_0 (arranca en sigmoid(-2) ~ 0.12)
            self.v_lambda = nn.Parameter(torch.full((1, h, 1, 1), -2.0))

        self.norm2 = RMSNorm(d, cfg.rms_norm_eps)
        self.canon_mlp = CausalCanon1d(d, cfg.canon_kernel) if cfg.use_canon else None
        self.gate = nn.Linear(d, cfg.intermediate_size, bias=False)
        self.up = nn.Linear(d, cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, d, bias=False)
        # HF puede omitir _init_weights en bloques sin parámetros directos.
        self.proj.init_std = self.down.init_std = 0.02 / (2 * cfg.num_hidden_layers) ** 0.5

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        h_in = self.norm1(x)
        if self.canon_attn is not None:
            h_in = self.canon_attn(h_in, padding_mask)

        q, k, v = self.qkv(h_in).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)

        q = _rotate(self.q_norm(q), cos, sin)
        k = _rotate(self.k_norm(k), cos, sin)

        if v0 is None:
            v0 = v
        elif self.use_vres:
            lam = torch.sigmoid(self.v_lambda).to(v.dtype)
            v = torch.lerp(v, v0, lam)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None)
        attn = attn.transpose(1, 2)
        if self.attn_gate is not None:
            attn = attn * torch.sigmoid(self.attn_gate(h_in)).to(attn.dtype).unsqueeze(-1)
        x = x + self.proj(attn.reshape(b, t, c))

        m_in = self.norm2(x)
        if self.canon_mlp is not None:
            m_in = self.canon_mlp(m_in, padding_mask)
        x = x + self.down(F.silu(self.gate(m_in)) * self.up(m_in))
        return x, v0


class CanonResFormerForCausalLM(PreTrainedModel):
    config_class = CanonResFormerConfig
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    def __init__(self, config: CanonResFormerConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(CanonBlock(config, i) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.half_layers = config.num_hidden_layers // 2
        if config.use_unet_skip and self.half_layers > 0:
            self.skip_weights = nn.Parameter(torch.zeros(self.half_layers))
        else:
            self.skip_weights = None

        if config.use_x0_res and config.num_hidden_layers > 1:
            # Escalado residual y atajo ligero desde el embedding inicial x_0 (neutro en t=0)
            self.resid_lambdas = nn.Parameter(torch.ones(config.num_hidden_layers - 1))
            self.x0_lambdas = nn.Parameter(torch.zeros(config.num_hidden_layers - 1))
        else:
            self.resid_lambdas = None
            self.x0_lambdas = None

        cos, sin = self._make_rope_cache(config.max_position_embeddings, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.post_init()

    def _make_rope_cache(self, length, device):
        return _rope_cache(
            length, self.config.hidden_size // self.config.num_attention_heads, self.config.rope_theta, device
        )

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=getattr(module, "init_std", 0.02))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif module is self:
            # Transformers 5 materializa vacíos los buffers no persistentes al cargar desde meta.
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
        **kwargs,
    ) -> CausalLMOutputWithPast:
        t = input_ids.shape[1]
        if t > self.rope_cos.shape[0]:
            cos, sin = self._make_rope_cache(t, input_ids.device)
        else:
            cos, sin = self.rope_cos[:t], self.rope_sin[:t]

        x = self.embed_tokens(input_ids)
        if x.device.type == "cuda" and torch.is_autocast_enabled():
            rot_dtype = (
                torch.get_autocast_dtype("cuda")
                if hasattr(torch, "get_autocast_dtype")
                else torch.get_autocast_gpu_dtype()
            )
        else:
            rot_dtype = x.dtype
        cos, sin = cos.to(rot_dtype), sin.to(rot_dtype)

        padding_mask = attn_mask = None
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask debe tener forma [batch, tiempo]")
            valid = attention_mask.to(device=x.device, dtype=torch.bool)
            padding_mask = ~valid.unsqueeze(-1)
            causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
            # Las consultas de padding pueden verse a sí mismas para evitar filas vacías.
            attn_mask = valid[:, None, None, :] & causal
            attn_mask.diagonal(dim1=-2, dim2=-1).fill_(True)
        x0 = x
        v0 = None
        skips: list[torch.Tensor] = []

        for i, layer in enumerate(self.layers):
            if self.resid_lambdas is not None and i > 0:
                r = self.resid_lambdas[i - 1].to(x.dtype)
                a = self.x0_lambdas[i - 1].to(x.dtype)
                x = torch.addcmul(x * r, a, x0)
            if self.skip_weights is not None and i >= self.half_layers:
                s_idx = i - self.half_layers
                if s_idx < len(skips):
                    x = torch.addcmul(x, self.skip_weights[s_idx].to(x.dtype), skips[-(s_idx + 1)])
            x, v0 = layer(x, cos, sin, v0, padding_mask, attn_mask)
            if self.skip_weights is not None and i < self.half_layers:
                skips.append(x)

        logits = self.lm_head(self.norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def count_params(model: nn.Module) -> int:
    # Cuenta parámetros únicos (evita doble conteo si lm_head comparte peso con embed_tokens)
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    return total
