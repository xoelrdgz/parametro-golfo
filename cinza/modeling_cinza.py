"""Cinza: Transformer causal con GQA, Canon, memoria léxica con compuerta y copia probabilística.

Autocontenido para entrenamiento y carga directa en Hugging Face / lm-eval
con trust_remote_code=True.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class CinzaConfig(PretrainedConfig):
    model_type = "cinza"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 16,
        num_attention_heads: int = 10,
        num_key_value_heads: int | None = None,
        intermediate_size: int = 1792,
        lexical_buckets: int = 262144,
        lexical_dim: int = 48,
        copy_dim: int = 64,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        canon_kernel: int = 4,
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
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads // 2 if num_attention_heads % 2 == 0 else num_attention_heads
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size debe ser múltiplo de num_attention_heads")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads debe ser múltiplo de num_key_value_heads")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.lexical_buckets = lexical_buckets
        self.lexical_dim = lexical_dim
        self.copy_dim = copy_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.canon_kernel = canon_kernel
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
    def __init__(self, cfg: CinzaConfig, layer_idx: int):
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
        self.use_canon = cfg.use_canon
        self.use_vres = cfg.use_vres and layer_idx > 0

        self.norm1 = RMSNorm(d, cfg.rms_norm_eps)
        self.canon_attn = CausalCanon1d(d, cfg.canon_kernel) if cfg.use_canon else None
        # q_proj y kv_proj fusionado permiten GQA con ortogonalización Muon separada (chunks=2 en kv_proj).
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * kv_d, bias=False)
        self.q_norm = RMSNorm(hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_norm_eps)
        # Puerta escalar por cabeza sobre la salida de SDPA (elimina sumideros de atención)
        self.attn_gate = nn.Linear(d, h, bias=True) if cfg.use_attn_gate else None
        self.proj = nn.Linear(d, d, bias=False)

        if self.use_vres:
            # Mezcla aprendible por cabeza KV entre v_l y v_0 (arranca en sigmoid(-2) ~ 0.12)
            self.v_lambda = nn.Parameter(torch.full((1, h_kv, 1, 1), -2.0))

        self.norm2 = RMSNorm(d, cfg.rms_norm_eps)
        self.canon_mlp = CausalCanon1d(d, cfg.canon_kernel) if cfg.use_canon else None
        # gate_up fusionado reduce a 1 GEMM la entrada del SwiGLU (chunks=2 en Muon).
        self.gate_up = nn.Linear(d, 2 * cfg.intermediate_size, bias=False)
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

        if self.kv_groups > 1:
            # Expansión explícita: garantiza backend rápido (MemEfficient/Flash) también en T4 CC 7.5.
            k_attn = k.unsqueeze(2).expand(b, self.num_kv_heads, self.kv_groups, t, self.head_dim).reshape(
                b, self.heads, t, self.head_dim
            )
            v_attn = v.unsqueeze(2).expand(b, self.num_kv_heads, self.kv_groups, t, self.head_dim).reshape(
                b, self.heads, t, self.head_dim
            )
        else:
            k_attn, v_attn = k, v

        attn = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, is_causal=attn_mask is None)
        attn = attn.transpose(1, 2)
        if self.attn_gate is not None:
            attn = attn * torch.sigmoid(self.attn_gate(h_in)).to(attn.dtype).unsqueeze(-1)
        x = x + self.proj(attn.reshape(b, t, c))

        m_in = self.norm2(x)
        if self.canon_mlp is not None:
            m_in = self.canon_mlp(m_in, padding_mask)
        g, u = self.gate_up(m_in).chunk(2, dim=-1)
        x = x + self.down(F.silu(g) * u)
        return x, v0


class LexicalMemory(nn.Module):
    """Memoria léxica dispersa (bigramas/trigramas) con RMSNorm y compuerta condicionada al token.

    El índice -1 en la entrada indica padding.
    """

    def __init__(self, cfg: CinzaConfig):
        super().__init__()
        w = cfg.lexical_dim
        self.bigram = nn.Embedding(cfg.lexical_buckets, w)
        self.trigram = nn.Embedding(cfg.lexical_buckets, w)
        # Escala inicial O(0.1) emparejada con RMSNorm y lr_lexical elevado en AdamW.
        self.bigram.init_std = 0.1
        self.trigram.init_std = 0.1
        self.bi_norm = RMSNorm(w, cfg.rms_norm_eps)
        self.tri_norm = RMSNorm(w, cfg.rms_norm_eps)
        # Filtro por canal dependiente del embedding del token actual para desambiguar colisiones.
        self.gate_proj = nn.Linear(cfg.hidden_size, 2 * w, bias=False)
        self.proj = nn.Linear(2 * w, cfg.hidden_size, bias=False)
        self.proj.init_std = 0.001

    def forward(self, ids: torch.Tensor, token_emb: torch.Tensor, has_padding: bool = True) -> torch.Tensor:
        prefix = F.pad(ids, (2, 0), value=-1)
        prev, older = prefix[:, 1:-1], prefix[:, :-2]
        if has_padding:
            pair = (ids >= 0) & (prev >= 0)
            triple = pair & (older >= 0)
        else:
            pair = prev >= 0
            triple = older >= 0
        # Primos lineales conservan alta unicidad en la cabeza Zipf de IDs BPE frecuentes.
        i = (prev * 81013 + ids) % self.bigram.num_embeddings
        j = (older * 104729 + prev * 54449 + ids) % self.trigram.num_embeddings
        bi = self.bi_norm(self.bigram(i)).masked_fill(~pair.unsqueeze(-1), 0)
        tri = self.tri_norm(self.trigram(j)).masked_fill(~triple.unsqueeze(-1), 0)
        feat = torch.cat((bi, tri), dim=-1)
        feat = feat * torch.sigmoid(self.gate_proj(token_emb)).to(feat.dtype)
        return self.proj(feat)


class CausalCopy(nn.Module):
    """Mezcla probabilística causal con copia de continuaciones (sufijos exactos 1-3 + similitud semántica).

    Devuelve log-probabilidades normalizadas en FP32 compatibles tanto con F.nll_loss como con
    F.cross_entropy / F.log_softmax (lm-eval).
    """

    def __init__(self, cfg: CinzaConfig):
        super().__init__()
        r = cfg.copy_dim
        self.qkv = nn.Linear(cfg.hidden_size, 3 * r, bias=False)
        self.q_norm = RMSNorm(r, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(r, cfg.rms_norm_eps)
        self.score_scale = nn.Parameter(torch.tensor(1.5))
        # Bonos incrementales de coincidencia exacta de sufijos de longitud 1, 2 y 3 (acumulado: 3, 8, 12).
        self.match_bonus = nn.Parameter(torch.tensor([3.0, 5.0, 4.0]))
        # Sesgo de abstención sumado a log(n_valid) para ser invariante a la longitud del contexto.
        self.null_bias = nn.Parameter(torch.tensor(1.5))
        # Decaimiento logarítmico por distancia (softplus(-2) ≈ 0.127).
        self.recency_logit = nn.Parameter(torch.tensor(-2.0))
        # Puerta contextual de mezcla probabilística: arranca en sigmoid(-2) ≈ 0.12 (gradiente activo).
        self.gate = nn.Linear(cfg.hidden_size, 1)
        self.gate.init_std = 0.0
        self.gate.bias_init = -2.0

        log_dist, tril, log_n = self._make_copy_buffers(cfg.max_position_embeddings, torch.device("cpu"))
        self.register_buffer("copy_log_dist", log_dist, persistent=False)
        self.register_buffer("copy_tril", tril, persistent=False)
        self.register_buffer("copy_log_n", log_n, persistent=False)

    @staticmethod
    def _make_copy_buffers(length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = torch.arange(length, device=device)
        diff = pos[:, None] - pos[None, :]
        tril = diff > 0  # estrictamente causal: j < t
        log_dist = diff.clamp_min(1).float().log()
        log_n = pos.clamp_min(1).float().log().view(1, length, 1)
        return log_dist, tril, log_n

    def forward(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        logits: torch.Tensor,
        has_padding: bool = True,
    ) -> torch.Tensor:
        b, t = ids.shape
        if t > self.copy_log_dist.shape[0] or self.copy_log_dist.device != ids.device:
            log_dist, tril, log_n = self._make_copy_buffers(t, ids.device)
        else:
            log_dist = self.copy_log_dist[:t, :t].float()
            tril = self.copy_tril[:t, :t]
            log_n = self.copy_log_n[:, :t, :].float()

        if has_padding:
            valid = ids >= 0
            x_in = x.masked_fill(~valid.unsqueeze(-1), 0)
        else:
            valid = None
            x_in = x

        q, context, token = self.qkv(x_in).chunk(3, dim=-1)
        keys = token + F.pad(context[:, :-1], (0, 0, 1, 0))
        # Escalar q ya normalizado antes del matmul evita desbordamiento en FP16 y ahorra un pase [B,T,T].
        q = self.q_norm(q) * (self.score_scale.to(q.dtype) * (q.size(-1) ** -0.5))
        keys = self.k_norm(keys)
        scores = torch.matmul(q, keys.transpose(1, 2)).float()

        with torch.no_grad():
            prev = F.pad(ids[:, :-1], (1, 0), value=-1)
            same = ids.unsqueeze(2).eq(prev.unsqueeze(1))
            if has_padding:
                same.logical_and_(valid.unsqueeze(2))
                allowed = (valid.unsqueeze(2) & valid.unsqueeze(1)) & tril
                n_valid_log = (valid.cumsum(dim=1) - 1).clamp_min(1).float().log().unsqueeze(-1)
            else:
                allowed = tril.unsqueeze(0)
                n_valid_log = log_n
            pair = torch.zeros_like(same)
            pair[:, 1:, 1:] = same[:, 1:, 1:] & same[:, :-1, :-1]
            triple = torch.zeros_like(same)
            triple[:, 1:, 1:] = pair[:, 1:, 1:] & pair[:, :-1, :-1]

        # Acumulación secuencial in-place sobre scores fresco (seguro con autograd) para minimizar VRAM [B,T,T].
        bonus = self.match_bonus.float()
        scores.add_(bonus[0] * same)
        scores.add_(bonus[1] * pair)
        scores.add_(bonus[2] * triple)
        recency = F.softplus(self.recency_logit.float())
        scores.sub_(recency * log_dist)
        scores.masked_fill_(~allowed, -torch.inf)

        null_col = (self.null_bias.float() + n_valid_log).expand(b, t, 1)
        all_weights = F.softmax(torch.cat((scores, null_col), dim=-1), dim=-1)
        weights = all_weights[..., :-1]
        p_null = all_weights[..., -1:]

        # Techo 1-1e-4 mantiene base_mass >= 1e-4 y flujo de gradiente vivo hacia lm_head.
        gate = (1.0 - 1e-4) * torch.sigmoid(self.gate(x_in).float())
        base_mass = 1.0 - gate + gate * p_null
        probs = F.softmax(logits.float(), dim=-1) * base_mass
        copy_idx = ids.clamp_min(0) if has_padding else ids
        index = copy_idx.unsqueeze(1).expand_as(weights)
        probs.scatter_add_(2, index, weights * gate)
        return probs.clamp_min(1e-20).log()


class CinzaForCausalLM(PreTrainedModel):
    config_class = CinzaConfig
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    def __init__(self, config: CinzaConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lexical = LexicalMemory(config)
        self.layers = nn.ModuleList(CanonBlock(config, i) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if not config.tie_word_embeddings:
            # Logits iniciales casi uniformes (~0.01 nats sobre ln(V)) con gradiente activo desde el paso 0.
            self.lm_head.init_std = 0.005
        self.copy_head = CausalCopy(config) if config.use_copy else None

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
                nn.init.constant_(module.bias, getattr(module, "bias_init", 0.0))
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=getattr(module, "init_std", 0.02))
        elif isinstance(module, CausalCopy):
            # Transformers 5 materializa vacíos los buffers no persistentes al cargar desde meta.
            log_dist, tril, log_n = module._make_copy_buffers(
                self.config.max_position_embeddings, module.copy_log_dist.device
            )
            module.copy_log_dist, module.copy_tril, module.copy_log_n = log_dist, tril, log_n
        elif module is self:
            # Transformers 5 materializa vacíos los buffers no persistentes al cargar desde meta.
            self.rope_cos, self.rope_sin = self._make_rope_cache(self.config.max_position_embeddings, self.rope_cos.device)
            if self.copy_head is not None:
                self._init_weights(self.copy_head)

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
        if t > self.rope_cos.shape[0] or self.rope_cos.device != input_ids.device:
            cos, sin = self._make_rope_cache(t, input_ids.device)
        else:
            cos, sin = self.rope_cos[:t], self.rope_sin[:t]

        token_emb = self.embed_tokens(input_ids)
        if token_emb.device.type == "cuda" and torch.is_autocast_enabled():
            rot_dtype = (
                torch.get_autocast_dtype("cuda")
                if hasattr(torch, "get_autocast_dtype")
                else torch.get_autocast_gpu_dtype()
            )
        else:
            rot_dtype = token_emb.dtype
        cos, sin = cos.to(rot_dtype), sin.to(rot_dtype)

        padding_mask = attn_mask = None
        has_padding = attention_mask is not None
        if has_padding:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask debe tener forma [batch, tiempo]")
            valid = attention_mask.to(device=token_emb.device, dtype=torch.bool)
            padding_mask = ~valid.unsqueeze(-1)
            causal = torch.ones(t, t, dtype=torch.bool, device=token_emb.device).tril()
            # Las consultas de padding pueden verse a sí mismas para evitar filas vacías.
            attn_mask = valid[:, None, None, :] & causal
            attn_mask.diagonal(dim1=-2, dim2=-1).fill_(True)
        ids = input_ids.long()
        if padding_mask is not None:
            ids = ids.masked_fill(padding_mask.squeeze(-1), -1)
        x = token_emb + self.lexical(ids, token_emb, has_padding=has_padding)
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

        x = self.norm(x)
        logits = self.lm_head(x)
        if self.copy_head is None:
            logits = F.log_softmax(logits.float(), dim=-1)
        else:
            logits = self.copy_head(x, ids, logits, has_padding=has_padding)
        loss = None
        if labels is not None:
            # Ambas rutas devuelven log-probabilidades en FP32.
            loss = F.nll_loss(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def count_params(model: nn.Module) -> int:
    # parameters() ya deduplica pesos compartidos, incluso en meta.
    return sum(p.numel() for p in model.parameters())
