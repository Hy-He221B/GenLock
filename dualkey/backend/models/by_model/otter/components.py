# 脚本作用：实现 repo-local Otter/OpenFlamingo 的 perceiver、gated cross-attention 和 transformer block 包装组件。
# 前置调用：由 otter_runtime.py 构建 Otter 模型时包装 MPT blocks 并注入视觉条件。
# 后续调用：在 Otter forward/generate 中接收 media tokens，完成语言层跨模态条件注入。
"""Repo-local Otter visual-language bridge components.

These components are intentionally small and backend-scoped. They provide the
perceiver and gated cross-attention bridge needed to build an in-repository
OpenFlamingo/Otter runtime without importing an external training pipeline.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange, repeat


def _exists(value) -> bool:
    # 函数作用：判断可选对象是否存在；前置调用：perceiver 位置编码和 attention mask；后续调用：条件分支。
    """Input arbitrary value. Output whether it is not None."""
    return value is not None
class OtterPerceiverBlock(nn.Module):
    # 类作用：单层 perceiver cross-attention，把视觉 patch/media 信息更新到 learned latents。
    """
    Input image/media tokens and latent tokens.
    Output updated latent tokens with the same shape as input latents.
    Core logic: cross-attend latents to media+latent tokens, then apply a small FFN.
    Side effects: none.
    """

    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8, mult: int = 4) -> None:
        # 函数作用：初始化 perceiver block 的归一化、QKV 和 FFN；前置调用：OtterPerceiverResampler；后续调用：forward。
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        inner_dim = dim_head * heads
        ff_dim = dim * mult
        self.norm_media = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        self.feed_forward = nn.ModuleList(
            [
                nn.LayerNorm(dim),
                nn.Linear(dim, ff_dim, bias=False),
                nn.GELU(),
                nn.Linear(ff_dim, dim, bias=False),
            ]
        )

    def forward(self, media: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        # 函数作用：执行一次 media-to-latent cross-attention 和 FFN 更新；前置调用：OtterPerceiverResampler.forward；后续调用：media tokens。
        """Run one perceiver block on media `(B,T,N,D)` and latents `(B,T,L,D)`."""
        media = self.norm_media(media)
        residual_latents = latents
        latents = self.norm_latents(latents)
        heads = self.heads
        q = self.to_q(latents)
        kv_input = torch.cat((media, latents), dim=-2)
        k, v = self.to_kv(kv_input).chunk(2, dim=-1)
        q = rearrange(q, "b t n (h d) -> b h t n d", h=heads)
        k = rearrange(k, "b t n (h d) -> b h t n d", h=heads)
        v = rearrange(v, "b t n (h d) -> b h t n d", h=heads)
        q = q * self.scale
        sim = torch.einsum("... i d, ... j d -> ... i j", q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)
        out = torch.einsum("... i j, ... j d -> ... i d", attn, v)
        out = rearrange(out, "b h t n d -> b t n (h d)", h=heads)
        out = self.to_out(out) + residual_latents
        residual_out = out
        for layer in self.feed_forward:
            out = layer(out)
        return out + residual_out


class OtterPerceiverResampler(nn.Module):
    # 类作用：把 CLIP patch tokens 压缩成固定数量 Otter media latent tokens。
    """
    Input CLIP patch tokens shaped `(B,T_img,F,N_patch,D)`.
    Output media tokens shaped `(B,T_img,N_latent,D)`.
    Core logic: flatten frame/patch dimensions and iteratively update learned latents.
    Side effects: none.
    """

    def __init__(
        self,
        dim: int = 1024,
        depth: int = 6,
        dim_head: int = 64,
        heads: int = 8,
        num_latents: int = 64,
        max_num_media: Optional[int] = None,
        max_num_frames: Optional[int] = None,
        ff_mult: int = 4,
    ) -> None:
        # 函数作用：初始化 learned latents、可选时序位置编码和 perceiver 层；前置调用：RepoOtterForConditionalGeneration；后续调用：forward。
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim))
        self.frame_embs = nn.Parameter(torch.randn(max_num_frames, dim)) if _exists(max_num_frames) else None
        self.media_time_embs = nn.Parameter(torch.randn(max_num_media, 1, dim)) if _exists(max_num_media) else None
        self.layers = nn.ModuleList(
            [OtterPerceiverBlock(dim=dim, dim_head=dim_head, heads=heads, mult=ff_mult) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, media: torch.Tensor) -> torch.Tensor:
        # 函数作用：把 `(B,T,F,N,D)` 视觉特征重采样为 `(B,T,L,D)` media tokens；前置调用：Otter runtime；后续调用：cross-attention。
        """Resample media tokens from `(B,T,F,N,D)` to `(B,T,L,D)`."""
        batch, time, frames, patches = media.shape[:4]
        if _exists(self.frame_embs):
            frame_embs = repeat(self.frame_embs[:frames], "f d -> b t f n d", b=batch, t=time, n=patches)
            media = media + frame_embs
        media = rearrange(media, "b t f n d -> b t (f n) d")
        if _exists(self.media_time_embs):
            media = media + self.media_time_embs[:time]
        latents = repeat(self.latents, "n d -> b t n d", b=batch, t=time)
        for block in self.layers:
            latents = block(media, latents)
        return self.norm(latents)


class OtterMaskedCrossAttention(nn.Module):
    # 类作用：让语言 token 对已缓存 media tokens 做 masked cross-attention。
    """
    Input language states `(B,L,D_text)` and media tokens `(B,T,N,D_visual)`.
    Output language-space visual attention delta `(B,L,D_text)`.
    Core logic: text queries attend to media keys/values with Otter media-token masking.
    Side effects: none.
    """

    def __init__(
        self,
        dim: int,
        dim_visual: int,
        dim_head: int = 64,
        heads: int = 8,
        only_attend_immediate_media: bool = True,
    ) -> None:
        # 函数作用：初始化 Otter masked cross-attention 投影和归一化；前置调用：OtterGatedCrossAttentionBlock；后续调用：forward。
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        inner_dim = dim_head * heads
        self.norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim_visual, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        self.only_attend_immediate_media = only_attend_immediate_media

    def forward(
        self,
        lang_x: torch.Tensor,
        media: torch.Tensor,
        media_locations: Optional[torch.BoolTensor] = None,
        attend_previous: bool = True,
    ) -> torch.Tensor:
        # 函数作用：按 media location mask 执行语言到视觉 media 的 cross-attention；前置调用：gated block；后续调用：decoder layer wrapper。
        """Apply masked text-to-media attention."""
        _, time_img, num_media = media.shape[:3]
        heads = self.heads
        lang_x = self.norm(lang_x)
        q = self.to_q(lang_x)
        media = rearrange(media, "b t n d -> b (t n) d")
        k, v = self.to_kv(media).chunk(2, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=heads)
        q = q * self.scale
        sim = torch.einsum("... i d, ... j d -> ... i j", q, k)
        if _exists(media_locations):
            text_time = media_locations.cumsum(dim=-1)
            media_time = torch.arange(time_img, device=lang_x.device) + 1
            if not attend_previous:
                text_time = text_time.clone()
                text_time[~media_locations] += 1
                max_media = repeat(torch.count_nonzero(media_locations, dim=1), "b -> b i", i=text_time.shape[1])
                text_time[text_time > max_media] = 0
            mask_op = torch.eq if self.only_attend_immediate_media else torch.ge
            text_to_media_mask = mask_op(
                rearrange(text_time, "b i -> b 1 i 1"),
                repeat(media_time, "j -> 1 1 1 (j n)", n=num_media),
            )
            sim = sim.masked_fill(~text_to_media_mask, -torch.finfo(sim.dtype).max)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)
        if _exists(media_locations) and self.only_attend_immediate_media:
            text_without_media_mask = text_time == 0
            attn = attn.masked_fill(rearrange(text_without_media_mask, "b i -> b 1 i 1"), 0.0)
        out = torch.einsum("... i j, ... j d -> ... i d", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class OtterGatedCrossAttentionBlock(nn.Module):
    # 类作用：包装 masked cross-attention 与 FFN，并用可训练 gate 控制视觉条件强度。
    """
    Input language states and media tokens.
    Output language states after gated visual attention and gated FFN.
    Core logic: both gates initialize at zero, so the block starts as identity.
    Side effects: none.
    """

    def __init__(self, dim: int, dim_visual: int, dim_head: int = 64, heads: int = 8, ff_mult: int = 4) -> None:
        # 函数作用：初始化 gated cross-attention、FFN 和两个 gate 参数；前置调用：wrap_transformer_blocks_for_otter；后续调用：forward。
        super().__init__()
        self.attn = OtterMaskedCrossAttention(dim=dim, dim_visual=dim_visual, dim_head=dim_head, heads=heads)
        self.attn_gate = nn.Parameter(torch.tensor([0.0]))
        self.feed_forward = nn.ModuleList(
            [
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * ff_mult, bias=False),
                nn.GELU(),
                nn.Linear(dim * ff_mult, dim, bias=False),
            ]
        )
        self.ff_gate = nn.Parameter(torch.tensor([0.0]))

    def forward(
        self,
        lang_x: torch.Tensor,
        media: torch.Tensor,
        media_locations: Optional[torch.BoolTensor] = None,
        attend_previous: bool = True,
    ) -> torch.Tensor:
        # 函数作用：对语言隐藏状态注入 gated media attention 和 FFN；前置调用：OtterDecoderLayerWrapper.forward；后续调用：原 decoder layer。
        """Apply gated cross-attention and gated feed-forward residuals."""
        attn_delta = self.attn(lang_x, media, media_locations=media_locations, attend_previous=attend_previous) * self.attn_gate.tanh()
        lang_x = attn_delta + lang_x
        residual = lang_x
        for layer in self.feed_forward:
            lang_x = layer(lang_x)
        ff_delta = lang_x * self.ff_gate.tanh()
        return ff_delta + residual


class OtterDecoderLayerWrapper(nn.Module):
    # 类作用：包裹单个语言 decoder block，使其在进入原 decoder 前可消费 Otter media 条件。
    """
    Input one language decoder block and optional gated visual bridge.
    Output a wrapper with the same forward surface for MPT/MosaicGPT blocks.
    Core logic: condition visual/media masks before delegating to the original block.
    Side effects: stores conditioned media tensors until cleared.
    """

    def __init__(self, decoder_layer: nn.Module, gated_cross_attn_layer: Optional[nn.Module]) -> None:
        # 函数作用：保存原 decoder layer 和可选 gated cross-attention；前置调用：wrap_transformer_blocks_for_otter；后续调用：condition/forward。
        super().__init__()
        self.decoder_layer = decoder_layer
        self.gated_cross_attn_layer = gated_cross_attn_layer
        self.vis_x: Optional[torch.Tensor] = None
        self.media_locations: Optional[torch.BoolTensor] = None
        self.attend_previous = True

    def condition_vis_x(self, vis_x: Optional[torch.Tensor]) -> None:
        # 函数作用：缓存当前 batch 的 media tokens；前置调用：condition_otter_wrapped_blocks；后续调用：forward。
        """Set media tokens consumed before the wrapped decoder layer."""
        self.vis_x = vis_x

    def condition_media_locations(self, media_locations: Optional[torch.BoolTensor]) -> None:
        # 函数作用：缓存文本中 media token 位置；前置调用：condition_otter_wrapped_blocks；后续调用：gated cross-attention。
        """Set media-token locations for the next forward call."""
        self.media_locations = media_locations

    def condition_attend_previous(self, attend_previous: Optional[bool]) -> None:
        # 函数作用：缓存跨 media attention 的历史可见性开关；前置调用：condition_otter_wrapped_blocks；后续调用：gated cross-attention。
        """Set whether text attends to previous media tokens."""
        self.attend_previous = True if attend_previous is None else bool(attend_previous)

    def is_conditioned(self) -> bool:
        # 函数作用：判断当前 wrapper 是否持有视觉条件；前置调用：forward/调试；后续调用：条件注入分支。
        """Return whether visual tokens have been conditioned."""
        return self.vis_x is not None

    def forward(self, lang_x: torch.Tensor, *args, attention_mask=None, **kwargs):
        # 函数作用：先执行可选 gated cross-attention，再调用原 decoder layer；前置调用：MPT forward；后续调用：语言模型输出。
        """Apply optional gated visual bridge, then call the original decoder layer."""
        if self.gated_cross_attn_layer is not None:
            if self.vis_x is None:
                raise ValueError("Otter vis_x must be conditioned before forward")
            if self.media_locations is None:
                raise ValueError("Otter media_locations must be conditioned before forward")
            lang_x = self.gated_cross_attn_layer(
                lang_x,
                self.vis_x,
                media_locations=self.media_locations,
                attend_previous=self.attend_previous,
            )
        return self.decoder_layer(lang_x, *args, attention_mask=attention_mask, **kwargs)


def get_transformer_blocks(lang_encoder: nn.Module) -> nn.ModuleList:
    # 函数作用：定位 MPT/语言模型 transformer blocks；前置调用：wrap/condition/clear 工具；后续调用：block 包装或条件下发。
    """
    Input a language model.
    Output its transformer block ModuleList.
    Core logic: support MosaicGPT/MPT via `transformer.blocks` and fail closed otherwise.
    Side effects: none.
    """
    transformer = getattr(lang_encoder, "transformer", None)
    blocks = getattr(transformer, "blocks", None) if transformer is not None else None
    if not isinstance(blocks, nn.ModuleList):
        raise ValueError("Otter runtime currently requires a language model with transformer.blocks ModuleList")
    return blocks


def wrap_transformer_blocks_for_otter(
    lang_encoder: nn.Module,
    media_token_id: int,
    text_hidden_size: int,
    visual_hidden_size: int = 1024,
    cross_attn_every_n_layers: int = 1,
) -> nn.ModuleList:
    # 函数作用：把语言模型 blocks 替换为 OtterDecoderLayerWrapper；前置调用：Otter runtime 初始化；后续调用：条件化 forward。
    """
    Input language model and Otter bridge settings.
    Output wrapped transformer blocks.
    Core logic: insert gated cross-attention before selected decoder blocks.
    Side effects: replaces `lang_encoder.transformer.blocks` in place and records media_token_id.
    """
    blocks = get_transformer_blocks(lang_encoder)
    wrapped = nn.ModuleList()
    for layer_idx, decoder_layer in enumerate(blocks):
        use_cross_attn = (layer_idx + 1) % int(cross_attn_every_n_layers) == 0
        gated = (
            OtterGatedCrossAttentionBlock(dim=text_hidden_size, dim_visual=visual_hidden_size)
            if use_cross_attn
            else None
        )
        wrapped.append(OtterDecoderLayerWrapper(decoder_layer=decoder_layer, gated_cross_attn_layer=gated))
    lang_encoder.transformer.blocks = wrapped
    lang_encoder.otter_media_token_id = int(media_token_id)
    return wrapped


def condition_otter_wrapped_blocks(
    lang_encoder: nn.Module,
    media_tokens: Optional[torch.Tensor],
    input_ids: Optional[torch.Tensor],
    attend_previous: bool = True,
) -> None:
    # 函数作用：向已包装 decoder blocks 下发 media tokens 和 media 位置；前置调用：Otter runtime forward/generate；后续调用：decoder forward。
    """
    Input wrapped language model, media tokens, and input ids.
    Output none.
    Core logic: set media tensors and media-token masks on every wrapped block.
    Side effects: mutates per-block conditioning state.
    """
    blocks = get_transformer_blocks(lang_encoder)
    media_token_id = getattr(lang_encoder, "otter_media_token_id", None)
    media_locations = input_ids == media_token_id if input_ids is not None and media_token_id is not None else None
    for block in blocks:
        if hasattr(block, "condition_vis_x"):
            block.condition_vis_x(media_tokens)
            block.condition_media_locations(media_locations)
            block.condition_attend_previous(attend_previous)


def clear_otter_wrapped_blocks(lang_encoder: nn.Module) -> None:
    # 函数作用：清除 decoder wrappers 中的视觉条件缓存；前置调用：Otter forward/generate finally；后续调用：避免跨 batch 污染。
    """Clear visual conditioning state from all Otter-wrapped decoder blocks."""
    blocks = get_transformer_blocks(lang_encoder)
    for block in blocks:
        if hasattr(block, "condition_vis_x"):
            block.condition_vis_x(None)
            block.condition_media_locations(None)
            block.condition_attend_previous(None)
