"""
V4.2 H-DRL-ALNS PyTorch Policy, Pure-C Binary Exporter & Semi-MDP PPO (`src/rl_selector_v4.py`).

Bit-for-bit parity with `native/alns_actor_c.h` (`max |logit_C - logit_PyTorch| < 1e-5`):
  - 2-Layer Edge-Biased Pre-LN Station-Graph Transformer (d=24, H=4, d_k=6, FFN=48, SiLU, LN eps=1e-5)
  - Freshly-Unrolled H=6 32D GRU History Encoder (`nn.GRU(14, 32, batch_first=True)`)
  - Context Fusion (`Linear(132 -> 128) -> LN -> SiLU -> Pre-LN ResBlock(128)`)
  - Factorized Autoregressive Policy Heads with strict `-1e9` masking + Bilinear Station Pointers
  - Separate Critic (`Linear(132 -> 128) -> LN -> SiLU -> Pre-LN ResBlock(128) -> Linear(128 -> 1)`)
  - Exact Flat Binary Exporter (`export_actor_to_bin`, magic 0x56344143, 114,509 float32)
  - Semi-MDP GAE (`compute_semi_mdp_gae`) & Per-Subaction Clipped PPO with Branch-Normalized Entropy
"""
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_wrapper_v4 import (
    V4_ACTOR_EXPECTED_FLOATS,
    V4_ACTOR_MAGIC,
    V4_ACTOR_VERSION,
    V4_D_EMB,
    V4_D_FUSE,
    V4_D_GRAPH,
    V4_D_GRU,
    V4_DEBUG_LOGITS_DIM,
    V4_DK_GRAPH,
    V4_E_DIM,
    V4_FFN_GRAPH,
    V4_G_DIM,
    V4_H_GRAPH,
    V4_HIST_DIM,
    V4_HIST_H,
    V4_MAX_STATIONS,
    V4_N_ACCEPT,
    V4_N_DESTROY,
    V4_N_GRAPH_LAYERS,
    V4_N_INTENSITY,
    V4_N_LOC,
    V4_N_MODES,
    V4_N_REPAIR,
    V4_V_DIM,
)

MASK_NEG_INF = -1.0e9

# Sub-head names in fixed order for rollout storage & per-subaction clipping
SUBHEAD_NAMES = (
    "mode",
    "loc",
    "ptr1_loc",
    "ptr2_loc",
    "loc_acc",
    "dest",
    "ptr1_dr",
    "rep",
    "int",
    "dr_acc",
)

# Location ops that use Pointer 1 (L2=1, L3=2, L4=3, L6=5, L7=6) and Pointer 2 (L3=2, L6=5)
LOC_PTR1_OPS = (1, 2, 3, 5, 6)
LOC_PTR2_OPS = (2, 5)
# Destroy ops that use Pointer 1 (D7=6, D8=7)
DR_PTR1_OPS = (6, 7)


def _apply_mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Set masked-out entries (`mask == 0`) to exact `-1.0e9`, matching `v4_apply_mask_f`."""
    m = mask > 0
    return logits.masked_fill(~m, MASK_NEG_INF)


def _masked_categorical_logprob_entropy(logits: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor):
    """
    Compute exact masked log_prob(action) and Shannon entropy over valid entries.
    Safe even when a sample's head is inactive (returns 0.0 cleanly).
    """
    valid = mask > 0
    has_valid = valid.any(dim=-1)
    # Fallback uniform mask for completely-empty inactive rows so softmax never produces NaN
    safe_valid = torch.where(has_valid.unsqueeze(-1), valid, torch.ones_like(valid))
    masked_logits = logits.masked_fill(~safe_valid, MASK_NEG_INF)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.exp(log_probs)
    probs = probs * safe_valid.float()
    entropy = -(probs * torch.where(safe_valid, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)

    safe_act = actions.clamp(min=0, max=logits.shape[-1] - 1)
    chosen_lp = log_probs.gather(-1, safe_act.unsqueeze(-1)).squeeze(-1)
    chosen_lp = torch.where(has_valid, chosen_lp, torch.zeros_like(chosen_lp))
    entropy = torch.where(has_valid, entropy, torch.zeros_like(entropy))
    return chosen_lp, entropy


def _sample_masked_categorical(logits: torch.Tensor, mask: torch.Tensor, deterministic: bool = False):
    """Sample from masked logits; returns `(action_idx, log_prob, entropy)`. If no valid, returns -1."""
    valid = mask > 0
    has_valid = valid.any(dim=-1)
    safe_valid = torch.where(has_valid.unsqueeze(-1), valid, torch.ones_like(valid))
    masked_logits = logits.masked_fill(~safe_valid, MASK_NEG_INF)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.exp(log_probs) * safe_valid.float()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    if deterministic:
        act = masked_logits.argmax(dim=-1)
    else:
        act = torch.multinomial(probs, num_samples=1).squeeze(-1)

    chosen_lp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    entropy = -(probs * torch.where(safe_valid, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)

    act = torch.where(has_valid, act, torch.full_like(act, -1))
    chosen_lp = torch.where(has_valid, chosen_lp, torch.zeros_like(chosen_lp))
    entropy = torch.where(has_valid, entropy, torch.zeros_like(entropy))
    return act, chosen_lp, entropy


def compute_ptr2_mask_from_obs_torch(
    x_v: torch.Tensor,
    n_stations: torch.Tensor,
    loc_op: torch.Tensor,
    s1: torch.Tensor,
) -> torch.Tensor:
    """
    Deterministic partner mask for Pointer 2 matching `v4_compute_ptr2_mask_from_obs`
    in `native/alns_actor_c.h` lines 505-536 line-for-line.

    Args:
        x_v: `[B, S_pad, 12]` float32
        n_stations: `[B]` long
        loc_op: `[B]` long
        s1: `[B]` long
    Returns:
        mask2: `[B, S_pad]` uint8 (1 = valid partner, 0 = masked)
    """
    B, S_pad, _ = x_v.shape
    device = x_v.device
    idx = torch.arange(S_pad, device=device).unsqueeze(0).expand(B, S_pad)
    in_range = idx < n_stations.unsqueeze(1)
    not_s1 = idx != s1.unsqueeze(1)
    base_ok = in_range & not_s1

    open_flag = x_v[:, :, 0]
    tier_val = x_v[:, :, 1]

    is_l3 = (loc_op == 2).unsqueeze(1)
    is_l6 = (loc_op == 5).unsqueeze(1)

    l3_ok = base_ok & (open_flag > 0.5) & (tier_val > 0.25) & (tier_val < 0.75)
    l6_ok = base_ok & (open_flag < 0.5)

    mask = torch.where(is_l3, l3_ok, torch.where(is_l6, l6_ok, base_ok))
    has_any = mask.any(dim=-1, keepdim=True)
    mask = torch.where(has_any, mask, base_ok)
    # If s1 is out of range, mask everything out (matching C check `s1 < 0 || s1 >= S`)
    s1_valid = (s1 >= 0) & (s1 < n_stations) & (n_stations > 1)
    mask = mask & s1_valid.unsqueeze(1)
    return mask.to(torch.uint8)


class StationGraphLayer(nn.Module):
    """Single Edge-Biased Pre-LN Transformer layer (d=24, H=4, d_k=6, FFN=48, SiLU)."""

    def __init__(self, d: int = V4_D_GRAPH, n_heads: int = V4_H_GRAPH, ffn: int = V4_FFN_GRAPH):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.dk = d // n_heads
        self.inv_sqrt_dk = 1.0 / math.sqrt(float(self.dk))

        self.ln1 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d, eps=1e-5)
        self.ff1 = nn.Linear(d, ffn)
        self.ff2 = nn.Linear(ffn, d)

    def forward(self, h: torch.Tensor, e_bias: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: `[B, S_pad, 24]`
            e_bias: `[B, H, S_pad, S_pad]`
            valid_mask: `[B, S_pad]` bool
        """
        B, S_pad, _ = h.shape
        u = self.ln1(h)
        qkv = self.qkv(u)  # [B, S_pad, 72]
        q, k, v = qkv.split(self.d, dim=-1)
        q = q.view(B, S_pad, self.n_heads, self.dk).transpose(1, 2)  # [B, H, S_pad, dk]
        k = k.view(B, S_pad, self.n_heads, self.dk).transpose(1, 2)
        v = v.view(B, S_pad, self.n_heads, self.dk).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_dk + e_bias
        # Mask invalid keys j >= n_stations
        key_valid = valid_mask[:, None, None, :]  # [B, 1, 1, S_pad]
        scores = scores.masked_fill(~key_valid, MASK_NEG_INF)
        attn = F.softmax(scores, dim=-1)
        attn = attn * key_valid.float()

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, S_pad, self.d)
        h = h + self.out(ctx)
        h = h + self.ff2(F.silu(self.ff1(self.ln2(h))))
        return h


class StationGraphHistoryPPO(nn.Module):
    """
    V4.2 Bi-Level Station-Graph Pointer + History-GRU Actor-Critic.
    Actor matches `ALNSActorC` in `native/alns_actor_c.h` bit-for-bit.
    """

    def __init__(self, use_graph_pointer: bool = True, no_dr_cond: bool = False):
        super().__init__()
        self.use_graph_pointer = bool(use_graph_pointer)
        self.no_dr_cond = bool(no_dr_cond)

        # 1. Station-Graph Transformer (2 layers, d=24, H=4, FFN=48)
        self.v_proj = nn.Linear(V4_V_DIM, V4_D_GRAPH)
        self.e_proj = nn.Linear(V4_E_DIM, V4_H_GRAPH)
        self.graph_layers = nn.ModuleList(
            [StationGraphLayer(V4_D_GRAPH, V4_H_GRAPH, V4_FFN_GRAPH) for _ in range(V4_N_GRAPH_LAYERS)]
        )
        self.g_final_ln = nn.LayerNorm(V4_D_GRAPH, eps=1e-5)

        # 2. H=6 32D GRU History Encoder
        self.gru = nn.GRU(input_size=V4_HIST_DIM, hidden_size=V4_D_GRU, num_layers=1, batch_first=True)

        # 3. Context Fusion (52 + 48 + 32 = 132 -> 128 + Pre-LN ResBlock)
        self.fuse_in_dim = V4_G_DIM + 2 * V4_D_GRAPH + V4_D_GRU  # 132
        self.fuse_in = nn.Linear(self.fuse_in_dim, V4_D_FUSE)
        self.fuse_ln0 = nn.LayerNorm(V4_D_FUSE, eps=1e-5)
        self.res_ln = nn.LayerNorm(V4_D_FUSE, eps=1e-5)
        self.res_fc1 = nn.Linear(V4_D_FUSE, V4_D_FUSE)
        self.res_fc2 = nn.Linear(V4_D_FUSE, V4_D_FUSE)

        # 4. Action Embeddings (d_emb = 16)
        self.emb_mode = nn.Embedding(V4_N_MODES, V4_D_EMB)
        self.emb_loc = nn.Embedding(V4_N_LOC, V4_D_EMB)
        self.emb_destroy = nn.Embedding(V4_N_DESTROY, V4_D_EMB)
        self.emb_repair = nn.Embedding(V4_N_REPAIR, V4_D_EMB)
        self.emb_intensity = nn.Embedding(V4_N_INTENSITY, V4_D_EMB)

        # 5. Factorized Policy Heads
        self.head_mode = nn.Linear(V4_D_FUSE, V4_N_MODES)
        self.head_loc = nn.Linear(V4_D_FUSE, V4_N_LOC)
        self.head_loc_acc_1 = nn.Linear(V4_D_FUSE + V4_D_EMB, 32)
        self.head_loc_acc_2 = nn.Linear(32, V4_N_ACCEPT)

        self.head_dest = nn.Linear(V4_D_FUSE + V4_D_EMB, V4_N_DESTROY)
        self.head_rep_1 = nn.Linear(V4_D_FUSE + 2 * V4_D_EMB, 64)
        self.head_rep_2 = nn.Linear(64, V4_N_REPAIR)
        self.head_int_1 = nn.Linear(V4_D_FUSE + 2 * V4_D_EMB, 48)
        self.head_int_2 = nn.Linear(48, V4_N_INTENSITY)
        self.head_dr_acc_1 = nn.Linear(V4_D_FUSE + 4 * V4_D_EMB, 48)
        self.head_dr_acc_2 = nn.Linear(48, V4_N_ACCEPT)

        # 6. Station Pointers (Bilinear over H_S [S, 24])
        self.ptr1_loc_q = nn.Linear(V4_D_FUSE + V4_D_EMB, V4_D_GRAPH, bias=True)
        self.ptr1_loc_k = nn.Linear(V4_D_GRAPH, V4_D_GRAPH, bias=False)
        self.ptr2_loc_q = nn.Linear(V4_D_FUSE + V4_D_EMB + V4_D_GRAPH, V4_D_GRAPH, bias=True)
        self.ptr2_loc_k = nn.Linear(V4_D_GRAPH + V4_E_DIM, V4_D_GRAPH, bias=False)
        self.ptr1_dr_q = nn.Linear(V4_D_FUSE + V4_D_EMB, V4_D_GRAPH, bias=True)
        self.ptr1_dr_k = nn.Linear(V4_D_GRAPH, V4_D_GRAPH, bias=False)
        self.inv_sqrt_dg = 1.0 / math.sqrt(float(V4_D_GRAPH))

        # 7. Separate Critic (training only — NOT exported to `actor_v4.bin`)
        self.critic_in = nn.Linear(self.fuse_in_dim, V4_D_FUSE)
        self.critic_ln0 = nn.LayerNorm(V4_D_FUSE, eps=1e-5)
        self.critic_res_ln = nn.LayerNorm(V4_D_FUSE, eps=1e-5)
        self.critic_res_fc1 = nn.Linear(V4_D_FUSE, V4_D_FUSE)
        self.critic_res_fc2 = nn.Linear(V4_D_FUSE, V4_D_FUSE)
        self.critic_out = nn.Linear(V4_D_FUSE, 1)

        self._init_weights()

    def _init_weights(self):
        # Orthogonal init for stable PPO training; small gain on policy output heads
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.1)
        for head in (
            self.head_mode,
            self.head_loc,
            self.head_loc_acc_2,
            self.head_dest,
            self.head_rep_2,
            self.head_int_2,
            self.head_dr_acc_2,
        ):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.critic_out.weight, gain=1.0)
        nn.init.zeros_(self.critic_out.bias)

    # ------------------------------------------------------------------
    # Shared Encoders
    # ------------------------------------------------------------------
    def encode_station_graph(
        self, x_v: torch.Tensor, x_e: torch.Tensor, n_stations: torch.Tensor
    ):
        """
        Args:
            x_v: `[B, S_pad, 12]`
            x_e: `[B, S_pad, S_pad, 4]`
            n_stations: `[B]` long
        Returns:
            hs: `[B, S_pad, 24]` (or None when `not use_graph_pointer`)
            z_graph: `[B, 48]`
        """
        B, S_pad, _ = x_v.shape
        device = x_v.device
        dtype = x_v.dtype
        if not self.use_graph_pointer or S_pad == 0:
            return None, torch.zeros((B, 2 * V4_D_GRAPH), device=device, dtype=dtype)

        idx = torch.arange(S_pad, device=device).unsqueeze(0).expand(B, S_pad)
        valid_mask = idx < n_stations.unsqueeze(1)  # [B, S_pad]
        has_stations = n_stations > 0

        h = self.v_proj(x_v)  # [B, S_pad, 24]
        e_bias = self.e_proj(x_e).permute(0, 3, 1, 2)  # [B, 4, S_pad, S_pad]

        for layer in self.graph_layers:
            h = layer(h, e_bias, valid_mask)

        hs = self.g_final_ln(h)  # [B, S_pad, 24]
        valid_f = valid_mask.unsqueeze(-1).to(dtype)
        denom = valid_f.sum(dim=1).clamp(min=1.0)
        z_mean = (hs * valid_f).sum(dim=1) / denom
        hs_max_in = hs.masked_fill(~valid_mask.unsqueeze(-1), -1.0e30)
        z_max = hs_max_in.max(dim=1).values
        z_graph = torch.cat([z_mean, z_max], dim=-1)
        z_graph = torch.where(has_stations.unsqueeze(-1), z_graph, torch.zeros_like(z_graph))
        return hs, z_graph

    def encode_context(
        self,
        g: torch.Tensor,
        x_v: torch.Tensor,
        x_e: torch.Tensor,
        hist: torch.Tensor,
        n_stations: torch.Tensor,
    ):
        """Encode global state, station graph, and H=6 GRU history."""
        hs, z_graph = self.encode_station_graph(x_v, x_e, n_stations)
        _, h_n = self.gru(hist)  # [1, B, 32]
        z_hist = h_n[0]

        fuse_in = torch.cat([g, z_graph, z_hist], dim=-1)  # [B, 132]
        h0 = F.silu(self.fuse_ln0(self.fuse_in(fuse_in)))
        r = self.res_fc2(F.silu(self.res_fc1(self.res_ln(h0))))
        ht = h0 + r
        return ht, hs, fuse_in

    def compute_value(self, fuse_in: torch.Tensor) -> torch.Tensor:
        """Separate Critic head over `[g, z_graph, z_hist]` -> `[B]`."""
        c0 = F.silu(self.critic_ln0(self.critic_in(fuse_in)))
        cr = self.critic_res_fc2(F.silu(self.critic_res_fc1(self.critic_res_ln(c0))))
        return self.critic_out(c0 + cr).squeeze(-1)

    # ------------------------------------------------------------------
    # Individual Factorized Head Computations (Exact C Parity)
    # ------------------------------------------------------------------
    def logits_mode(self, ht: torch.Tensor, mask_mode: torch.Tensor) -> torch.Tensor:
        return _apply_mask_logits(self.head_mode(ht), mask_mode)

    def logits_loc(self, ht: torch.Tensor, mask_loc: torch.Tensor) -> torch.Tensor:
        return _apply_mask_logits(self.head_loc(ht), mask_loc)

    def logits_loc_acc(self, ht: torch.Tensor, loc_op: torch.Tensor, mask_acc: torch.Tensor) -> torch.Tensor:
        e_l = self.emb_loc(loc_op.clamp(0, V4_N_LOC - 1))
        h = F.silu(self.head_loc_acc_1(torch.cat([ht, e_l], dim=-1)))
        return _apply_mask_logits(self.head_loc_acc_2(h), mask_acc)

    def logits_dest(self, ht: torch.Tensor, mode: torch.Tensor, mask_dest: torch.Tensor) -> torch.Tensor:
        e_m = self.emb_mode(mode.clamp(0, V4_N_MODES - 1))
        return _apply_mask_logits(self.head_dest(torch.cat([ht, e_m], dim=-1)), mask_dest)

    def logits_rep(
        self,
        ht: torch.Tensor,
        mode: torch.Tensor,
        dest_op: torch.Tensor,
        mask_rep: torch.Tensor,
    ) -> torch.Tensor:
        e_m = self.emb_mode(mode.clamp(0, V4_N_MODES - 1))
        if self.no_dr_cond:
            e_d = torch.zeros_like(e_m)
        else:
            e_d = self.emb_destroy(dest_op.clamp(0, V4_N_DESTROY - 1))
        h = F.silu(self.head_rep_1(torch.cat([ht, e_m, e_d], dim=-1)))
        return _apply_mask_logits(self.head_rep_2(h), mask_rep)

    def logits_int(
        self,
        ht: torch.Tensor,
        dest_op: torch.Tensor,
        rep_op: torch.Tensor,
        mask_int: torch.Tensor,
    ) -> torch.Tensor:
        e_d = self.emb_destroy(dest_op.clamp(0, V4_N_DESTROY - 1))
        e_r = self.emb_repair(rep_op.clamp(0, V4_N_REPAIR - 1))
        h = F.silu(self.head_int_1(torch.cat([ht, e_d, e_r], dim=-1)))
        return _apply_mask_logits(self.head_int_2(h), mask_int)

    def logits_dr_acc(
        self,
        ht: torch.Tensor,
        mode: torch.Tensor,
        dest_op: torch.Tensor,
        rep_op: torch.Tensor,
        intensity: torch.Tensor,
        mask_acc: torch.Tensor,
    ) -> torch.Tensor:
        e_m = self.emb_mode(mode.clamp(0, V4_N_MODES - 1))
        e_d = self.emb_destroy(dest_op.clamp(0, V4_N_DESTROY - 1))
        e_r = self.emb_repair(rep_op.clamp(0, V4_N_REPAIR - 1))
        e_q = self.emb_intensity(intensity.clamp(0, V4_N_INTENSITY - 1))
        h = F.silu(self.head_dr_acc_1(torch.cat([ht, e_m, e_d, e_r, e_q], dim=-1)))
        return _apply_mask_logits(self.head_dr_acc_2(h), mask_acc)

    def logits_ptr1_loc(
        self,
        ht: torch.Tensor,
        hs: torch.Tensor,
        loc_op: torch.Tensor,
        mask_ptr1_loc: torch.Tensor,
        n_stations: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            mask_ptr1_loc: `[B, 7, S_pad]` uint8
        Returns:
            `[B, S_pad]` masked logits (`-1e9` if invalid or graph disabled)
        """
        B, _, S_pad = mask_ptr1_loc.shape
        device = ht.device
        if hs is None or S_pad == 0:
            return torch.full((B, S_pad), MASK_NEG_INF, device=device, dtype=ht.dtype)

        safe_l = loc_op.clamp(0, V4_N_LOC - 1)
        e_l = self.emb_loc(safe_l)
        q = self.ptr1_loc_q(torch.cat([ht, e_l], dim=-1))  # [B, 24]
        k = self.ptr1_loc_k(hs)  # [B, S_pad, 24]
        raw = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) * self.inv_sqrt_dg  # [B, S_pad]

        # Select row mask_ptr1_loc[b, loc_op[b], :]
        row_mask = mask_ptr1_loc[torch.arange(B, device=device), safe_l]  # [B, S_pad]
        idx = torch.arange(S_pad, device=device).unsqueeze(0)
        valid = (row_mask > 0) & (idx < n_stations.unsqueeze(1))
        return raw.masked_fill(~valid, MASK_NEG_INF)

    def logits_ptr2_loc(
        self,
        ht: torch.Tensor,
        hs: torch.Tensor,
        x_v: torch.Tensor,
        x_e: torch.Tensor,
        loc_op: torch.Tensor,
        s1: torch.Tensor,
        n_stations: torch.Tensor,
    ) -> torch.Tensor:
        """Returns `[B, S_pad]` masked logits for partner station `s2` given `s1`."""
        B, S_pad, _ = x_v.shape
        device = ht.device
        if hs is None or S_pad == 0:
            return torch.full((B, S_pad), MASK_NEG_INF, device=device, dtype=ht.dtype)

        mask2 = compute_ptr2_mask_from_obs_torch(x_v, n_stations, loc_op, s1)  # [B, S_pad]
        safe_l = loc_op.clamp(0, V4_N_LOC - 1)
        safe_s1 = s1.clamp(0, max(S_pad - 1, 0))
        b_idx = torch.arange(B, device=device)

        hs_s1 = hs[b_idx, safe_s1]  # [B, 24]
        e_l = self.emb_loc(safe_l)
        q = self.ptr2_loc_q(torch.cat([ht, e_l, hs_s1], dim=-1))  # [B, 24]

        xe_s1 = x_e[b_idx, safe_s1]  # [B, S_pad, 4]
        k_in = torch.cat([hs, xe_s1], dim=-1)  # [B, S_pad, 28]
        k = self.ptr2_loc_k(k_in)  # [B, S_pad, 24]
        raw = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) * self.inv_sqrt_dg
        return raw.masked_fill(mask2 == 0, MASK_NEG_INF)

    def logits_ptr1_dr(
        self,
        ht: torch.Tensor,
        hs: torch.Tensor,
        dest_op: torch.Tensor,
        mask_ptr1_dr: torch.Tensor,
        n_stations: torch.Tensor,
    ) -> torch.Tensor:
        """Returns `[B, S_pad]` masked logits for station pointer on D7/D8."""
        B, S_pad = mask_ptr1_dr.shape
        device = ht.device
        if hs is None or S_pad == 0:
            return torch.full((B, S_pad), MASK_NEG_INF, device=device, dtype=ht.dtype)

        safe_d = dest_op.clamp(0, V4_N_DESTROY - 1)
        e_d = self.emb_destroy(safe_d)
        q = self.ptr1_dr_q(torch.cat([ht, e_d], dim=-1))  # [B, 24]
        k = self.ptr1_dr_k(hs)  # [B, S_pad, 24]
        raw = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) * self.inv_sqrt_dg
        idx = torch.arange(S_pad, device=device).unsqueeze(0)
        valid = (mask_ptr1_dr > 0) & (idx < n_stations.unsqueeze(1))
        return raw.masked_fill(~valid, MASK_NEG_INF)

    # ------------------------------------------------------------------
    # Deterministic Debug Logits Export (113 floats, 1:1 with C Gate 3)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def debug_logits_flat(self, obs_dict: dict, given_act: dict) -> np.ndarray:
        """
        Compute exact 113-float debug logit vector matching `alns_actor_debug_logits_c`
        in `native/alns_actor_c.h`:
          [0..3]    mode[4]
          [4..10]   loc[7]
          [11..14]  loc_acc[4]
          [15..24]  dest[10]
          [25..32]  rep[8]
          [33..36]  int[4]
          [37..40]  dr_acc[4]
          [41..64]  ptr1_loc[24]
          [65..88]  ptr2_loc[24]
          [89..112] ptr1_dr[24]
        """
        device = next(self.parameters()).device
        batch = pack_obs_batch([obs_dict], device=device)

        ht, hs, _ = self.encode_context(
            batch["g"], batch["x_v"], batch["x_e"], batch["hist"], batch["n_stations"]
        )
        mode = torch.tensor([int(given_act.get("mode", 0))], dtype=torch.long, device=device)
        loc_op = torch.tensor([int(given_act.get("loc_op", 0))], dtype=torch.long, device=device)
        dest_op = torch.tensor([int(given_act.get("destroy_op", 0))], dtype=torch.long, device=device)
        rep_op = torch.tensor([int(given_act.get("repair_op", 0))], dtype=torch.long, device=device)
        intensity = torch.tensor([int(given_act.get("intensity", 0))], dtype=torch.long, device=device)
        s1 = torch.tensor([int(given_act.get("ptr_s1", -1))], dtype=torch.long, device=device)

        l_mode = self.logits_mode(ht, batch["mask_mode"])[0]
        l_loc = self.logits_loc(ht, batch["mask_loc"])[0]
        l_loc_acc = self.logits_loc_acc(ht, loc_op, batch["mask_accept"])[0]
        l_dest = self.logits_dest(ht, mode, batch["mask_destroy"])[0]
        l_rep = self.logits_rep(ht, mode, dest_op, batch["mask_repair"])[0]
        l_int = self.logits_int(ht, dest_op, rep_op, batch["mask_intensity"])[0]
        l_dr_acc = self.logits_dr_acc(ht, mode, dest_op, rep_op, intensity, batch["mask_accept"])[0]
        l_p1_loc = self.logits_ptr1_loc(ht, hs, loc_op, batch["mask_ptr1_loc"], batch["n_stations"])[0]
        l_p2_loc = self.logits_ptr2_loc(
            ht, hs, batch["x_v"], batch["x_e"], loc_op, s1, batch["n_stations"]
        )[0]
        l_p1_dr = self.logits_ptr1_dr(ht, hs, dest_op, batch["mask_ptr1_dr"], batch["n_stations"])[0]

        out = torch.cat(
            [l_mode, l_loc, l_loc_acc, l_dest, l_rep, l_int, l_dr_acc, l_p1_loc, l_p2_loc, l_p1_dr],
            dim=0,
        )
        assert out.numel() == V4_DEBUG_LOGITS_DIM
        return out.cpu().numpy().astype(np.float32)

    # ------------------------------------------------------------------
    # Single-Step Rollout Action Sampling (Training & Evaluation)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_action(self, obs_dict: dict, deterministic: bool = False):
        """
        Autoregressively sample a full factorized action from `obs_dict`.
        Returns `(action_dict, logp_dict, value_float, active_dict)`.
        """
        device = next(self.parameters()).device
        batch = pack_obs_batch([obs_dict], device=device)

        ht, hs, fuse_in = self.encode_context(
            batch["g"], batch["x_v"], batch["x_e"], batch["hist"], batch["n_stations"]
        )
        value = float(self.compute_value(fuse_in)[0].item())

        logps = {k: 0.0 for k in SUBHEAD_NAMES}
        actives = {k: 0 for k in SUBHEAD_NAMES}

        # 1. Mode
        l_mode = self.logits_mode(ht, batch["mask_mode"])
        mode_t, lp_mode, _ = _sample_masked_categorical(l_mode, batch["mask_mode"], deterministic)
        mode = int(mode_t[0].item())
        if mode < 0:
            mode = 1
            mode_t = torch.tensor([1], dtype=torch.long, device=device)
        logps["mode"] = float(lp_mode[0].item())
        actives["mode"] = 1

        loc_op = 0
        dest_op = 0
        rep_op = 0
        intensity = 0
        accept_op = 0
        ptr_s1 = -1
        ptr_s2 = -1

        if mode == 0:
            # Macro-Location
            l_loc = self.logits_loc(ht, batch["mask_loc"])
            loc_t, lp_loc, _ = _sample_masked_categorical(l_loc, batch["mask_loc"], deterministic)
            loc_op = int(loc_t[0].item())
            if loc_op < 0:
                loc_op = 1
                loc_t = torch.tensor([1], dtype=torch.long, device=device)
            logps["loc"] = float(lp_loc[0].item())
            actives["loc"] = 1

            if self.use_graph_pointer and (loc_op in LOC_PTR1_OPS):
                l_p1 = self.logits_ptr1_loc(ht, hs, loc_t, batch["mask_ptr1_loc"], batch["n_stations"])
                m_p1 = (l_p1 > -1.0e8).to(torch.uint8)
                s1_t, lp_p1, _ = _sample_masked_categorical(l_p1, m_p1, deterministic)
                ptr_s1 = int(s1_t[0].item())
                if ptr_s1 >= 0:
                    logps["ptr1_loc"] = float(lp_p1[0].item())
                    actives["ptr1_loc"] = 1
                    if loc_op in LOC_PTR2_OPS:
                        l_p2 = self.logits_ptr2_loc(
                            ht, hs, batch["x_v"], batch["x_e"], loc_t, s1_t, batch["n_stations"]
                        )
                        m_p2 = (l_p2 > -1.0e8).to(torch.uint8)
                        s2_t, lp_p2, _ = _sample_masked_categorical(l_p2, m_p2, deterministic)
                        ptr_s2 = int(s2_t[0].item())
                        if ptr_s2 >= 0:
                            logps["ptr2_loc"] = float(lp_p2[0].item())
                            actives["ptr2_loc"] = 1

            l_acc = self.logits_loc_acc(ht, loc_t, batch["mask_accept"])
            acc_t, lp_acc, _ = _sample_masked_categorical(l_acc, batch["mask_accept"], deterministic)
            accept_op = int(acc_t[0].item())
            if accept_op < 0:
                accept_op = 0
            logps["loc_acc"] = float(lp_acc[0].item())
            actives["loc_acc"] = 1

        elif mode in (1, 3):
            # Micro-DR (1) or Shock (3)
            l_dest = self.logits_dest(ht, mode_t, batch["mask_destroy"])
            dest_t, lp_dest, _ = _sample_masked_categorical(l_dest, batch["mask_destroy"], deterministic)
            dest_op = int(dest_t[0].item())
            if dest_op < 0:
                dest_op = 0
                dest_t = torch.tensor([0], dtype=torch.long, device=device)
            logps["dest"] = float(lp_dest[0].item())
            actives["dest"] = 1

            if self.use_graph_pointer and (dest_op in DR_PTR1_OPS):
                l_pdr = self.logits_ptr1_dr(ht, hs, dest_t, batch["mask_ptr1_dr"], batch["n_stations"])
                m_pdr = (l_pdr > -1.0e8).to(torch.uint8)
                s1_t, lp_pdr, _ = _sample_masked_categorical(l_pdr, m_pdr, deterministic)
                ptr_s1 = int(s1_t[0].item())
                if ptr_s1 >= 0:
                    logps["ptr1_dr"] = float(lp_pdr[0].item())
                    actives["ptr1_dr"] = 1

            l_rep = self.logits_rep(ht, mode_t, dest_t, batch["mask_repair"])
            rep_t, lp_rep, _ = _sample_masked_categorical(l_rep, batch["mask_repair"], deterministic)
            rep_op = int(rep_t[0].item())
            if rep_op < 0:
                rep_op = 0
                rep_t = torch.tensor([0], dtype=torch.long, device=device)
            logps["rep"] = float(lp_rep[0].item())
            actives["rep"] = 1

            if mode == 1:
                l_int = self.logits_int(ht, dest_t, rep_t, batch["mask_intensity"])
                int_t, lp_int, _ = _sample_masked_categorical(l_int, batch["mask_intensity"], deterministic)
                intensity = int(int_t[0].item())
                if intensity < 0:
                    intensity = 1
                    int_t = torch.tensor([1], dtype=torch.long, device=device)
                logps["int"] = float(lp_int[0].item())
                actives["int"] = 1
            else:
                intensity = 3
                int_t = torch.tensor([3], dtype=torch.long, device=device)

            l_acc = self.logits_dr_acc(ht, mode_t, dest_t, rep_t, int_t, batch["mask_accept"])
            acc_t, lp_acc, _ = _sample_masked_categorical(l_acc, batch["mask_accept"], deterministic)
            accept_op = int(acc_t[0].item())
            if accept_op < 0:
                accept_op = 0
            logps["dr_acc"] = float(lp_acc[0].item())
            actives["dr_acc"] = 1
        else:
            # Mode 2: Intensify (terminal leaf)
            accept_op = 0

        act_dict = {
            "mode": mode,
            "loc_op": loc_op,
            "destroy_op": dest_op,
            "repair_op": rep_op,
            "intensity": intensity,
            "accept_op": accept_op,
            "ptr_s1": ptr_s1,
            "ptr_s2": ptr_s2,
        }
        return act_dict, logps, value, actives

    # ------------------------------------------------------------------
    # Batched Action Evaluation for PPO Update
    # ------------------------------------------------------------------
    def evaluate_actions(self, obs_batch: dict, act_batch: dict):
        """
        Evaluate log-probabilities, branch-normalized entropies, active masks,
        and critic values for a minibatch of transitions.

        Returns:
            logp_dict: dict[head_name -> Tensor[B]]
            ent_norm: Tensor[B] (exact branch-normalized entropy)
            active_dict: dict[head_name -> Tensor[B] float32 in {0,1}]
            values: Tensor[B]
        """
        ht, hs, fuse_in = self.encode_context(
            obs_batch["g"],
            obs_batch["x_v"],
            obs_batch["x_e"],
            obs_batch["hist"],
            obs_batch["n_stations"],
        )
        values = self.compute_value(fuse_in)

        mode = act_batch["mode"]
        loc_op = act_batch["loc_op"]
        dest_op = act_batch["destroy_op"]
        rep_op = act_batch["repair_op"]
        intensity = act_batch["intensity"]
        accept_op = act_batch["accept_op"]
        ptr_s1 = act_batch["ptr_s1"]
        ptr_s2 = act_batch["ptr_s2"]

        is_loc = mode == 0
        is_micro = mode == 1
        is_shock = mode == 3
        is_dr = is_micro | is_shock

        # Head 1: Mode (always active)
        l_mode = self.logits_mode(ht, obs_batch["mask_mode"])
        lp_mode, h_mode = _masked_categorical_logprob_entropy(l_mode, obs_batch["mask_mode"], mode)

        # Head 2: Location
        l_loc = self.logits_loc(ht, obs_batch["mask_loc"])
        lp_loc, h_loc = _masked_categorical_logprob_entropy(l_loc, obs_batch["mask_loc"], loc_op)

        # Head 3: Ptr1 Loc
        l_p1_loc = self.logits_ptr1_loc(ht, hs, loc_op, obs_batch["mask_ptr1_loc"], obs_batch["n_stations"])
        m_p1_loc = (l_p1_loc > -1.0e8).to(torch.uint8)
        lp_p1_loc, h_p1_loc = _masked_categorical_logprob_entropy(l_p1_loc, m_p1_loc, ptr_s1)
        loc_uses_p1 = (
            (loc_op == 1) | (loc_op == 2) | (loc_op == 3) | (loc_op == 5) | (loc_op == 6)
        )
        act_p1_loc = (
            is_loc & loc_uses_p1 & (ptr_s1 >= 0) & (m_p1_loc.any(dim=-1))
            if self.use_graph_pointer
            else torch.zeros_like(is_loc)
        )

        # Head 4: Ptr2 Loc
        l_p2_loc = self.logits_ptr2_loc(
            ht, hs, obs_batch["x_v"], obs_batch["x_e"], loc_op, ptr_s1, obs_batch["n_stations"]
        )
        m_p2_loc = (l_p2_loc > -1.0e8).to(torch.uint8)
        lp_p2_loc, h_p2_loc = _masked_categorical_logprob_entropy(l_p2_loc, m_p2_loc, ptr_s2)
        loc_uses_p2 = (loc_op == 2) | (loc_op == 5)
        act_p2_loc = (
            act_p1_loc & loc_uses_p2 & (ptr_s2 >= 0) & (m_p2_loc.any(dim=-1))
            if self.use_graph_pointer
            else torch.zeros_like(is_loc)
        )

        # Head 5: Loc Accept
        l_loc_acc = self.logits_loc_acc(ht, loc_op, obs_batch["mask_accept"])
        lp_loc_acc, h_loc_acc = _masked_categorical_logprob_entropy(
            l_loc_acc, obs_batch["mask_accept"], accept_op
        )

        # Head 6: Destroy
        l_dest = self.logits_dest(ht, mode, obs_batch["mask_destroy"])
        lp_dest, h_dest = _masked_categorical_logprob_entropy(l_dest, obs_batch["mask_destroy"], dest_op)

        # Head 7: Ptr1 DR
        l_p1_dr = self.logits_ptr1_dr(ht, hs, dest_op, obs_batch["mask_ptr1_dr"], obs_batch["n_stations"])
        m_p1_dr = (l_p1_dr > -1.0e8).to(torch.uint8)
        lp_p1_dr, h_p1_dr = _masked_categorical_logprob_entropy(l_p1_dr, m_p1_dr, ptr_s1)
        dr_uses_p1 = (dest_op == 6) | (dest_op == 7)
        act_p1_dr = (
            is_dr & dr_uses_p1 & (ptr_s1 >= 0) & (m_p1_dr.any(dim=-1))
            if self.use_graph_pointer
            else torch.zeros_like(is_dr)
        )

        # Head 8: Repair
        l_rep = self.logits_rep(ht, mode, dest_op, obs_batch["mask_repair"])
        lp_rep, h_rep = _masked_categorical_logprob_entropy(l_rep, obs_batch["mask_repair"], rep_op)

        # Head 9: Intensity (active only in Mode 1)
        l_int = self.logits_int(ht, dest_op, rep_op, obs_batch["mask_intensity"])
        lp_int, h_int = _masked_categorical_logprob_entropy(l_int, obs_batch["mask_intensity"], intensity)

        # Head 10: DR Accept (active in Mode 1 & Mode 3)
        l_dr_acc = self.logits_dr_acc(ht, mode, dest_op, rep_op, intensity, obs_batch["mask_accept"])
        lp_dr_acc, h_dr_acc = _masked_categorical_logprob_entropy(
            l_dr_acc, obs_batch["mask_accept"], accept_op
        )

        # Active float masks
        ones = torch.ones_like(lp_mode)
        f_loc = is_loc.float()
        f_p1_loc = act_p1_loc.float()
        f_p2_loc = act_p2_loc.float()
        f_dr = is_dr.float()
        f_p1_dr = act_p1_dr.float()
        f_micro = is_micro.float()

        active_dict = {
            "mode": ones,
            "loc": f_loc,
            "ptr1_loc": f_p1_loc,
            "ptr2_loc": f_p2_loc,
            "loc_acc": f_loc,
            "dest": f_dr,
            "ptr1_dr": f_p1_dr,
            "rep": f_dr,
            "int": f_micro,
            "dr_acc": f_dr,
        }
        logp_dict = {
            "mode": lp_mode,
            "loc": lp_loc,
            "ptr1_loc": lp_p1_loc,
            "ptr2_loc": lp_p2_loc,
            "loc_acc": lp_loc_acc,
            "dest": lp_dest,
            "ptr1_dr": lp_p1_dr,
            "rep": lp_rep,
            "int": lp_int,
            "dr_acc": lp_dr_acc,
        }

        # Exact Branch-Normalized Entropy:
        # H(Mode) + I_loc * avg_active(H(Loc), H(Ptr1), H(Ptr2), H(LocAcc))
        #         + I_dr  * avg_active(H(Dest), H(Ptr1DR), H(Rep), H(Int), H(DRAcc))
        loc_cnt = (f_loc + f_p1_loc + f_p2_loc + f_loc).clamp(min=1.0)
        loc_ent_avg = (f_loc * h_loc + f_p1_loc * h_p1_loc + f_p2_loc * h_p2_loc + f_loc * h_loc_acc) / loc_cnt

        dr_cnt = (f_dr + f_p1_dr + f_dr + f_micro + f_dr).clamp(min=1.0)
        dr_ent_avg = (
            f_dr * h_dest + f_p1_dr * h_p1_dr + f_dr * h_rep + f_micro * h_int + f_dr * h_dr_acc
        ) / dr_cnt

        ent_norm = h_mode + f_loc * loc_ent_avg + f_dr * dr_ent_avg
        return logp_dict, ent_norm, active_dict, values


# ---------------------------------------------------------------------------
# Batch Packing Helper (Pads Variable S <= 24 to V4_MAX_STATIONS = 24)
# ---------------------------------------------------------------------------
def pack_obs_batch(obs_list: list, device=None) -> dict:
    """Pack a list of `obs_dict` objects into padded float32/uint8 tensors on `device`."""
    B = len(obs_list)
    g = np.zeros((B, V4_G_DIM), dtype=np.float32)
    x_v = np.zeros((B, V4_MAX_STATIONS, V4_V_DIM), dtype=np.float32)
    x_e = np.zeros((B, V4_MAX_STATIONS, V4_MAX_STATIONS, V4_E_DIM), dtype=np.float32)
    hist = np.zeros((B, V4_HIST_H, V4_HIST_DIM), dtype=np.float32)

    mask_mode = np.zeros((B, V4_N_MODES), dtype=np.uint8)
    mask_loc = np.zeros((B, V4_N_LOC), dtype=np.uint8)
    mask_destroy = np.zeros((B, V4_N_DESTROY), dtype=np.uint8)
    mask_repair = np.zeros((B, V4_N_REPAIR), dtype=np.uint8)
    mask_intensity = np.zeros((B, V4_N_INTENSITY), dtype=np.uint8)
    mask_accept = np.zeros((B, V4_N_ACCEPT), dtype=np.uint8)
    mask_ptr1_loc = np.zeros((B, V4_N_LOC, V4_MAX_STATIONS), dtype=np.uint8)
    mask_ptr1_dr = np.zeros((B, V4_MAX_STATIONS), dtype=np.uint8)
    n_stations = np.zeros((B,), dtype=np.int64)

    for i, ob in enumerate(obs_list):
        S = int(ob["n_stations"])
        n_stations[i] = S
        g[i] = ob["g"]
        if S > 0:
            x_v[i, :S] = ob["x_v"][:S]
            x_e[i, :S, :S] = ob["x_e"][:S, :S]
            mask_ptr1_loc[i, :, :S] = ob["mask_ptr1_loc"][:, :S]
            mask_ptr1_dr[i, :S] = ob["mask_ptr1_dr"][:S]
        hist[i] = ob["hist"]
        mask_mode[i] = ob["mask_mode"]
        mask_loc[i] = ob["mask_loc"]
        mask_destroy[i] = ob["mask_destroy"]
        mask_repair[i] = ob["mask_repair"]
        mask_intensity[i] = ob["mask_intensity"]
        mask_accept[i] = ob["mask_accept"]

    def _t(arr, dtype=None):
        t = torch.from_numpy(arr)
        if dtype is not None:
            t = t.to(dtype)
        if device is not None:
            t = t.to(device)
        return t

    return {
        "g": _t(g),
        "x_v": _t(x_v),
        "x_e": _t(x_e),
        "hist": _t(hist),
        "mask_mode": _t(mask_mode),
        "mask_loc": _t(mask_loc),
        "mask_destroy": _t(mask_destroy),
        "mask_repair": _t(mask_repair),
        "mask_intensity": _t(mask_intensity),
        "mask_accept": _t(mask_accept),
        "mask_ptr1_loc": _t(mask_ptr1_loc),
        "mask_ptr1_dr": _t(mask_ptr1_dr),
        "n_stations": _t(n_stations, torch.long),
    }


# ---------------------------------------------------------------------------
# Exact Flat Binary Exporter (`actor_v4_best.bin` -> `native/alns_actor_c.h`)
# ---------------------------------------------------------------------------
def _ordered_actor_tensors(model: StationGraphHistoryPPO) -> list:
    """
    Collect EVERY actor weight/bias tensor in the EXACT layout order documented
    in `native/alns_actor_c.h` (total = 114,509 float32 values).
    """
    tensors = [
        # 1. Graph input projections
        model.v_proj.weight,
        model.v_proj.bias,
        model.e_proj.weight,
        model.e_proj.bias,
    ]
    # 2. 2-Layer Edge-Biased Pre-LN Transformer
    for layer in model.graph_layers:
        tensors.extend(
            [
                layer.ln1.weight,
                layer.ln1.bias,
                layer.qkv.weight,
                layer.qkv.bias,
                layer.out.weight,
                layer.out.bias,
                layer.ln2.weight,
                layer.ln2.bias,
                layer.ff1.weight,
                layer.ff1.bias,
                layer.ff2.weight,
                layer.ff2.bias,
            ]
        )
    # 3. Graph final LayerNorm
    tensors.extend([model.g_final_ln.weight, model.g_final_ln.bias])
    # 4. GRU history encoder (PyTorch r, z, n gate order)
    tensors.extend(
        [
            model.gru.weight_ih_l0,
            model.gru.bias_ih_l0,
            model.gru.weight_hh_l0,
            model.gru.bias_hh_l0,
        ]
    )
    # 5. Context fusion + ResBlock
    tensors.extend(
        [
            model.fuse_in.weight,
            model.fuse_in.bias,
            model.fuse_ln0.weight,
            model.fuse_ln0.bias,
            model.res_ln.weight,
            model.res_ln.bias,
            model.res_fc1.weight,
            model.res_fc1.bias,
            model.res_fc2.weight,
            model.res_fc2.bias,
        ]
    )
    # 6. Action embeddings
    tensors.extend(
        [
            model.emb_mode.weight,
            model.emb_loc.weight,
            model.emb_destroy.weight,
            model.emb_repair.weight,
            model.emb_intensity.weight,
        ]
    )
    # 7. Mode & Location heads
    tensors.extend(
        [
            model.head_mode.weight,
            model.head_mode.bias,
            model.head_loc.weight,
            model.head_loc.bias,
            model.head_loc_acc_1.weight,
            model.head_loc_acc_1.bias,
            model.head_loc_acc_2.weight,
            model.head_loc_acc_2.bias,
        ]
    )
    # 8. Micro-DR / Shock heads
    tensors.extend(
        [
            model.head_dest.weight,
            model.head_dest.bias,
            model.head_rep_1.weight,
            model.head_rep_1.bias,
            model.head_rep_2.weight,
            model.head_rep_2.bias,
            model.head_int_1.weight,
            model.head_int_1.bias,
            model.head_int_2.weight,
            model.head_int_2.bias,
            model.head_dr_acc_1.weight,
            model.head_dr_acc_1.bias,
            model.head_dr_acc_2.weight,
            model.head_dr_acc_2.bias,
        ]
    )
    # 9. Station pointers
    tensors.extend(
        [
            model.ptr1_loc_q.weight,
            model.ptr1_loc_q.bias,
            model.ptr1_loc_k.weight,
            model.ptr2_loc_q.weight,
            model.ptr2_loc_q.bias,
            model.ptr2_loc_k.weight,
            model.ptr1_dr_q.weight,
            model.ptr1_dr_q.bias,
            model.ptr1_dr_k.weight,
        ]
    )
    return tensors


def export_actor_to_bin(model: StationGraphHistoryPPO, bin_path) -> int:
    """
    Export frozen actor weights to little-endian flat binary (`magic=0x56344143`, `version=1`).
    Returns total float32 count written (always `114509`).
    """
    tensors = _ordered_actor_tensors(model)
    chunks = [t.detach().cpu().contiguous().numpy().astype("<f4").ravel() for t in tensors]
    flat = np.concatenate(chunks)
    n_floats = int(flat.size)
    if n_floats != V4_ACTOR_EXPECTED_FLOATS:
        raise RuntimeError(
            f"Exported float count mismatch: got {n_floats}, expected {V4_ACTOR_EXPECTED_FLOATS}"
        )

    out_path = Path(bin_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<IIII",
        V4_ACTOR_MAGIC,
        V4_ACTOR_VERSION,
        1 if model.use_graph_pointer else 0,
        n_floats,
    )
    with out_path.open("wb") as f:
        f.write(header)
        f.write(flat.tobytes())
    return n_floats


# ---------------------------------------------------------------------------
# Semi-MDP GAE & Per-Subaction Clipped PPO Update
# ---------------------------------------------------------------------------
def compute_semi_mdp_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    step_dt_ms: np.ndarray,
    budget_ms: np.ndarray,
    last_value: float = 0.0,
    gae_lambda: float = 0.95,
    gamma_override: float = None,
):
    """
    Compute Semi-MDP Generalized Advantage Estimation with smoothed per-operator
    step durations:
        gamma_t = clip(exp(-step_dt_ms / (0.15 * budget_ms)), 0.92, 0.995)
    Set `gamma_override=0.0` for the myopic `PPO (gamma=0)` ablation.

    Returns `(advantages_f32, returns_f32)`.
    """
    T = len(rewards)
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)

    if gamma_override is not None:
        gammas = np.full(T, float(gamma_override), dtype=np.float64)
    else:
        dt = np.maximum(np.asarray(step_dt_ms, dtype=np.float64), 0.0)
        bud = np.maximum(np.asarray(budget_ms, dtype=np.float64), 1.0)
        gammas = np.clip(np.exp(-dt / (0.04 * bud)), 0.40, 0.86)

    advantages = np.zeros(T, dtype=np.float64)
    gae = 0.0
    for t in range(T - 1, -1, -1):
        not_done = 1.0 - dones[t]
        next_val = last_value if (t == T - 1) else values[t + 1]
        g_t = gammas[t]
        delta = rewards[t] + g_t * not_done * next_val - values[t]
        gae = delta + g_t * gae_lambda * not_done * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)


def ppo_update_step(
    model: StationGraphHistoryPPO,
    optimizer: torch.optim.Optimizer,
    obs_batch: dict,
    act_batch: dict,
    old_logp_dict: dict,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    old_values: torch.Tensor = None,
    clip_eps: float = 0.20,
    vf_coef: float = 0.50,
    ent_coef: float = 0.015,
    vf_clip_eps: float = 0.20,
    max_grad_norm: float = 0.50,
) -> dict:
    """
    Single minibatch PPO update with:
      1. Per-subaction individual ratio clipping (`clip_eps=0.20`) so 5-head variance never explodes.
      2. Exact Branch-Normalized Entropy regularization.
      3. Optional value-function clipping & gradient norm clipping.

    Returns diagnostic stats dict (`policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_frac`).
    """
    new_logp_dict, ent_norm, active_dict, values = model.evaluate_actions(obs_batch, act_batch)

    adv = advantages
    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    B = adv.shape[0]
    per_sample_pg_loss = torch.zeros(B, device=adv.device, dtype=adv.dtype)
    total_active = torch.zeros((), device=adv.device, dtype=adv.dtype)
    total_kl = torch.zeros((), device=adv.device, dtype=adv.dtype)
    total_clipped = torch.zeros((), device=adv.device, dtype=adv.dtype)

    for head in SUBHEAD_NAMES:
        act_m = active_dict[head]
        if not bool((act_m > 0).any()):
            continue
        log_ratio = (new_logp_dict[head] - old_logp_dict[head]).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        head_loss = -torch.min(surr1, surr2)
        per_sample_pg_loss = per_sample_pg_loss + act_m * head_loss

        with torch.no_grad():
            total_active = total_active + act_m.sum()
            approx_kl_h = ((ratio - 1.0) - log_ratio) * act_m
            total_kl = total_kl + approx_kl_h.sum()
            clipped_h = ((ratio - 1.0).abs() > clip_eps).float() * act_m
            total_clipped = total_clipped + clipped_h.sum()

    policy_loss = per_sample_pg_loss.mean()
    entropy_mean = ent_norm.mean()

    if old_values is not None and vf_clip_eps is not None and vf_clip_eps > 0.0:
        v_clipped = old_values + (values - old_values).clamp(-vf_clip_eps, vf_clip_eps)
        vf_loss1 = (values - returns).pow(2)
        vf_loss2 = (v_clipped - returns).pow(2)
        value_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()
    else:
        value_loss = 0.5 * (values - returns).pow(2).mean()

    loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_mean

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if max_grad_norm is not None and max_grad_norm > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()

    denom = total_active.clamp(min=1.0).item()
    return {
        "loss": float(loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "entropy": float(entropy_mean.item()),
        "approx_kl": float(total_kl.item() / denom),
        "clip_frac": float(total_clipped.item() / denom),
    }
