"""
v2 Neural Physical Route Policy (`DroneRoutePolicyV2`):
  - Strictly outputs ONLY physical drone flight destinations (target nodes or return-to-station).
  - Never selects heuristics or search operators.
  - Upgrades over v1:
    1. Joint Target (14D) + Station (8D) `ICAM-MatNet` Graph Transformer (`d_model=96, 4 heads, 3 layers`)
       with 6D directional pairwise distance / log-scale / wind-asymmetry / temporal-shift attention bias.
    2. Zero-copy C-batched vectorized rollout (`B <= 128`) over `BatchEnvV2`.
    3. O(1) incrementally maintained dynamic unvisited global & active-station target pools.
    4. Multi-head biased glimpse + 18D 2-step circulation / chiral / battery-chaining edge scorer.
    5. Event-Triggered Simulation-Guided Beam Search (`ET-SGBS`, 100% pure neural forward rollouts).
"""
from collections import defaultdict
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_wrapper_v2 import (
    BatchEnvV2,
    CTX_SCAL_DIM,
    EDGE_FEAT_DIM,
    FastEnvV2,
    NODE_FEAT_S_DIM,
    NODE_FEAT_T_DIM,
    PAIR_BIAS_DIM,
    STOP_FEAT_DIM,
)


class ICAMBiasedGraphLayer(nn.Module):
    """Pre-Norm Multi-Head Attention with 2D Directional Pairwise Bias (MatNet / ICAM style)."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.bias_scale = nn.Parameter(torch.ones(1, n_heads, 1, 1))

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, h: torch.Tensor, pair_bias_heads: torch.Tensor) -> torch.Tensor:
        """
        h: [M, D]
        pair_bias_heads: [1, H, M, M]
        """
        M, D = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).view(M, 3, self.n_heads, self.head_dim)
        q = qkv[:, 0].permute(1, 0, 2).unsqueeze(0)  # [1, H, M, hd]
        k = qkv[:, 1].permute(1, 0, 2).unsqueeze(0)
        v = qkv[:, 2].permute(1, 0, 2).unsqueeze(0)

        attn_mask = self.bias_scale * pair_bias_heads  # [1, H, M, M]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.squeeze(0).permute(1, 0, 2).contiguous().view(M, D)
        h = h + self.out_proj(out)
        h = h + self.ffn(self.norm2(h))
        return h


@dataclass
class EncodedGraphV2:
    h_all: torch.Tensor          # [N+S, D]
    h_t: torch.Tensor            # [N, D]
    h_s: torch.Tensor            # [S, D]
    glimpse_k: torch.Tensor      # [N, D]
    glimpse_v: torch.Tensor      # [N, D]
    logit_k: torch.Tensor        # [N, D]
    dec_pair_bias: torch.Tensor  # [N+S, N]
    cov_mat: torch.Tensor        # [S, N] float32 (1.0 if open station s covers target j)


class DroneRoutePolicyV2(nn.Module):
    def __init__(
        self,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 3,
        wind_aware: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.head_dim = d_model // n_heads
        self.wind_aware = wind_aware

        # Joint Heterogeneous Node + Pairwise Encoder
        self.target_proj = nn.Sequential(
            nn.Linear(NODE_FEAT_T_DIM, d_model),
            nn.LayerNorm(d_model),
        )
        self.station_proj = nn.Sequential(
            nn.Linear(NODE_FEAT_S_DIM, d_model),
            nn.LayerNorm(d_model),
        )
        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(PAIR_BIAS_DIM, 24),
            nn.SiLU(),
            nn.Linear(24, n_heads),
        )
        self.layers = nn.ModuleList([ICAMBiasedGraphLayer(d_model, n_heads) for _ in range(n_layers)])
        self.enc_norm = nn.LayerNorm(d_model)

        # Static pre-projected keys/values for fast batched decoding
        self.w_gk = nn.Linear(d_model, d_model, bias=False)
        self.w_gv = nn.Linear(d_model, d_model, bias=False)
        self.w_lk = nn.Linear(d_model, d_model, bias=False)
        self.dec_pair_proj = nn.Sequential(
            nn.Linear(PAIR_BIAS_DIM, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

        # Dynamic Step Context & O(1) Unvisited Pool Projections
        self.w_cur = nn.Linear(d_model, d_model, bias=False)
        self.w_dep = nn.Linear(d_model, d_model, bias=False)
        self.w_glob = nn.Linear(d_model, d_model, bias=False)
        self.w_stpool = nn.Linear(d_model, d_model, bias=False)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(CTX_SCAL_DIM, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Candidate 18D Edge Embedding + Direct Physics Residual Scorer
        self.edge_emb_mlp = nn.Sequential(
            nn.Linear(EDGE_FEAT_DIM, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.edge_direct_mlp = nn.Sequential(
            nn.Linear(EDGE_FEAT_DIM, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        # Multi-Head Biased Glimpse
        self.w_gq = nn.Linear(d_model, d_model, bias=False)
        self.w_gout = nn.Linear(d_model, d_model, bias=False)
        self.icam_logit_scale = nn.Parameter(torch.tensor(1.0))

        # Gated Return-to-Station Stop Scorer
        self.stop_mlp = nn.Sequential(
            nn.Linear(d_model + STOP_FEAT_DIM, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

    def encode_from_batch_env(
        self,
        env: FastEnvV2,
        station_types,
        benv: BatchEnvV2,
        bat_reserve_scale: float = 1.0,
    ) -> EncodedGraphV2:
        """Builds C static features into `benv` and runs the ICAM-MatNet encoder ONCE."""
        x_t, x_s, pair_b = benv.setup_static_graph(
            env, station_types, wind_aware=self.wind_aware, bat_reserve_scale=bat_reserve_scale
        )
        N = env.n_targets
        S = env.n_stations

        ht0 = self.target_proj(x_t)
        hs0 = self.station_proj(x_s)
        h = torch.cat([ht0, hs0], dim=0)  # [N+S, D]

        pb_heads = self.pair_bias_mlp(pair_b).permute(2, 0, 1).unsqueeze(0).contiguous()  # [1, H, M, M]
        for layer in self.layers:
            h = layer(h, pb_heads)
        h = self.enc_norm(h)

        h_t = h[:N]
        h_s = h[N:]
        gk = self.w_gk(h_t)
        gv = self.w_gv(h_t)
        lk = self.w_lk(h_t)
        dec_pb = self.dec_pair_proj(pair_b[:, :N, :]).squeeze(-1).contiguous()  # [N+S, N]

        # Coverage matrix [S, N] from pair_b[N:, :N, 2] (`co_cov` channel)
        cov_mat = pair_b[N:, :N, 2].contiguous()

        return EncodedGraphV2(
            h_all=h,
            h_t=h_t,
            h_s=h_s,
            glimpse_k=gk,
            glimpse_v=gv,
            logit_k=lk,
            dec_pair_bias=dec_pb,
            cov_mat=cov_mat,
        )

    def _init_dynamic_pools(self, enc: EncodedGraphV2, B: int, subset_target_indices=None):
        N, D = enc.h_t.shape
        if subset_target_indices is None:
            init_mask = torch.ones((N, 1), dtype=torch.float32)
        else:
            init_mask = torch.zeros((N, 1), dtype=torch.float32)
            if len(subset_target_indices) > 0:
                idx_t = torch.tensor(subset_target_indices, dtype=torch.int64)
                init_mask[idx_t, 0] = 1.0

        masked_ht = enc.h_t * init_mask  # [N, D]
        glob_sum = masked_ht.sum(dim=0, keepdim=True).expand(B, D).clone()
        glob_cnt = init_mask.sum(dim=0, keepdim=True).expand(B, 1).clone()

        # Station unvisited sums: cov_mat [S, N] @ masked_ht [N, D] -> [S, D]
        st_sum0 = torch.matmul(enc.cov_mat, masked_ht)  # [S, D]
        st_cnt0 = torch.matmul(enc.cov_mat, init_mask)  # [S, 1]
        st_sum = st_sum0.unsqueeze(0).expand(B, -1, -1).clone()
        st_cnt = st_cnt0.unsqueeze(0).expand(B, -1, -1).clone()
        return glob_sum, glob_cnt, st_sum, st_cnt

    def _update_dynamic_pools_inplace(
        self,
        enc: EncodedGraphV2,
        visited_j: torch.Tensor,
        glob_sum: torch.Tensor,
        glob_cnt: torch.Tensor,
        st_sum: torch.Tensor,
        st_cnt: torch.Tensor,
    ):
        valid = torch.nonzero(visited_j >= 0, as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            return
        vj = visited_j[valid]  # [V]
        ht_v = enc.h_t[vj]     # [V, D]
        glob_sum[valid] -= ht_v
        glob_cnt[valid] -= 1.0

        cov_v = enc.cov_mat[:, vj].transpose(0, 1).unsqueeze(-1)  # [V, S, 1]
        st_sum[valid] -= cov_v * ht_v.unsqueeze(1)
        st_cnt[valid] -= cov_v

    def step_logits(
        self,
        enc: EncodedGraphV2,
        cand_idx: torch.Tensor,     # [B, K]
        action_mask: torch.Tensor,  # [B, 1+K] uint8
        cur_gidx: torch.Tensor,     # [B]
        dep_si: torch.Tensor,       # [B]
        ctx_scal: torch.Tensor,     # [B, 12]
        edge_f: torch.Tensor,       # [B, K, 18]
        stop_f: torch.Tensor,       # [B, 7]
        glob_sum: torch.Tensor,     # [B, D]
        glob_cnt: torch.Tensor,     # [B, 1]
        st_sum: torch.Tensor,       # [B, S, D]
        st_cnt: torch.Tensor,       # [B, S, 1]
        temperatures=1.0,
        logit_clip: float = 10.0,
    ) -> torch.Tensor:
        B, K = cand_idx.shape
        D = self.d_model
        b_arange = torch.arange(B, dtype=torch.int64)

        dyn_glob = glob_sum / glob_cnt.clamp_min(1.0)
        dyn_st = st_sum[b_arange, dep_si] / st_cnt[b_arange, dep_si].clamp_min(1.0)

        ctx = (
            self.w_cur(enc.h_all[cur_gidx])
            + self.w_dep(enc.h_s[dep_si])
            + self.w_glob(dyn_glob)
            + self.w_stpool(dyn_st)
            + self.ctx_mlp(ctx_scal)
        )  # [B, D]

        e_emb = self.edge_emb_mlp(edge_f)  # [B, K, D]
        pair_b_step = enc.dec_pair_bias[cur_gidx.unsqueeze(1), cand_idx]  # [B, K]

        # Multi-head biased glimpse over feasible candidate targets
        cand_valid = action_mask[:, 1:].bool()  # [B, K]
        any_cand = cand_valid.any(dim=1, keepdim=True)  # [B, 1]
        gk = enc.glimpse_k[cand_idx] + e_emb  # [B, K, D]
        gv = enc.glimpse_v[cand_idx] + e_emb  # [B, K, D]

        qg = self.w_gq(ctx).view(B, self.n_heads, 1, self.head_dim)
        kh = gk.view(B, K, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        vh = gv.view(B, K, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        g_scores = torch.matmul(qg, kh.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, 1, K]
        g_scores = g_scores + pair_b_step.view(B, 1, 1, K)
        # Ensure rows with zero candidates (finished rollouts) don't produce NaN in softmax
        safe_cand_valid = torch.where(any_cand, cand_valid, torch.ones_like(cand_valid))
        g_scores = g_scores.masked_fill(~safe_cand_valid.view(B, 1, 1, K), -1e9)
        g_weights = F.softmax(g_scores, dim=-1)
        g_out = torch.matmul(g_weights, vh).view(B, D)
        g_out = torch.where(any_cand, g_out, torch.zeros_like(g_out))

        q_final = ctx + self.w_gout(g_out)  # [B, D]

        lk = enc.logit_k[cand_idx] + e_emb  # [B, K, D]
        compat = (q_final.unsqueeze(1) * lk).sum(dim=-1) / math.sqrt(D)  # [B, K]
        direct = self.edge_direct_mlp(edge_f).squeeze(-1)                # [B, K]
        raw_cand = compat + direct + self.icam_logit_scale * pair_b_step

        stop_in = torch.cat([q_final, stop_f], dim=-1)
        raw_stop = self.stop_mlp(stop_in)  # [B, 1]

        raw_all = torch.cat([raw_stop, raw_cand], dim=1)  # [B, 1+K]
        if isinstance(temperatures, torch.Tensor):
            scaled = logit_clip * torch.tanh(raw_all / temperatures.view(B, 1))
        else:
            scaled = logit_clip * torch.tanh(raw_all / max(float(temperatures), 1e-4))

        valid_mask = action_mask.bool()
        logits = scaled.masked_fill(~valid_mask, -1e9)
        return logits

    def make_pomo_station_perms(self, S: int, B: int, rng: np.random.Generator = None) -> np.ndarray:
        """Creates diverse station tie-breaker permutations across the B parallel POMO rollouts."""
        perms = np.zeros((B, max(S, 1)), dtype=np.int32)
        if S <= 0:
            return perms
        for b in range(B):
            if b < S:
                # Cyclic shift starting at station b
                for s in range(S):
                    perms[b, (b + s) % S] = s
            elif b < 2 * S:
                # Reverse cyclic shift
                sh = b - S
                for s in range(S):
                    perms[b, (sh - s) % S] = s
            else:
                if rng is not None:
                    perms[b, :S] = rng.permutation(S)
                else:
                    # Deterministic golden-ratio permutation per rollout b
                    order = sorted(range(S), key=lambda s: ((s * 7 + b * 13) % (S + 5), s))
                    for rank, s in enumerate(order):
                        perms[b, s] = rank
        return perms

    def rollout_batch(
        self,
        env: FastEnvV2,
        benv: BatchEnvV2,
        enc: EncodedGraphV2,
        B: int,
        greedy_flags=False,
        temperatures=1.0,
        need_grad: bool = False,
        subset_target_indices=None,
        initial_drone_clocks=None,
        st_perms_np=None,
    ):
        """
        Runs B parallel trajectories simultaneously in C (`BatchEnvV2`) + vectorized PyTorch!
        Returns:
            sum_log_probs: Tensor [B]
            sum_entropies: Tensor [B]
            feas: np.ndarray [B] uint8
            costs: np.ndarray [B] float64
        """
        if st_perms_np is None:
            st_perms_np = self.make_pomo_station_perms(env.n_stations, B)

        active = benv.init_rollouts(
            B,
            subset_target_indices=subset_target_indices,
            initial_drone_clocks=initial_drone_clocks,
            st_perms_np=st_perms_np,
        )
        glob_sum, glob_cnt, st_sum, st_cnt = self._init_dynamic_pools(
            enc, B, subset_target_indices=subset_target_indices
        )

        if isinstance(greedy_flags, bool):
            greedy_mask = torch.full((B,), greedy_flags, dtype=torch.bool)
        else:
            greedy_mask = torch.as_tensor(greedy_flags, dtype=torch.bool)

        sum_lp = torch.zeros((B,), dtype=torch.float32)
        sum_ent = torch.zeros((B,), dtype=torch.float32)
        b_arange = torch.arange(B, dtype=torch.int64)

        grad_ctx = torch.enable_grad() if need_grad else torch.no_grad()
        with grad_ctx:
            while active > 0:
                k_max, cidx, amask, cg, dsi, csc, ef, sf = benv.featurize_step()
                # Clone view slices only when autograd needs saved tensors across in-place C steps
                if need_grad:
                    cidx = cidx.clone()
                    amask = amask.clone()
                    cg = cg.clone()
                    dsi = dsi.clone()
                    csc = csc.clone()
                    ef = ef.clone()
                    sf = sf.clone()
                    g_sum_in = glob_sum.clone()
                    g_cnt_in = glob_cnt.clone()
                    s_sum_in = st_sum.clone()
                    s_cnt_in = st_cnt.clone()
                else:
                    g_sum_in, g_cnt_in, s_sum_in, s_cnt_in = glob_sum, glob_cnt, st_sum, st_cnt

                logits = self.step_logits(
                    enc, cidx, amask, cg, dsi, csc, ef, sf,
                    g_sum_in, g_cnt_in, s_sum_in, s_cnt_in,
                    temperatures=temperatures,
                )
                log_p = F.log_softmax(logits, dim=-1)
                probs = log_p.exp()

                # Sample or argmax per rollout
                if greedy_mask.all():
                    acts = torch.argmax(logits, dim=-1)
                elif (~greedy_mask).all():
                    acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
                else:
                    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    greedy_a = torch.argmax(logits, dim=-1)
                    acts = torch.where(greedy_mask, greedy_a, sampled)

                step_lp = log_p[b_arange, acts]
                # Entropy over valid actions only
                valid_f = amask.to(torch.float32)
                step_ent = -(probs * torch.where(amask.bool(), log_p, torch.zeros_like(log_p)) * valid_f).sum(dim=-1)

                active, vis_j, was_act = benv.apply_actions(acts.to(torch.int32))
                act_f = was_act.to(torch.float32)
                sum_lp = sum_lp + step_lp * act_f
                sum_ent = sum_ent + step_ent * act_f

                self._update_dynamic_pools_inplace(enc, vis_j, glob_sum, glob_cnt, st_sum, st_cnt)

        feas, costs = benv.get_results()
        return sum_lp, sum_ent, feas, costs

    @torch.no_grad()
    def rollout_et_sgbs(
        self,
        env: FastEnvV2,
        benv_main: BatchEnvV2,
        enc: EncodedGraphV2,
        beam_width: int = 4,
        gamma: int = 3,
        max_forks: int = 16,
    ):
        """
        Event-Triggered Simulation-Guided Beam Search (`ET-SGBS`, Choo et al. NeurIPS 2022).
        100% Pure Neural Policy Search:
          - ZERO 2-opt, ZERO relocate, ZERO swap, ZERO ALNS, ZERO MIP!
          - Every trajectory is constructed exclusively by sequential destination choices of `self`.
          - At ambiguous decision steps (`max_prob < 0.78`), branches top-`gamma` neural actions and
            evaluates each branch via greedy neural simulation rollout using scratch slots `M..2M-1`.
        """
        B = beam_width
        assert 2 * B * gamma <= 128

        st_perms = self.make_pomo_station_perms(env.n_stations, B)
        active = benv_main.init_rollouts(B, st_perms_np=st_perms)
        glob_sum, glob_cnt, st_sum, st_cnt = self._init_dynamic_pools(enc, B)

        best_sol = None
        best_cost = 1e18
        forks_used = 0

        while active > 0:
            k_max, cidx, amask, cg, dsi, csc, ef, sf = benv_main.featurize_step()
            logits = self.step_logits(
                enc, cidx, amask, cg, dsi, csc, ef, sf,
                glob_sum, glob_cnt, st_sum, st_cnt,
                temperatures=1.0,
            )
            probs = F.softmax(logits, dim=-1)
            max_p, greedy_acts = probs.max(dim=-1)
            n_valid = amask.sum(dim=-1)

            # Check if ambiguous fork exists among active beam slots
            need_fork = (forks_used < max_forks) and bool(((max_p < 0.78) & (n_valid >= 2)).any().item())

            if not need_fork:
                active, vis_j, _ = benv_main.apply_actions(greedy_acts.to(torch.int32))
                self._update_dynamic_pools_inplace(enc, vis_j, glob_sum, glob_cnt, st_sum, st_cnt)
                continue

            forks_used += 1
            # Expand each beam parent b in 0..B-1 to up to `gamma` distinct valid actions
            M = B * gamma
            benv_main.set_size(M)
            exp_glob_sum = torch.empty((M, self.d_model), dtype=torch.float32)
            exp_glob_cnt = torch.empty((M, 1), dtype=torch.float32)
            exp_st_sum = torch.empty((M, env.n_stations, self.d_model), dtype=torch.float32)
            exp_st_cnt = torch.empty((M, env.n_stations, 1), dtype=torch.float32)
            child_acts = torch.zeros((M,), dtype=torch.int32)
            child_valid_slot = np.zeros((M,), dtype=bool)

            top_k = min(gamma, logits.shape[1])
            _, top_indices = torch.topk(logits, k=top_k, dim=-1)  # [B, top_k]

            # Clone parents into scratch slots B..M-1 first (preserve 0..B-1 until copied!)
            # Put child (b, 0) in slot b, and children (b, g>0) in slot B + b*(gamma-1) + (g-1)
            for b in range(B):
                act0 = int(top_indices[b, 0].item())
                child_acts[b] = act0
                child_valid_slot[b] = True
                exp_glob_sum[b] = glob_sum[b]
                exp_glob_cnt[b] = glob_cnt[b]
                exp_st_sum[b] = st_sum[b]
                exp_st_cnt[b] = st_cnt[b]

                nv_b = int(n_valid[b].item())
                for g in range(1, gamma):
                    slot = B + b * (gamma - 1) + (g - 1)
                    benv_main.clone_slot(b, slot)
                    exp_glob_sum[slot] = glob_sum[b]
                    exp_glob_cnt[slot] = glob_cnt[b]
                    exp_st_sum[slot] = st_sum[b]
                    exp_st_cnt[slot] = st_cnt[b]
                    if g < top_k and g < nv_b:
                        child_acts[slot] = int(top_indices[b, g].item())
                        child_valid_slot[slot] = True
                    else:
                        child_acts[slot] = act0
                        child_valid_slot[slot] = False  # duplicate fallback, penalize in ranking

            # Advance all M children by 1 action in `benv_main`
            active_m, vis_m, _ = benv_main.apply_actions(child_acts)
            self._update_dynamic_pools_inplace(enc, vis_m, exp_glob_sum, exp_glob_cnt, exp_st_sum, exp_st_cnt)

            # Backup 1-step-advanced child states into slots `M..2*M-1` (`2*M <= 128`) and roll `0..M-1` greedily!
            benv_main.set_size(2 * M)
            for m_i in range(M):
                benv_main.clone_slot(m_i, M + m_i)

            # Roll slots 0..M-1 greedily to the end!
            benv_main.set_size(M)
            sim_g_sum = exp_glob_sum.clone()
            sim_g_cnt = exp_glob_cnt.clone()
            sim_s_sum = exp_st_sum.clone()
            sim_s_cnt = exp_st_cnt.clone()
            sim_act = active_m
            while sim_act > 0:
                sk, scidx, samask, scg, sdsi, scsc, sef, ssf = benv_main.featurize_step()
                s_logits = self.step_logits(
                    enc, scidx, samask, scg, sdsi, scsc, sef, ssf,
                    sim_g_sum, sim_g_cnt, sim_s_sum, sim_s_cnt,
                    temperatures=1.0,
                )
                s_acts = torch.argmax(s_logits, dim=-1)
                sim_act, s_vis, _ = benv_main.apply_actions(s_acts.to(torch.int32))
                self._update_dynamic_pools_inplace(enc, s_vis, sim_g_sum, sim_g_cnt, sim_s_sum, sim_s_cnt)

            sim_feas, sim_costs = benv_main.get_results()
            for m_i in range(M):
                if sim_feas[m_i] and sim_costs[m_i] < best_cost:
                    best_cost = float(sim_costs[m_i])
                    best_sol = benv_main.export_rollout_solution(m_i)
                if not child_valid_slot[m_i] or not sim_feas[m_i]:
                    sim_costs[m_i] = 1e18

            # Select top-B children and restore their 1-step-advanced states from backup slots `M + m_i`!
            best_m_indices = np.argsort(sim_costs)[:B]
            benv_main.set_size(2 * M)
            for new_b, win_m in enumerate(best_m_indices):
                benv_main.clone_slot(M + int(win_m), new_b)
                glob_sum[new_b] = exp_glob_sum[win_m]
                glob_cnt[new_b] = exp_glob_cnt[win_m]
                st_sum[new_b] = exp_st_sum[win_m]
                st_cnt[new_b] = exp_st_cnt[win_m]
            benv_main.set_size(B)

            # Check if any of the kept B states are still not done
            _, scidx_chk, samask_chk, _, _, _, _, _ = benv_main.featurize_step()
            # In C, finished states have only dummy amask[0]=1 and cand_cnt=0 (amask[:, 1:].sum()==0)
            active = int((samask_chk[:, 1:].sum(dim=1) > 0).sum().item())

        # Check final beam leaves!
        fin_feas, fin_costs = benv_main.get_results()
        for b in range(B):
            if fin_feas[b] and fin_costs[b] < best_cost:
                best_cost = float(fin_costs[b])
                best_sol = benv_main.export_rollout_solution(b)

        return best_sol, best_cost

    def with_eas_delta(
        self,
        base_enc: EncodedGraphV2,
        delta_ht: torch.Tensor,
        delta_hs: torch.Tensor,
    ) -> EncodedGraphV2:
        """Applies zero-initialized test-time EAS residual embeddings (`delta_ht [N, D]`, `delta_hs [S, D]`)."""
        h_t = base_enc.h_t + delta_ht
        h_s = base_enc.h_s + delta_hs
        h_all = torch.cat([h_t, h_s], dim=0)
        return EncodedGraphV2(
            h_all=h_all,
            h_t=h_t,
            h_s=h_s,
            glimpse_k=self.w_gk(h_t),
            glimpse_v=self.w_gv(h_t),
            logit_k=self.w_lk(h_t),
            dec_pair_bias=base_enc.dec_pair_bias,
            cov_mat=base_enc.cov_mat,
        )

    def rollout_batch_fused_grad(
        self,
        env: FastEnvV2,
        benv: BatchEnvV2,
        enc: EncodedGraphV2,
        B: int,
        greedy_flags=False,
        temperatures=1.0,
        st_perms_np=None,
    ):
        """
        Fused Two-Phase Autograd Rollout for `DroneRoutePolicyV2` (100% pure neural sequential policy):
          - Phase 1: fast `torch.no_grad()` C rollout recording per-step inputs & chosen actions.
          - Phase 2: bucketed `k_max` vectorized `step_logits` replay under `torch.enable_grad()`.
        """
        if st_perms_np is None:
            st_perms_np = self.make_pomo_station_perms(env.n_stations, B)
        active = benv.init_rollouts(B, st_perms_np=st_perms_np)

        if isinstance(greedy_flags, bool):
            greedy_mask = torch.full((B,), greedy_flags, dtype=torch.bool)
        else:
            greedy_mask = torch.as_tensor(greedy_flags, dtype=torch.bool)

        if isinstance(temperatures, torch.Tensor):
            temp_vec = temperatures.to(torch.float32)
        else:
            temp_vec = torch.full((B,), float(temperatures), dtype=torch.float32)

        b_arange = torch.arange(B, dtype=torch.int64)
        buckets = {}

        with torch.no_grad():
            enc_det = EncodedGraphV2(
                h_all=enc.h_all.detach(),
                h_t=enc.h_t.detach(),
                h_s=enc.h_s.detach(),
                glimpse_k=enc.glimpse_k.detach(),
                glimpse_v=enc.glimpse_v.detach(),
                logit_k=enc.logit_k.detach(),
                dec_pair_bias=enc.dec_pair_bias.detach(),
                cov_mat=enc.cov_mat,
            )
            glob_sum_d, glob_cnt_d, st_sum_d, st_cnt_d = self._init_dynamic_pools(enc_det, B)
            rec_steps = []
            while active > 0:
                k_max, cidx, amask, cg, dsi, csc, ef, sf = benv.featurize_step()
                logits = self.step_logits(
                    enc_det, cidx, amask, cg, dsi, csc, ef, sf,
                    glob_sum_d, glob_cnt_d, st_sum_d, st_cnt_d, temperatures=temp_vec,
                )
                probs = F.softmax(logits, dim=-1)
                if greedy_mask.all():
                    acts = torch.argmax(logits, dim=-1)
                elif (~greedy_mask).all():
                    acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
                else:
                    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    greedy_a = torch.argmax(logits, dim=-1)
                    acts = torch.where(greedy_mask, greedy_a, sampled)

                cidx_c = cidx.clone()
                amask_c = amask.clone()
                cg_c = cg.clone()
                dsi_c = dsi.clone()
                csc_c = csc.clone()
                ef_c = ef.clone()
                sf_c = sf.clone()

                active, vis_j, was_act = benv.apply_actions(acts.to(torch.int32))
                rec_steps.append(
                    (k_max, cidx_c, amask_c, cg_c, dsi_c, csc_c, ef_c, sf_c, acts.clone(), vis_j.clone(), was_act.clone())
                )
                self._update_dynamic_pools_inplace(enc_det, vis_j, glob_sum_d, glob_cnt_d, st_sum_d, st_cnt_d)

        feas, costs = benv.get_results()

        with torch.enable_grad():
            glob_sum, glob_cnt, st_sum, st_cnt = self._init_dynamic_pools(enc, B)
            for k_max, cidx_c, amask_c, cg_c, dsi_c, csc_c, ef_c, sf_c, acts_c, vis_c, was_c in rec_steps:
                act_rows = torch.nonzero(was_c > 0, as_tuple=False).squeeze(-1)
                if act_rows.numel() > 0:
                    kb = int(k_max)
                    lst = buckets.setdefault(kb, [[], [], [], [], [], [], [], [], [], [], [], []])
                    lst[0].append(b_arange[act_rows])
                    lst[1].append(cidx_c[act_rows])
                    lst[2].append(amask_c[act_rows])
                    lst[3].append(cg_c[act_rows])
                    lst[4].append(dsi_c[act_rows])
                    lst[5].append(csc_c[act_rows])
                    lst[6].append(ef_c[act_rows])
                    lst[7].append(sf_c[act_rows])
                    lst[8].append(glob_sum[act_rows].clone())
                    lst[9].append(glob_cnt[act_rows].clone())
                    lst[10].append(st_sum[act_rows].clone())
                    lst[11].append((st_cnt[act_rows].clone(), acts_c[act_rows]))
                self._update_dynamic_pools_inplace(enc, vis_c, glob_sum, glob_cnt, st_sum, st_cnt)

            sum_lp = torch.zeros((B,), dtype=torch.float32)
            sum_ent = torch.zeros((B,), dtype=torch.float32)
            step_cnt = torch.zeros((B,), dtype=torch.float32)

            for kb, lst in buckets.items():
                all_b = torch.cat(lst[0], dim=0)
                f_cidx = torch.cat(lst[1], dim=0)
                f_amask = torch.cat(lst[2], dim=0)
                f_cg = torch.cat(lst[3], dim=0)
                f_dsi = torch.cat(lst[4], dim=0)
                f_csc = torch.cat(lst[5], dim=0)
                f_ef = torch.cat(lst[6], dim=0)
                f_sf = torch.cat(lst[7], dim=0)
                f_gs = torch.cat(lst[8], dim=0)
                f_gc = torch.cat(lst[9], dim=0)
                f_ss = torch.cat(lst[10], dim=0)
                f_sc = torch.cat([p[0] for p in lst[11]], dim=0)
                f_acts = torch.cat([p[1] for p in lst[11]], dim=0)

                f_logits = self.step_logits(
                    enc, f_cidx, f_amask, f_cg, f_dsi, f_csc, f_ef, f_sf,
                    f_gs, f_gc, f_ss, f_sc, temperatures=temp_vec[all_b],
                )
                f_log_p = F.log_softmax(f_logits, dim=-1)
                f_probs = f_log_p.exp()
                M_b = all_b.numel()
                row_lp = f_log_p[torch.arange(M_b, dtype=torch.int64), f_acts]
                row_ent = -(f_probs * torch.where(f_amask.bool(), f_log_p, torch.zeros_like(f_log_p))).sum(dim=-1)
                sum_lp.index_add_(0, all_b, row_lp)
                sum_ent.index_add_(0, all_b, row_ent)
                step_cnt.index_add_(0, all_b, torch.ones_like(row_ent))

            mean_ent = sum_ent / step_cnt.clamp_min(1.0)
        return sum_lp, mean_ent, feas, costs

    def run_eas_emb_v2(
        self,
        env: FastEnvV2,
        benv: BatchEnvV2,
        base_enc: EncodedGraphV2,
        best_cost_init: float,
        best_sol_init,
        n_iters: int = 6,
        B_eas: int = 48,
        lr_eas: float = 0.045,
        seed_perms: np.ndarray = None,
    ):
        """
        Pure-Neural Test-Time Efficient Active Search (`EAS-Emb`, Hottung et al. ICLR 2022)
        for `DroneRoutePolicyV2` (`local_search_calls == 0`, zero 2-opt/relocate/swap/ALNS/MIP!).
        """
        delta_ht = nn.Parameter(torch.zeros((env.n_targets, self.d_model), dtype=torch.float32))
        delta_hs = nn.Parameter(torch.zeros((env.n_stations, self.d_model), dtype=torch.float32))
        opt_eas = torch.optim.AdamW([delta_ht, delta_hs], lr=lr_eas, weight_decay=1e-3)

        best_cost = best_cost_init
        best_sol = best_sol_init
        best_dht = torch.zeros_like(delta_ht.data)
        best_dhs = torch.zeros_like(delta_hs.data)

        if seed_perms is None:
            perms_e = self.make_pomo_station_perms(env.n_stations, B_eas)
        else:
            reps = (B_eas + len(seed_perms) - 1) // len(seed_perms)
            perms_e = np.tile(seed_perms, (reps, 1))[:B_eas]

        temps_e = torch.tensor(
            [1.0 if b < 4 else (0.48 if b % 3 == 0 else (0.72 if b % 3 == 1 else 0.95)) for b in range(B_eas)],
            dtype=torch.float32,
        )
        greedy_e = [True] * min(4, B_eas) + [False] * max(0, B_eas - 4)

        for _ in range(n_iters):
            opt_eas.zero_grad()
            enc_cur = self.with_eas_delta(base_enc, delta_ht, delta_hs)
            sum_lp, mean_ent, feas, costs = self.rollout_batch_fused_grad(
                env, benv, enc_cur, B=B_eas, greedy_flags=greedy_e, temperatures=temps_e, st_perms_np=perms_e
            )
            f_idx = np.where(feas.astype(bool))[0]
            for b in f_idx:
                if costs[b] < best_cost:
                    best_cost = float(costs[b])
                    best_sol = benv.export_rollout_solution(int(b))
                    best_dht = delta_ht.data.clone()
                    best_dhs = delta_hs.data.clone()

            if len(f_idx) >= 3:
                cf = costs[f_idx]
                std_c = cf.std()
                if std_c > 1e-6:
                    adv = -(cf - cf.mean()) / (std_c + 1e-5)
                    bonus = (cf <= cf.min() + 1e-6).astype(np.float32) * 0.45
                    adv_t = torch.tensor(adv + bonus - bonus.mean(), dtype=torch.float32)
                    ft = torch.tensor(f_idx, dtype=torch.int64)
                    loss_eas = -(sum_lp[ft] * adv_t).mean() - 0.02 * mean_ent[ft].mean()
                    loss_eas.backward()
                    torch.nn.utils.clip_grad_norm_([delta_ht, delta_hs], 1.0)
                    opt_eas.step()

        with torch.no_grad():
            adapted_enc = self.with_eas_delta(base_enc, best_dht, best_dhs)
        return best_sol, best_cost, adapted_enc

    @torch.no_grad()
    def rollout_et_sgbs_v2_deep(
        self,
        env: FastEnvV2,
        benv_main: BatchEnvV2,
        enc: EncodedGraphV2,
        beam_width: int = 8,
        gamma: int = 4,
        max_forks: int = 48,
        st_perms_init: np.ndarray = None,
    ):
        """
        Full-Horizon State-Deduplicated Pure-Neural `ET-SGBS` (`beam_width=8, gamma=4, max_forks=48`).
        STRICT ZERO 2-opt, ZERO relocate, ZERO swap, ZERO local search, ZERO MIP!
        """
        B = beam_width
        M = B * gamma
        assert 2 * M <= 128

        st_perms = (
            self.make_pomo_station_perms(env.n_stations, B)
            if st_perms_init is None
            else st_perms_init[:B]
        )
        active = benv_main.init_rollouts(B, st_perms_np=st_perms)
        glob_sum, glob_cnt, st_sum, st_cnt = self._init_dynamic_pools(enc, B)

        best_sol = None
        best_cost = 1e18
        forks_used = 0
        step_idx = 0
        cooldown = 0

        while active > 0:
            k_max, cidx, amask, cg, dsi, csc, ef, sf = benv_main.featurize_step()
            logits = self.step_logits(
                enc, cidx, amask, cg, dsi, csc, ef, sf,
                glob_sum, glob_cnt, st_sum, st_cnt, temperatures=1.0,
            )
            probs = F.softmax(logits, dim=-1)
            max_p, greedy_acts = probs.max(dim=-1)
            n_valid = amask.sum(dim=-1)
            is_unfinished = amask[:, 1:].sum(dim=1) > 0

            if cooldown > 0:
                need_fork = False
                cooldown -= 1
            else:
                need_fork = (forks_used < max_forks) and bool(
                    ((max_p < 0.80) & (n_valid >= 2) & is_unfinished).any().item()
                )

            if not need_fork:
                active, vis_j, _ = benv_main.apply_actions(greedy_acts.to(torch.int32))
                self._update_dynamic_pools_inplace(enc, vis_j, glob_sum, glob_cnt, st_sum, st_cnt)
                step_idx += 1
                continue

            forks_used += 1
            if env.n_targets >= 120:
                cooldown = 1

            benv_main.set_size(M)
            exp_glob_sum = torch.empty((M, self.d_model), dtype=torch.float32)
            exp_glob_cnt = torch.empty((M, 1), dtype=torch.float32)
            exp_st_sum = torch.empty((M, env.n_stations, self.d_model), dtype=torch.float32)
            exp_st_cnt = torch.empty((M, env.n_stations, 1), dtype=torch.float32)
            child_acts = torch.zeros((M,), dtype=torch.int32)
            child_valid_slot = np.zeros((M,), dtype=bool)
            child_parent = np.zeros((M,), dtype=np.int32)

            top_k = min(gamma, logits.shape[1])
            _, top_indices = torch.topk(logits, k=top_k, dim=-1)

            for b in range(B):
                act0 = int(top_indices[b, 0].item())
                child_acts[b] = act0
                child_valid_slot[b] = True
                child_parent[b] = b
                exp_glob_sum[b] = glob_sum[b]
                exp_glob_cnt[b] = glob_cnt[b]
                exp_st_sum[b] = st_sum[b]
                exp_st_cnt[b] = st_cnt[b]

                nv_b = int(n_valid[b].item())
                for g in range(1, gamma):
                    slot = B + b * (gamma - 1) + (g - 1)
                    benv_main.clone_slot(b, slot)
                    child_parent[slot] = b
                    exp_glob_sum[slot] = glob_sum[b]
                    exp_glob_cnt[slot] = glob_cnt[b]
                    exp_st_sum[slot] = st_sum[b]
                    exp_st_cnt[slot] = st_cnt[b]
                    if g < top_k and g < nv_b:
                        child_acts[slot] = int(top_indices[b, g].item())
                        child_valid_slot[slot] = True
                    else:
                        child_acts[slot] = act0
                        child_valid_slot[slot] = False

            active_m, vis_m, _ = benv_main.apply_actions(child_acts)
            self._update_dynamic_pools_inplace(enc, vis_m, exp_glob_sum, exp_glob_cnt, exp_st_sum, exp_st_cnt)

            # Capture post-step state signatures to eliminate duplicate clones in the beam!
            _, _, _, post_cg, post_dsi, _, _, _ = benv_main.featurize_step()
            g_hash = torch.round(exp_glob_sum[:, :4] * 250.0).to(torch.int64)

            benv_main.set_size(2 * M)
            for m_i in range(M):
                benv_main.clone_slot(m_i, M + m_i)

            benv_main.set_size(M)
            sim_g_sum = exp_glob_sum.clone()
            sim_g_cnt = exp_glob_cnt.clone()
            sim_s_sum = exp_st_sum.clone()
            sim_s_cnt = exp_st_cnt.clone()
            sim_act = active_m
            while sim_act > 0:
                sk, scidx, samask, scg, sdsi, scsc, sef, ssf = benv_main.featurize_step()
                s_logits = self.step_logits(
                    enc, scidx, samask, scg, sdsi, scsc, sef, ssf,
                    sim_g_sum, sim_g_cnt, sim_s_sum, sim_s_cnt, temperatures=1.0,
                )
                s_acts = torch.argmax(s_logits, dim=-1)
                sim_act, s_vis, _ = benv_main.apply_actions(s_acts.to(torch.int32))
                self._update_dynamic_pools_inplace(enc, s_vis, sim_g_sum, sim_g_cnt, sim_s_sum, sim_s_cnt)

            sim_feas, sim_costs = benv_main.get_results()
            for m_i in range(M):
                if sim_feas[m_i] and sim_costs[m_i] < best_cost:
                    best_cost = float(sim_costs[m_i])
                    best_sol = benv_main.export_rollout_solution(m_i)
                if not child_valid_slot[m_i] or not sim_feas[m_i]:
                    sim_costs[m_i] = 1e18

            ranked_m = np.argsort(sim_costs)
            selected = []
            seen_sigs = set()
            parent_cnt = defaultdict(int)
            max_per_parent = 2 if step_idx < 8 else B
            for m_i in ranked_m:
                m_int = int(m_i)
                if sim_costs[m_int] >= 1e17:
                    break
                sig = (
                    int(post_cg[m_int].item()),
                    int(post_dsi[m_int].item()),
                    int(exp_glob_cnt[m_int, 0].item()),
                    tuple(g_hash[m_int].tolist()),
                )
                if sig in seen_sigs or parent_cnt[int(child_parent[m_int])] >= max_per_parent:
                    continue
                seen_sigs.add(sig)
                parent_cnt[int(child_parent[m_int])] += 1
                selected.append(m_int)
                if len(selected) == B:
                    break

            if len(selected) < B:
                for m_i in ranked_m:
                    m_int = int(m_i)
                    if m_int not in selected:
                        selected.append(m_int)
                        if len(selected) == B:
                            break

            benv_main.set_size(2 * M)
            for new_b, win_m in enumerate(selected[:B]):
                benv_main.clone_slot(M + int(win_m), new_b)
                glob_sum[new_b] = exp_glob_sum[win_m]
                glob_cnt[new_b] = exp_glob_cnt[win_m]
                st_sum[new_b] = exp_st_sum[win_m]
                st_cnt[new_b] = exp_st_cnt[win_m]
            benv_main.set_size(B)

            _, _, samask_chk, _, _, _, _, _ = benv_main.featurize_step()
            active = int((samask_chk[:, 1:].sum(dim=1) > 0).sum().item())
            step_idx += 1

        fin_feas, fin_costs = benv_main.get_results()
        for b in range(B):
            if fin_feas[b] and fin_costs[b] < best_cost:
                best_cost = float(fin_costs[b])
                best_sol = benv_main.export_rollout_solution(b)

        return best_sol, best_cost
