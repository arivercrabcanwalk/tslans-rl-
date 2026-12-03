"""
PyTorch Graph-Attention & Physics-Aligned Autoregressive Policy Network (`DroneRoutePolicy`).

STRICT ARCHITECTURAL CONTRACT:
  - The RL policy ONLY directly selects physical drone flight destinations
    (target node IDs or return-to-station depot for battery swap).
  - It NEVER selects metaheuristic operators.
  - Every step enforces exact physical feasibility masking (coverage radius,
    battery capacity Q_s/Q_l, station duration T_s/T_l, SABS single-SD rule).
  - Supports both Calm-Air mode (wind channels = 0) and Spatiotemporal Wind mode.
"""
import ctypes
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_wrapper import FastEnv, MAX_NODES


class GraphAttentionEncoder(nn.Module):
    def __init__(self, in_dim=8, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.depot_proj = nn.Linear(5, d_model)

    def forward(self, target_feats, station_feats):
        # target_feats: (1, N, in_dim), station_feats: (1, S, 5)
        h_t = self.encoder(self.input_proj(target_feats))  # (1, N, d)
        h_s = self.depot_proj(station_feats)               # (1, S, d)
        return h_t.squeeze(0), h_s.squeeze(0)


class DroneRoutePolicy(nn.Module):
    """
    Autoregressive physical route constructor for heterogeneous stations & drones.
    """
    def __init__(self, d_model=64, wind_aware=False):
        super().__init__()
        self.d_model = d_model
        self.wind_aware = wind_aware
        self.encoder = GraphAttentionEncoder(in_dim=8, d_model=d_model, n_heads=4, n_layers=2)

        # Context dim: h_cur(d) + h_depot(d) + global_pool(d) + 10 scalar state/wind features
        self.ctx_proj = nn.Sequential(
            nn.Linear(d_model * 3 + 10, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.key_proj = nn.Linear(d_model, d_model, bias=False)

        # Pairwise physics edge scorer (12 dynamic step-edge features -> scalar bias)
        self.edge_mlp = nn.Sequential(
            nn.Linear(12, 48),
            nn.GELU(),
            nn.Linear(48, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )

        # Return-to-depot (end current trip early to swap battery) scorer
        self.stop_mlp = nn.Sequential(
            nn.Linear(d_model + 6, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.logit_clip = 10.0

    def encode_instance(self, env: FastEnv, station_types):
        """Compute static node and station embeddings for a given station configuration."""
        device = next(self.parameters()).device
        N = env.n_targets
        S = env.n_stations
        scale = max(
            max(t["x"] for t in env.targets + env.stations),
            max(t["y"] for t in env.targets + env.stations),
            14000.0,
        )

        open_stations = [(si, st, station_types[si]) for si, st in enumerate(env.stations) if station_types[si] > 0]
        t_feats = np.zeros((1, N, 8), dtype=np.float32)
        for j, tg in enumerate(env.targets):
            tx, ty = tg["x"], tg["y"]
            cov_cnt = 0
            cov_ld = 0.0
            min_d = 1e9
            nearest_ang = 0.0
            for si, st, kind in open_stations:
                rad = 5000.0 if kind == 2 else 4000.0
                d = env.c.dist[st["id"]][tg["id"]]
                if d <= rad:
                    cov_cnt += 1
                    if kind == 2:
                        cov_ld = 1.0
                    if d < min_d:
                        min_d = d
                        nearest_ang = math.atan2(ty - st["y"], tx - st["x"])
            # Average distance to 3 nearest targets (local cluster density)
            dists_nn = sorted(
                env.c.dist[tg["id"]][other["id"]]
                for k, other in enumerate(env.targets)
                if k != j
            )[: min(3, max(1, N - 1))]
            nn3 = sum(dists_nn) / len(dists_nn) / 2000.0

            t_feats[0, j, 0] = tx / scale
            t_feats[0, j, 1] = ty / scale
            t_feats[0, j, 2] = min(min_d, 6000.0) / 5000.0
            t_feats[0, j, 3] = math.cos(nearest_ang)
            t_feats[0, j, 4] = math.sin(nearest_ang)
            t_feats[0, j, 5] = min(cov_cnt, 4) / 4.0
            t_feats[0, j, 6] = cov_ld
            t_feats[0, j, 7] = nn3

        s_feats = np.zeros((1, S, 5), dtype=np.float32)
        for si, st in enumerate(env.stations):
            kind = station_types[si]
            rad = 5000.0 if kind == 2 else (4000.0 if kind == 1 else 0.0)
            cnt = sum(1 for tg in env.targets if kind > 0 and env.c.dist[st["id"]][tg["id"]] <= rad)
            s_feats[0, si, 0] = st["x"] / scale
            s_feats[0, si, 1] = st["y"] / scale
            s_feats[0, si, 2] = 1.0 if kind == 1 else 0.0
            s_feats[0, si, 3] = 1.0 if kind == 2 else 0.0
            s_feats[0, si, 4] = cnt / max(N, 1)

        t_tensor = torch.from_numpy(t_feats).to(device)
        s_tensor = torch.from_numpy(s_feats).to(device)
        h_t, h_s = self.encoder(t_tensor, s_tensor)
        k_t = self.key_proj(h_t)
        return h_t, h_s, k_t

    def rollout_solution(
        self,
        env: FastEnv,
        station_types,
        greedy=False,
        temperature=1.0,
        pre_encoded=None,
        subset_target_indices=None,
        initial_drone_clocks=None,
        fixed_routes=None,
    ):
        """
        Autoregressively constructs physical multi-trip drone routes by selecting
        target destinations or depot returns at every step.

        Supports both:
          - Full-instance route generation (`subset_target_indices=None`)
          - Partial sub-problem physical route reconstruction (`subset_target_indices` given)

        Returns: (solution_dict, sum_log_probs_tensor, total_cost_float, feasible_bool)
        """
        device = next(self.parameters()).device
        N = env.n_targets
        S = env.n_stations

        if pre_encoded is None:
            h_t, h_s, k_t = self.encode_instance(env, station_types)
        else:
            h_t, h_s, k_t = pre_encoded

        global_pool = h_t.mean(dim=0)

        # Initialize visited mask: 1 = already served, 0 = needs service
        visited = np.zeros(N, dtype=np.uint8)
        if subset_target_indices is not None:
            visited[:] = 1
            for idx in subset_target_indices:
                visited[idx] = 0

        # Precompute coverage matrix & coverage degree per target among opened stations
        cov_by_st = [[False] * N for _ in range(S)]
        cov_deg = [0] * N
        for si, kind in enumerate(station_types):
            if kind == 0:
                continue
            rad = 5000.0 if kind == 2 else 4000.0
            sid = env.station_ids[si]
            for j, tid in enumerate(env.target_ids):
                if env.c.dist[sid][tid] <= rad:
                    cov_by_st[si][j] = True
                    cov_deg[j] += 1

        for j in range(N):
            if not visited[j] and cov_deg[j] == 0:
                return None, torch.tensor(0.0, device=device), 1e18, False

        # Precompute target nearest-neighbor ordering for fast chaining lookahead
        nn_order = []
        for j, tid in enumerate(env.target_ids):
            order = sorted(
                (k for k in range(N) if k != j),
                key=lambda k: env.c.dist[tid][env.target_ids[k]],
            )
            nn_order.append(order[:8])

        # Active drone states: list of dicts (si, di, is_ld, cap, max_dur, rad, clock, routes)
        routes = [
            [[list(t) for t in fixed_routes[si][0]], [list(t) for t in fixed_routes[si][1]]]
            if fixed_routes is not None else [[], []]
            for si in range(S)
        ]
        drones = []
        for si, kind in enumerate(station_types):
            if kind == 0:
                continue
            if kind == 2:
                c0 = initial_drone_clocks[si][0] if initial_drone_clocks else 0.0
                c1 = initial_drone_clocks[si][1] if initial_drone_clocks else 0.0
                drones.append({"si": si, "di": 0, "is_ld": 1.0, "cap": 1.00, "max_dur": 600.0, "rad": 5000.0, "clock": c0, "exhausted": False})
                drones.append({"si": si, "di": 1, "is_ld": 0.0, "cap": 0.81, "max_dur": 600.0, "rad": 5000.0, "clock": c1, "exhausted": False})
            else:
                c1 = initial_drone_clocks[si][1] if initial_drone_clocks else 0.0
                drones.append({"si": si, "di": 1, "is_ld": 0.0, "cap": 0.81, "max_dur": 480.0, "rad": 4000.0, "clock": c1, "exhausted": False})

        log_probs = []
        vis_c = env._vis
        feas_c = env._feas
        dt_to_c = env._dt_to
        e_step_c = env._e_step
        dt_ret_c = env._dt_ret
        tw_go_c = env._tw_go
        tw_ret_c = env._tw_ret
        va = 15.0

        remaining_unvisited = int(np.sum(visited == 0))
        safety_guard = 0

        while remaining_unvisited > 0:
            safety_guard += 1
            if safety_guard > N * 6 + 50:
                return None, torch.tensor(0.0, device=device), 1e18, False

            # Select active drone with earliest clock that still covers >= 1 unvisited target
            # Tie-break in favor of LD (-d['is_ld']) so high-capacity drones claim distant 4-target loops
            candidates_dr = []
            for d in drones:
                if d["exhausted"]:
                    continue
                si = d["si"]
                if any((visited[j] == 0 and cov_by_st[si][j]) for j in range(N)):
                    candidates_dr.append(d)
            if not candidates_dr:
                return None, torch.tensor(0.0, device=device), 1e18, False

            candidates_dr.sort(key=lambda d: (round(d["clock"] * 0.2, 2), -d["is_ld"], d["si"]))
            dr = candidates_dr[0]
            si = dr["si"]
            di = dr["di"]
            depot_id = env.station_ids[si]
            sx, sy = env.c.x[depot_id], env.c.y[depot_id]

            # Build ONE physical trip for drone `dr` starting from `depot_id` at `dr['clock']`
            cur_node = depot_id
            t_cur = dr["clock"]
            rem_bat = dr["cap"]
            rem_dur = dr["max_dur"] - t_cur
            cur_trip = []

            while True:
                for j in range(N):
                    vis_c[j] = visited[j]
                env.lib.compute_step_Transition(
                    ctypes.byref(env.c),
                    cur_node,
                    depot_id,
                    t_cur,
                    rem_bat,
                    rem_dur,
                    dr["rad"],
                    vis_c,
                    feas_c,
                    dt_to_c,
                    e_step_c,
                    dt_ret_c,
                    tw_go_c,
                    tw_ret_c,
                )
                feas_indices = [j for j in range(N) if feas_c[j] == 1]

                if not feas_indices:
                    if not cur_trip:
                        dr["exhausted"] = True
                    else:
                        dt_back = env.leg_minutes(cur_node, depot_id, t_cur)
                        t_cur += dt_back
                        dr["clock"] = t_cur
                        routes[si][di].append(cur_trip)
                    break

                # Current return time if we stopped right now (0 if at depot)
                dt_cur_ret = 0.0 if cur_node == depot_id else env.leg_minutes(cur_node, depot_id, t_cur)
                cx, cy = env.c.x[cur_node], env.c.y[cur_node]
                cur_ang = 0.0 if cur_node == depot_id else math.atan2(cy - sy, cx - sx)

                # Wind lookahead features at station (zeroed if calm or not wind_aware)
                if self.wind_aware and env.wind_dict.get("enabled", False):
                    wx0, wy0 = env.query_wind(cx, cy, t_cur)
                    wx30, wy30 = env.query_wind(sx, sy, t_cur + 30.0)
                    wx60, wy60 = env.query_wind(sx, sy, t_cur + 60.0)
                    w_vec = [wx0 / va, wy0 / va, wx30 / va, wy30 / va, wx60 / va, wy60 / va]
                else:
                    w_vec = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

                h_cur = h_s[si] if cur_node == depot_id else h_t[env.tid_to_idx[cur_node]]
                h_dep = h_s[si]
                state_scalars = torch.tensor(
                    [rem_bat, rem_dur / 600.0, dr["is_ld"], len(cur_trip) / 4.0] + w_vec,
                    dtype=torch.float32,
                    device=device,
                )
                ctx_in = torch.cat([h_cur, h_dep, global_pool, state_scalars], dim=0)
                q = self.ctx_proj(ctx_in)  # (d_model,)

                # Build edge physics features for feasible targets
                M = len(feas_indices)
                edge_np = np.zeros((M, 12), dtype=np.float32)
                min_detour = 1e9
                for m_idx, j in enumerate(feas_indices):
                    tid = env.target_ids[j]
                    dt_g = dt_to_c[j]
                    dt_r = dt_ret_c[j]
                    e_st = e_step_c[j]
                    detour = dt_g + dt_r - dt_cur_ret
                    if detour < min_detour:
                        min_detour = detour
                    rem_after = rem_bat - e_st - dt_r * 0.018
                    d_st = env.c.dist[depot_id][tid] / 5000.0
                    ang_j = math.atan2(env.c.y[tid] - sy, env.c.x[tid] - sx)
                    ang_cos = 1.0 if cur_node == depot_id else math.cos(ang_j - cur_ang)

                    # Nearest still-unvisited neighbor covered by same station
                    nn_d = 1.5
                    for nb in nn_order[j]:
                        if visited[nb] == 0 and cov_by_st[si][nb]:
                            nn_d = env.c.dist[tid][env.target_ids[nb]] / 2000.0
                            break

                    tw_g = tw_go_c[j] if self.wind_aware else 0.0
                    tw_r = tw_ret_c[j] if self.wind_aware else 0.0

                    edge_np[m_idx, 0] = dt_g / 10.0
                    edge_np[m_idx, 1] = dt_r / 10.0
                    edge_np[m_idx, 2] = detour / 10.0
                    edge_np[m_idx, 3] = rem_after
                    edge_np[m_idx, 4] = d_st
                    edge_np[m_idx, 5] = ang_cos
                    edge_np[m_idx, 6] = min(cov_deg[j], 3) / 3.0
                    edge_np[m_idx, 7] = min(nn_d, 2.5)
                    edge_np[m_idx, 8] = dr["is_ld"]
                    edge_np[m_idx, 9] = len(cur_trip) / 4.0
                    edge_np[m_idx, 10] = tw_g
                    edge_np[m_idx, 11] = tw_r

                idx_tensor = torch.tensor(feas_indices, dtype=torch.long, device=device)
                edge_tensor = torch.from_numpy(edge_np).to(device)
                attn_scores = torch.mv(k_t[idx_tensor], q) / math.sqrt(self.d_model)
                edge_scores = self.edge_mlp(edge_tensor).squeeze(-1)
                cand_logits = self.logit_clip * torch.tanh(attn_scores + edge_scores)

                # If already mid-trip (len(cur_trip) >= 1), append RETURN_TO_DEPOT option
                can_stop_early = len(cur_trip) >= 1
                if can_stop_early:
                    tw_cur_ret = 0.0
                    if self.wind_aware and env.wind_dict.get("enabled", False):
                        d_cr = env.c.dist[cur_node][depot_id]
                        if d_cr > 1e-9:
                            wx_r, wy_r = env.query_wind(0.5 * (cx + sx), 0.5 * (cy + sy), t_cur + 0.5 * dt_cur_ret)
                            tw_cur_ret = (wx_r * (sx - cx) / d_cr + wy_r * (sy - cy) / d_cr) / va
                    stop_in = torch.cat(
                        [
                            q,
                            torch.tensor(
                                [dt_cur_ret / 10.0, min_detour / 10.0, rem_bat, len(cur_trip) / 4.0, tw_cur_ret, dr["is_ld"]],
                                dtype=torch.float32,
                                device=device,
                            ),
                        ],
                        dim=0,
                    )
                    stop_logit = self.logit_clip * torch.tanh(self.stop_mlp(stop_in).squeeze(-1))
                    all_logits = torch.cat([cand_logits, stop_logit.unsqueeze(0)], dim=0)
                else:
                    all_logits = cand_logits

                if greedy:
                    choice_pos = int(torch.argmax(all_logits).item())
                    log_p = F.log_softmax(all_logits, dim=0)[choice_pos]
                else:
                    scaled = all_logits / max(temperature, 1e-3)
                    probs = F.softmax(scaled, dim=0)
                    dist_cat = torch.distributions.Categorical(probs=probs)
                    sampled = dist_cat.sample()
                    choice_pos = int(sampled.item())
                    log_p = dist_cat.log_prob(sampled)

                log_probs.append(log_p)

                if can_stop_early and choice_pos == M:
                    # Physical action: return to station depot now and swap battery
                    t_cur += dt_cur_ret
                    dr["clock"] = t_cur
                    routes[si][di].append(cur_trip)
                    break

                chosen_j = feas_indices[choice_pos]
                chosen_tid = env.target_ids[chosen_j]
                dt_g = dt_to_c[chosen_j]
                e_st = e_step_c[chosen_j]
                cur_trip.append(chosen_tid)
                visited[chosen_j] = 1
                remaining_unvisited -= 1
                t_cur += dt_g + env.c.svc_time[chosen_tid]
                rem_bat -= e_st
                rem_dur = dr["max_dur"] - t_cur
                cur_node = chosen_tid

        sol = {"station_types": list(station_types), "routes": routes}
        ok, total_cost, _, _, _ = env.eval_solution(sol)
        sum_lp = torch.stack(log_probs).sum() if log_probs else torch.tensor(0.0, device=device)
        return sol, sum_lp, total_cost, ok
