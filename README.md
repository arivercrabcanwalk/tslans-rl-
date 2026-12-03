# H-DRL-ALNS (V4.2): Hierarchical Physics-Aware Matheuristic Deep RL for Drone Station Location & Routing in Calm Air and Spatiotemporal Dynamic Wind

Complete, self-contained, **zero-tolerance (`tol = 0.0`)** research codebase extending **Peisong Liu, Xiangpei Hu & Chun Cheng (*European Journal of Operational Research* 334, 285–300, 2026)** on the Location-Routing Problem with Heterogeneous Stations and Drones (**LRP-HSD**) across **Calm Air**, **Spatiotemporal Dynamic Wind**, **Severe Gusts**, **True Zero-Shot Non-Vortex Wind OOD**, and **True Zero-Shot Large-Scale OOD (`N = 180..240, S = 12..16`)**.

---

## 1. V4.2 (`H-DRL-ALNS`) Core Architecture & Innovations

1. **Strictly Orthogonal 28-Operator Physics-Aware Portfolio (`3` Constructive + `25` Iterative Pure-C Operators)**:
   - **Tier 0 — Constructive (`C1–C3`, isolated in 2×2 factorial `A1`)**: `C1` Wind-Aware RCL GRASP Cover (`WAR-GRASP-Cover`), `C2` Capacitated Lagrangean CFLP (`Lag-CFLP-Init`), `C3` Dominance-Pruned $3^S$ Bitboard Pareto Seeder (`DomCover-Pool`, hard-gated to `S <= 12`).
   - **Tier 1 — Iterative Location (`L1–L7`)**: `L1` Depth-2 Tabu Composite Exchange, `L2` Cardinality $\pm 1$ Open/Close, `L3` Atomic `SABS+SABS → DABS` Consolidation, `L4` Atomic `DABS → SABS+SABS` Split, `L5` Exact `uint64_t` Bitmask Pool-UFLP BnB Jump, `L6` 1-for-1 Aero-Anchor Swap, `L7` Dual-Tier Right-Sizing & Ejection Purge — all with **Zero-Discard `ReAnchorTrip`** and 64-bit Zobrist Tabu.
   - **Tier 2 — Destroy (`D1–D10`)**: Worst Marginal-Time (`D1`), Spatiotemporal Shaw (`D2`), Efficiency Whole-Trip (`D3`), Uniform Random (`D4`), Generic Aerodynamic Drag (`D5`, zero vortex bias), Wind-Phase Regret (`D6`), Heterogeneous LD/SD Battery Bottleneck (`D7`), Inter-Station Overlap Boundary (`D8`), SISR Adjacent/Split String (`D9`), Historical Neighbor-Graph Arc Mismatch (`D10`).
   - **Tier 3 — Repair (`R1–R8`)**: Cascade-Aware Greedy (`R1`), True Incremental Regret-2/3 (`R2`), Tailwind-Alignment & Battery-Headroom (`R3`), Wind-Phase Bucketed + Capped Bitmask-DP (`R4`), Convex Shadow-Price Load Balance (`R5`), Split-Merge & 1-Level Ejection Chain (`R6`), SISR Blink Multi-Order (`R7`), Pure-C `uint32_t` Bitmask Micro-Set-Partitioning Elite Pool Recombination (`R8`).
2. **Station-Graph Transformer + History GRU + Factorized Pointer PPO**:
   - **52D scale-invariant global state** + **2-layer Edge-Biased Pre-LN Station-Graph Transformer** (`d = 24, H = 4, FFN = 48`, incumbent-dirty cached) + **6-step History GRU** (`32D`) controlling Mode Gate (`4`), Location/Destroy/Conditional-Repair (`P(R|s,D)`), Intensity `q` (`4`), Scale-Invariant Acceptance (`4`), and **Bilinear Station Pointers `(s1*, s2*)`**.
   - **Time-Aware Semi-MDP GAE** (`gamma_t = clip(exp(-dt / (0.04 * T)), 0.40, 0.86)`) + PBRS + wall-clock penalty + entropy regularization, balancing high step throughput with multi-step credit assignment.
3. **Pure Single-Threaded C Deployment (Zero GPU, Zero Python↔C IPC at Test Time)**:
   - Exported flat actor weights (`checkpoints/actor_v4_full.bin`, `114,509` float32 weights) executed natively inside `native/alns_actor_c.h` (`< 1.5e-6` logit parity vs PyTorch; **`1.1%–1.8%`** wall-clock inference share across all dynamic-wind & OOD suites, fully billed inside the identical `CLOCK_MONOTONIC` timer).

---

## 2. Headline V4.2 Benchmark Results (Equal Wall-Clock, Single-Threaded Pure-C, `2,446/2,446` `tol = 0.0` Audited)

### A. Dynamic Wind & True Zero-Shot OOD Suites (Strict 3-Tier Attribution + Holm-Bonferroni Wilcoxon)

All primary solvers (`A0`) start from the **exact same `greedy.build` initial solution** under identical wall-clock budgets.

| Benchmark Suite (Budget / Maps) | `Calm-TSALNS` (in Wind) | `Author-Wind-C` (Eq-Time) | `URS` (25-op) | `Tuned-RW` (25-op) | `Tuned-MAB` (25-op) | `MLP-GRU` (Op-Only) | `V4-ZeroShot` ($\beta=0$) | **`V4-Full` (`H-DRL-ALNS`)** | End-to-End vs `Calm` | Pure Algo vs `Author-C` | Pure RL vs `MAB` ($p_{\text{holm}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2 `Wind-HD 30`** (`W_dyn`, 15s, 5 seeds) | 1209.26 | 1218.55 | 1167.85 | 1163.55 | 1166.79 | 1160.82 | 1157.37 | **1157.29** | **-4.30%** (Fly **-24.9%**) | **-5.03%** (Ctrl **-13.1%**) | **-9.50** (`30/30`, $1.02\times 10^{-8}$) |
| **B3a Operational `Bft 3–4`** (30 maps, 15s) | 1218.10 | 1220.34 | 1168.29 | 1163.51 | 1166.91 | 1159.62 | 1157.21 | **1157.08** | **-5.01%** (Fly **-28.2%**) | **-5.18%** (Ctrl **-13.5%**) | **-9.83** (`30/30`, $1.02\times 10^{-8}$) |
| **B3b Severe Gust `Bft 5–6`** (30 maps, 15s) | 1235.67 | 1224.02 | 1168.94 | 1164.91 | 1168.60 | 1161.21 | **1157.53** | **1157.77** | **-6.30%** (Fly **-33.2%**) | **-5.41%** (Ctrl **-14.0%**) | **-10.82** (`30/30`, $1.02\times 10^{-8}$) |
| **B4a Zero-Shot Non-Vortex OOD** (`Shear/Front`, 20 maps, 15s) | 1087.74 | 1112.22 | 1055.11 | 1052.75 | 1054.98 | 1050.57 | **1048.06** | **1048.81** | **-3.58%** (Fly **-21.1%**) | **-5.70%** (Ctrl **-14.5%**) | **-6.17** (`20/20`, $1.05\times 10^{-5}$) |
| **B4b Zero-Shot Large OOD** (`12_180..16_240`, 12 maps, 25s) | 1705.25 | 1726.33 | 1628.21 | 1625.46 | 1629.56 | 1617.70 | **1615.97** | **1616.90** | **-5.18%** (Fly **-28.5%**) | **-6.34%** (Ctrl **-16.2%**) | **-12.66** (`12/12`, $2.69\times 10^{-3}$) |

### B. Official Calm-120 Benchmark (B1, Liu et al. EJOR 2026 Table 1, 120 Maps × 5 Seeds)

| Method (`avg 3.75s` equal wall-clock vs Paper `6.94s`) | Avg Cost | Best Cost | Spread (`Avg−Best`) | Gap vs MIP LB (`454.99`) | Optimality Gap Closure | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Liu et al. (2026) Table 1 **Gurobi UB** (`1h`) | `465.59` | — | — | `+10.60` (`+2.33%`) | — | `V4-Full` beats Gurobi UB by **`-5.93%`** (`9_95`) & **`-5.57%`** (`10_110`) |
| Liu et al. (2026) Table 1 **TSALNS** (`6.94s`) | `457.65` | `456.74` | `0.911` | `+2.66` (`+0.585%`) | — | Published baseline |
| Audited `P2-ImproveGuard` Reproduction | `459.64` | `458.28` | `1.361` | `+4.65` (`+1.023%`) | — | Strict zero-tolerance reproduction |
| Same-Machine `Author-Calm-C` (`3.75s`) | `458.07` | `457.44` | `0.637` | `+3.08` (`+0.678%`) | — | Pure-C exact port |
| **`V4-Full` (`H-DRL-ALNS`, `3.75s`)** | **`455.56`** | **`455.41`** | **`0.153`** (`-83.2%`) | **`+0.57` (`+0.126%`)** | **`-78.5%`** (vs Paper)<br>**`-81.5%`** (vs `Author-C`) | Beats Paper Best (`456.74`), `60/60` wins on `5_35..10_110` vs `Author-C`, **`>10×` Time-to-Target speedup** |

### C. B2 Component Ablation Ladder & 2×2 Constructive Factorial (`Wind-HD 30`, 15s)
- **Monotonic Degradation on Every Removal**: `V4-Full` (**`1157.29`**) < `V4-ZeroShot` (`1157.37`) < `w/o L5` (`1157.41`) < `w/o R8` (`1157.72`) < `gamma=0` (`1160.32`, `+3.03`, $p=2.46\times 10^{-3}$) < `w/o D->R` (`1160.52`, `+3.24`, $p=9.13\times 10^{-8}$) < `MLP-GRU Op-Only` (`1160.82`, `+3.54`, $p=9.13\times 10^{-8}$) < `V4 w/o {L5,R4,R8}` (`1165.61`, beating `MAB w/o {L5,R4,R8}` `1173.61` by `-8.00` RMB!) < `w/o R4` (`1166.39`, `+9.10`) < `Tuned-MAB` (`1166.79`, `+9.50`).
- **2×2 Constructive Factorial (`C1–C3` init time billed)**: `Author-Wind-C` improves `1218.55 → 1197.54` (`-21.01` RMB); `V4-Full` improves `1157.29 → 1157.00` (`-61.55` RMB / **`-5.05%`** vs `A0 Author-Wind-C`).

---

## 3. Publication Figures (300 DPI)

| Calm-120 Closure & Anytime Convergence | 3-Tier Dynamic Wind & OOD Attribution |
| :---: | :---: |
| ![Calm and Anytime](figures/v4_fig1_calm_and_anytime.png) | ![Wind 3-Tier Attribution](figures/v4_fig2_wind_3tier_attribution.png) |

| Ablation Ladder & 2×2 Factorial | Policy Forensics & C Inference Share |
| :---: | :---: |
| ![Ablations and 2x2](figures/v4_fig3_ablations_and_2x2.png) | ![Policy Forensics](figures/v4_fig4_policy_forensics.png) |

![Density and Large-Scale OOD Scaling](figures/v4_fig5_density_and_ood_scaling.png)

---

## 4. Reproducibility & Verification Quickstart

### Build Pure-C Engine (Zero OpenMP, Exact IEEE-754)
```bash
# Linux x86_64
gcc -O3 -march=native -ffp-contract=off -fno-fast-math -fPIC -shared native/alns_engine_v4.c -o native/libalns_v4.so -lm

# macOS arm64
cc  -O3 -ffp-contract=off -fno-fast-math -fPIC -shared native/alns_engine_v4.c -o native/libalns_v4.dylib -lm
```

### Verify All 5 Pre-Training Gates & Re-Audit All 2,446 Witnesses (`tol = 0.0`)
```bash
python3 -u src/test_v4_gates.py --gates 1,2,3,4,5 --op-calls 20
python3 -u src/audit_and_figures_v4.py
```

### Full Training & Benchmark Pipeline
```bash
./run_remote_pipeline_v4.sh
```

---

## 5. Repository Layout

- `native/`:
  - **V4.2 Engine**: `alns_v4_types.h`, `alns_physics_v4.h`, `alns_ops_loc_v4.h`, `alns_ops_dr_v4.h`, `alns_actor_c.h`, `alns_engine_v4.c`.
  - **V1–V3 Archive**: `env_kernel.c`, `env_kernel_v2.c`, `env_kernel_v3.c`.
- `src/`:
  - **V4.2 Suite**: `env_wrapper_v4.py`, `rl_selector_v4.py`, `test_v4_gates.py`, `train_v4_selector.py`, `run_v4_benchmarks.py`, `audit_and_figures_v4.py`.
  - **Standalone Auditor**: `independent_auditor.py` (stdlib-only `tol = 0.0` verifier).
  - **V1–V3 Archive**: `*_v2.py`, `*_v3.py`, etc.
- `checkpoints/`:
  - **V4.2 Frozen Actors**: `actor_v4_full.{pt,bin}` (`actor_v4_best.bin`), `actor_v4_op_only.{pt,bin}`, `actor_v4_gamma0.{pt,bin}`, `actor_v4_no_dr.{pt,bin}`, `tuned_baselines_v4.json`.
  - **V1–V3 Archive**: `calm_policy_v3.pt`, `wind_policy_v3.pt`, etc.
- `data/`: Locked `TEST_MANIFEST.json` (`SHA-256: 008f8267bfe76a07c40d599457cd04c314fea781499b80dc0737ee6e41e8d3ea`), `wind_hd_test/`, `density_sweep/`.
- `results/`:
  - **V4.2**: `V4_GLOBAL_AUDIT_RECEIPT.json` (`2,446/2,446` feasible), `V4_STATISTICAL_SUMMARY.json`, `v4_training_log.json`, `v4_benchmarks/` (all B1–B4 CSVs, telemetry JSONs, OOD instances, and 2,446 compressed `.json.gz` witnesses).
  - **V1–V3 Archive**: `V3_GLOBAL_AUDIT_RECEIPT.json`, `V1_V2_V3_COMPARISON.json`, `v3_calm_120/`, `v3_wind_hd/`.
- `figures/`: `v4_fig1_calm_and_anytime.png` .. `v4_fig5_density_and_ood_scaling.png` (plus V1–V3 archive figures).

---

## 6. Previous Release Archive (`v3` Summary)

- **Calm-120 (`120 × 5` seeds)**: `Pure Calm-RL v3 = 457.10` (`0` local search, beats Paper Avg `457.65`); `Calm-RL-TSALNS v3 = 455.23` (exact global $3^S$ Clique-SPP optimum).
- **Wind-HD 30 (`W_dyn`)**: `Pure Wind-RL v3 = 1166.95` (`78.4%` TUR); `Wind-RL-TSALNS v3 = 1152.59` (`85.7%` TUR).
- **Cross-Platform Audit**: `360/360` witnesses passed `tol = 0.0` (`results/V3_GLOBAL_AUDIT_RECEIPT.json`).
