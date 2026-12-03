# CODEX MASTER PROMPT — V4.2 `H-DRL-ALNS` (Top-Journal EJOR / COR / TRC Implementation Spec)

> **Usage**: Feed this entire prompt directly to Codex inside `/Users/xxx/Downloads/last/wind_rl_lrphsd/` to implement the complete, Reviewer-#2-approved **V4.2** codebase.

---

## ROLE & MISSION

You are implementing **V4.2 (`H-DRL-ALNS`: Hierarchical Physics-Aware Matheuristic Deep Reinforcement Learning Adaptive Large Neighborhood Search)** inside the existing workspace `/Users/xxx/Downloads/last/wind_rl_lrphsd/` (with read-only reference archive `/Users/xxx/Downloads/last/liu_tsalns_reproduction/`).

Your goal is to build a **top-journal-grade (EJOR / COR / TRC), zero-tolerance (`tol = 0.0`), zero-cheating, equal-wall-clock** research codebase where **Deep RL controls operator selection, target-station entity selection (Station-Graph Pointer), destroy intensity, and acceptance dynamics** over an expanded, strictly orthogonal, physics-aware LRP-HSD operator portfolio across **Calm Air** and **Spatiotemporal Dynamic Wind**.

---

## 0. NON-NEGOTIABLE SCIENTIFIC, PHYSICS & ANTI-CHEATING GUARDRAILS

Read and obey EVERY guardrail below without exception:

1. **Read-Only Protection**: NEVER modify `/Users/xxx/Downloads/last/liu_tsalns_reproduction/`, `data/TEST_MANIFEST.json` (must keep exact SHA-256 `008f8267bfe76a07c40d599457cd04c314fea781499b80dc0737ee6e41e8d3ea`), or any existing `v1`/`v2`/`v3` results/checkpoints/scripts. Create cleanly namespaced `*_v4.*` files and `results/v4_*` / `checkpoints/*_v4*` / `figures/v4_*`.
2. **Zero-Tolerance Exact Physics Parity (`tol = 0.0`)**:
   - Every single solution produced by every solver/baseline MUST pass standalone stdlib-only `src/independent_auditor.py` (`audit_solution_zero_tol`, `tol = 0.0`) on both Linux `x86_64` and macOS `arm64`.
   - Reuse the exact IEEE-754 physics primitives from `native/env_kernel_v3.c` (`eval_wind_vec_v3`, `leg_flight_minutes_v3` with 6-point midpoint quadrature, `eval_single_trip_v3`, `eval_drone_schedule_v3`, `dp_schedule_trips_wind`, `dp_station_two_drone_wind`, `polish_station_routes_v3`).
   - Compile ALL C libraries with `-O3 -ffp-contract=off -fno-fast-math -fPIC -shared` and **STRICTLY NO `-fopenmp`** (prevents `libgomp` vs PyTorch MKL `libiomp5` spin-lock deadlocks across 36 CPU workers).
   - **Zero mutable static globals** in C: every solver instance owns a heap-allocated `ALNSEngineV4` struct with its own `xoshiro256**` PRNG.
   - **Mandatory Uniform-Wind Physics Unit Test**: verify that for any closed loop in a uniform constant wind field, total flight time & energy strictly exceeds calm air ($E_{\text{uniform}} > E_{\text{calm}}$).
3. **Zero Vortex-Specific Overfitting**:
   - **FORBIDDEN**: Do NOT write any operator or state feature that reads `vortex_amp`, `center_x/y`, `L_x/y`, `vortex_omega`, `gust_seed`, or hardcodes vortex chirality!
   - Every wind-aware operator and state feature MUST query ONLY the generic black-box flight-time/energy oracle (`leg_flight_minutes_v3` / `eval_single_trip_v3`) so V4 generalizes zero-shot to **Calm Air**, **Cellular Vortex Wind**, **Non-Vortex Shear-Jet Wind**, **Moving Synoptic-Front Wind**, and **Real Meteorological Reanalysis Wind**.
4. **Equal-Start & Equal-Hardware Fairness**:
   - **Primary Benchmark (`A0` Equal Start)**: `Author-Wind-C`, `URS-ALNS`, `Tuned-RW-ALNS`, `Tuned-Factored-MAB-ALNS`, `MLP-GRU PPO (Op-Only)`, `V4-ZeroShot (beta=0)`, and `V4-Full` MUST ALL start from the **exact same `greedy.build` initial solution** (identical $f_0$ at $t=0$).
   - **2×2 Constructive Factorial (`A0` vs `A1: C1–C3`)**: Evaluate the new constructive station-building operators (`C1–C3`) ONLY in an explicit 2×2 factorial matrix `{A0: greedy.build, A1: C1–C3} × {Author-Wind-C, V4-Full}`, strictly billing `C1–C3` initialization time inside the shared wall-clock budget.
   - **Pure Single-Threaded C Deployment**: Export the frozen PPO Actor weights to a flat binary (`checkpoints/actor_v4_best.bin`) executed by a pure-C forward pass (`native/alns_actor_c.h`) inside `libalns_v4.so`. **Zero GPU, zero Python↔C IPC at test time.** Charge 100% of state-extraction + graph-transformer + GRU + pointer inference wall-clock inside the exact same `CLOCK_MONOTONIC` timer used by all baselines.
5. **C Port Fidelity of Author Baseline**:
   - Port Liu et al. (EJOR 2026)'s exact Two-Stage ALNS (`4 location + 5 local search + 4 destroy + 4 repair + roulette wheel + SA`, fixing only the `swap4` coverage radius check and supporting both calm and wind physics) into `libalns_v4.so` as `Author-Calm-C` / `Author-Wind-C`.
   - **Mandatory Fidelity Gate**: Before running any wind benchmark, verify `Author-Calm-C` reproduces Liu et al. Table 1 mean (`457.65`) within `<= 0.25%` at Liu's iteration count (`o500/l500/a270`), AND use same-machine `Author-Calm-C` as the primary apples-to-apples CPU speedup baseline.
6. **Strict Train / Validation / Test Seed Isolation**:
   - Synthetic training seeds: `[20000, 49999)` (disjoint coords, targets, wind realizations).
   - Synthetic validation seeds: `[50000, 50999)` (used ONLY for checkpoint selection and hyperparameter tuning of `RW-ALNS` & `MAB-ALNS`).
   - Held-out test sets: Official Liu Calm-120 + Locked `data/TEST_MANIFEST.json` (`90000+` `Wind-HD 30` & `Sweep 30`) + new OOD test seeds `[95000, 96000)` (`Operational Bft 3–4`, `Severe Gust Bft 5–6`, `Non-Vortex Shear/Front OOD`, `Large-Scale N=180..240, S=12..16`).
7. **Zero Big-$M$ Strawman Recourse**:
   - Every test instance across all wind regimes MUST be pre-verified feasible for single-target round-trip sorties from at least one covering station.
   - Evaluate `Calm-TSALNS (in Wind)` using `independent_auditor.execute_with_safe_recourse` (minimum-cost deterministic feasible recourse — zero arbitrary Big-$M$ penalties; separately log recourse swap count and infeasibility rate % if any).
8. **Strict Metric Honesty on `>= 5%` Claims**:
   - ALWAYS report **Total System Cost** first and prominently, alongside secondary decomposition columns: **Fixed Cost (`FC`)**, **Mandatory Service Cost (`5.0 * N`)**, **Controllable Cost (`Total - 5N`)**, **Pure Flight Cost (`Fly`)**, **Wall-Clock Time**, and **Tailwind Utilization (`TUR`) / Strong-Headwind Ratio**.
   - On Official Calm-120 (`Table 1`), exact HiGHS MIP Dual Lower Bound is `454.99` (`max possible = -0.58%` vs Paper Avg `457.65`), so NEVER fabricate a `-5%` claim on Calm-120 Total Cost — report near-exact optimality closure (`<= 455.3`), same-machine CPU speedup (`>50–80%`), Pure Flight Cost reduction (`-5% to -8%` on `N>=65`), and `-5.68% / -6.04%` vs Table 1 Gurobi UB (`10_110 / 9_95`).
   - Strictly separate **three gaps** in all wind tables:
     1. **End-to-End Wind-Aware Gain**: `V4` vs `Calm-TSALNS (in Wind)` (target `-5.5% to -9.5%` Total Cost across `W_dyn`, Bft 3–4, Bft 5–6, Shear/Front OOD, and `N=180..240`);
     2. **Pure Algorithmic Gain (Equal Time, Equal Init)**: `V4` vs `Author-Wind-C` (target `-3.5% to -6.5%` Total Cost on Operational/Strong Wind & Large-Scale `N=180..240`, `-10% to -16%` Controllable Cost);
     3. **Pure RL Policy Gain (Identical 25-Operator C Pool, Equal Time)**: `V4-Full` & `V4-ZeroShot` vs `URS-ALNS`, `Tuned-RW-ALNS`, `Tuned-Factored-MAB-ALNS`, and `MLP-GRU PPO (Op-Only)` (statistically significant at Holm-Bonferroni corrected Wilcoxon $p < 0.01$).

---

## 1. COMPLETE V4.2 OPERATOR PORTFOLIO (3 Constructive + 25 Strictly Orthogonal Iterative Operators)

All operators run natively inside `native/alns_engine_v4.c` on an L2-cache-resident flat `ALNSSolutionV4` struct with **incremental dirty-station evaluation (`eval_station_v4`)** and **zero hot-path `malloc`**.

### Shared Infrastructure
- **Zero-Discard Incremental Trip Re-Anchoring (`reanchor_trip`)**: Given trip `r = (v_1..v_L)` moving from `old_s` to `(new_s, new_drone_type)`, keep `(v_1..v_L)` intact, test both forward `(v_1..v_L)` and reversed `(v_L..v_1)` orientations via exact `eval_single_trip_v3`, accept the cheaper feasible orientation directly; if infeasible, attempt 1-node peel (eject only the single farthest/highest-energy node to unrouted pool `U`, keeping `L-1` nodes intact) before falling back to unrouting `r`.
- **Instance-Local Bounded Elite Trip Pool (`ElitePoolV4`)**: Initialized **empty at the start of every single run**, capacity `4096` canonical feasible trips deduplicated by `(target_set, station, drone_type)` with an `O(1)` inverted index `pool_by_target[j]`. Updated identically on every accepted/elite solution across **ALL** solvers (`URS / RW / MAB / MLP-GRU / V4-ZeroShot / V4-Full`), strictly billed to wall-clock.
- **Strong Non-Pointer Heuristic Station Scorer (Fairness Lock)**: For `URS / RW / MAB / MLP-GRU PPO` (which do not have the Station-Graph Pointer), `L2, L3, L4, L6, L7, D7, D8` MUST use a genuine OR heuristic scorer (empirical shadow-price reduced cost $\bar{c}$, utilization slack, stem-cost delta, aerodynamic drag stress — NEVER uniform random!).

### A. Tier 0 — Constructive Station-Building Operators (`C1–C3`, Tested ONLY in 2×2 Factorial `A1`)
1. **`C1` (`WAR-GRASP-Cover`)** *(Prins et al. 2006 4OR; Dukkanci et al. 2021 TRC)*: Precompute epoch-averaged black-box wind round-trip stem cost $\bar{c}_{s,i}$ and effective-reach cover bitboard $a_{s,i,k}$ over $H=5$ shift epochs ($H=1$ if `w=0`). Greedy-randomized RCL selection minimizing $(F_k + \alpha_{\text{stem}} \sum_{i \in U_{s,k}} \bar{c}_{s,i}/\bar{L}_k) / \sum_{i \in U_{s,k}} w_i$ with coverage-degree weights $w_i$, followed by redundant-station prune (`~0.4 ms` precomp + `15 µs`/draw).
2. **`C2` (`Lag-CFLP-Init`)** *(Prins et al. 2007 TS LRGTS; Contardo et al. 2014 JOC)*: Capacitated heterogeneous facility-location Lagrangean relaxation (dualizing assignment constraints with Polyak subgradient ascent, $I_{\text{sub}}=35$ iterations, decomposing by station via exact knapsack sorting). Produces workload-balanced siting $\mathbf{y}^{\text{Lag}}$ AND initial target shadow prices $\boldsymbol{\lambda}^{\text{Lag}}$ (`~0.6 ms`).
3. **`C3` (`DomCover-Pool`)** *(Schneider & Löffler 2019 TS; Vichitkunakorn et al. 2024 EJOR)*: Dominance-pruned $3^S$ bitboard Branch-and-Bound Pareto seeder (top-8 diverse configs by min fixed cost and fixed+stem surrogate). **HARD GATE**: execute ONLY when `S <= 12`, hard-capped at `100,000` expanded states AND `<= 20.0 ms` wall-clock! For `S > 12`, `A1` automatically runs `C1 + C2` only.

### B. Tier 1 — 7 Strictly Orthogonal Iterative Location Operators (`L1–L7`, Mode 0)
Every move checks exact `uint64_t` cover bitboards before routing, uses a 64-bit Zobrist **Config Tabu List** (tenure `8..16`), preserves all unmodified stations' routes (`ReAnchorTrip`), and marks only changed stations `dirty`:
1. **`L1` (`TBSA-CompExch`)** *(Schneider & Löffler 2019 TS)*: Depth-2 tabu composite multi-station config tree (coupled 2-site transitions like *Close-1+Upgrade-1*, *Open-1+Close-2*, *Swap+Downgrade*), ranked by fast `ReAnchorTrip` surrogate, executing full repair on top-2 children (`0.2–0.5 ms`, **cooldown $\ge 15$ steps**).
2. **`L2` (`RI-OpenClose`)** *(Hemmelmayr et al. 2012 COR)*: Pure cardinality $\pm 1$ move — opens closed station $s_1^*$ (`0 → 1/2`, migrating boundary trips with positive saving) OR cover-safely closes open station $s_1^*$ (`1/2 → 0`, re-anchoring all trips onto neighbors). Target $s_1^*$ is selected by **Station-Graph Pointer** in V4 (or dual reduced-cost + utilization heuristic in non-pointer baselines) (`60–150 µs`).
3. **`L3` (`Consol-2to1`)** *(Koç et al. 2016 EJOR; Liu et al. 2026 EJOR)*: Atomic heterogeneous consolidation `SABS + SABS → DABS` (nets `-12.2` fixed cost!) around anchor site $s_c$, inheriting inner trips onto SD and outer/high-energy trips onto LD (`80 µs`, pointer-guided on $(s_1^*, s_2^*)$).
4. **`L4` (`Deconsol-1to2`)**: Atomic heterogeneous split `DABS → SABS + SABS` when wind-inflated stems or shift saturation overload a DABS, partitioning trips along principal stem axis and splitting oversized LD trips at their highest-energy arc (`80 µs`, pointer-guided on $s_1^*$).
5. **`L5` (`Pool-UFLP-Jump`)** *(Contardo et al. 2014 J.Heur.; Rave et al. 2023 EJOR)*: Pure-C `uint64_t` bitmask exact trip-cluster Location-Reallocation BnB over all current trips $g_1..g_M$ ($M \le 64$) and $S \le 24$ stations with exact forward/reverse `ReAnchorTrip` cost matrix $a_{g,s,k}$ (optional no-good cut $\mathbf{y} \neq \mathbf{y}^{\text{cur}}$ on stagnation). **HARD CAPS**: `MAX_BB_NODES = 50,000` AND `<= 3.0 ms` abort timer, **cooldown $\ge 15$ steps**!
6. **`L6` (`Aero-Anchor-Swap`)** *(Dukkanci et al. 2021 TRC; Bruni et al. 2023 TRC)*: **Sole** 1-for-1 spatial hub relocation swap (`open s1* ↔ closed s2*`, $\Delta F = 0$), minimizing exact trip-endpoint stem flight time + battery margin via black-box oracle (reduces to exact trip-endpoint Weber-median relocation at `w=0`; `40 µs`, pointer-guided on $(s_1^*, s_2^*)$).
7. **`L7` (`Dual-Tier-RightSize & Eject`)** *(Prins et al. 2007 TS; Schiffer & Walther 2018 TS; Hof et al. 2017 TRB)*: **Sole** `SABS ↔ DABS` tier upgrade/downgrade guided by empirical target shadow prices $\pi_i = \Delta_{\text{rem}}(i) + \mu_s(\tau_i^{\text{svc}} + \Delta_{\text{rem}}(i)/c_t)$ PLUS 1-close + 1-neighbor-upgrade ejection purge (`-12.2` net fixed cost) (`30–70 µs`, pointer-guided on $s_1^*$).

### C. Tier 2 — 10 Strictly Orthogonal Destroy Operators (`D1–D10`, Modes 1 & 3)
Every destroy receives controlled target count $q$ from Tier 4, strips empty trips cleanly, and marks touched stations `dirty`:
1. **`D1` — Randomized Worst Marginal-Time Destroy**: Exact removal saving $\Delta_i$ (allowing emptying 1-node stubs!), Ropke-Pisinger rank bias $u^4$.
2. **`D2` — Spatiotemporal Shaw Relatedness Destroy**: Seed-grown cluster minimizing normalized distance + arrival epoch diff + same-station indicator + local wind-heading cosine alignment (`w=0`: spatial-temporal-station Shaw).
3. **`D3` — Efficiency-Biased Whole-Trip Ruin**: Removes complete high flight-time/target & 1-node stub trips atomically until $|U| \ge q$.
4. **`D4` — Uniform Random Diversification Destroy**: Uniform sample of $q$ targets.
5. **`D5` — General Aerodynamic Energy-Inefficiency Drag Destroy** *(Zero Vortex Bias)*: Ranks legs by excess aerodynamic energy/time drag $\Delta E_{ij}/d_{ij}$ via black-box oracle (`w=0` fallback: excess chord ratio $d_{ij}/\max(\text{nn3}(i), \text{nn3}(j))$).
6. **`D6` — Wind-Phase Mismatch Time-Window Destroy**: Ranks targets by temporal wind-phase regret $RT_w(s_i, i, t_i) - \min_p RT_w(s_i, i, t_p)$ (`w=0` fallback: makespan-tail bottleneck on highest-utilization drones).
7. **`D7` — Heterogeneous Battery-Bottleneck (LD/SD) Destroy**: Pointer-selectable station $s_1^*$ (or highest mismatch station); jointly removes near-ceiling SD trips ($E > 0.90 B_{\text{SD}}, L \le 2$) and under-packed LD trips ($E < 0.60 B_{\text{LD}}$).
8. **`D8` — Inter-Station Overlap-Boundary Destroy**: Pointer-selectable station $s_1^*$ (or global overlap set $V_{\text{ov}}$); targets multi-covered boundary nodes by wind-adjusted Voronoi regret.
9. **`D9` — SISR Adjacent & Split String Removal** *(Christiaens & Vanden Berghe 2020 TS)*: Removes contiguous intra-trip substrings (50% adjacent string, 50% split-string preserving an internal core block!) across $k_s$ spatially adjacent trips (`L_max = 6`, `0.02–0.08 ms`).
10. **`D10` — Historical Neighbor-Graph Arc-Mismatch Removal** *(Pisinger & Ropke 2007 COR)*: Maintains instance-local per-drone-class best directed-arc matrix $f^*_k(u,v)$ (`k ∈ {LD, SD}`, ~80 KB in L2 cache) updated on elite solutions; removes $q$ nodes with highest normalized mismatch $(f^*_k(p_i, i) + f^*_k(i, s_i))/(2 Z_{\text{best}})$ via $u^3$ rank bias (cold-archive fallback when `< 3` elites; `0.03–0.10 ms`).

### D. Tier 3 — 8 Strictly Orthogonal Repair Operators (`R1–R8`, Modes 1 & 3)
All repairs guarantee `tol = 0.0` feasibility via exact `eval_drone_schedule_v3` (using 1-pt fast wind proxy to pre-rank candidates and verifying top-8 slots with exact 6-pt quadrature):
1. **`R1` — Exact Time-Dependent Cascade-Aware Greedy Insertion**: Descending stem difficulty; minimizes full-drone schedule delta $\Delta T_{s,d}$ including downstream time-shift ripples.
2. **`R2` — True Incremental Time-Dependent Regret-2/3 Insertion**: Fixes Liu's fake regret; maintains per-target top-3 distinct `(s, d, trip)` slots and refreshes only the modified drone after each insertion.
3. **`R3` — General Aerodynamic Tailwind-Alignment & Battery-Headroom Insertion** *(Zero Vortex Bias)*: Minimizes $\Delta T_{s,d} - \beta_{\text{tw}} \cdot (\text{net tailwind time saved}) + \beta_{\text{bat}} \cdot E(\Gamma') / (B_d - E(\Gamma') + \epsilon)$ (`w=0`: battery-headroom-normalized insertion).
4. **`R4` — Wind-Phase Time-Bucketed Insertion + Capped Exact Bitmask-DP Repair (Matheuristic)**: Inserts by best phase window, then invokes C `dp_station_two_drone_wind` / `dp_schedule_trips_wind` on modified stations (**HARD CAP: `M <= 12` trips/station**; at `w=0`: exact LD/SD subset-sum partition + intra-trip `L!` polish).
5. **`R5` — Cross-Station Convex Shadow-Price Load-Balanced Insertion**: Processes multi-covered boundary nodes first, penalizing drones with $T_{s,d}/T_{\max} > 0.75$ quadratically.
6. **`R6` — Split-Merge & 1-Level Ejection-Chain Trip Rebuilder**: When a nearby trip is battery-full, evaluates 1-level ejection-insert AND all $\binom{L+1}{2}$ balanced 2-way splits with exact `L!` ordering instead of spawning wasteful 1-node stubs.
7. **`R7` — SISR Blink-Stochastic Multi-Order Insertion** *(Christiaens & Vanden Berghe 2020 TS)*: Samples 1 of 4 SISR sort orders (`random 4/11`, `demand 4/11`, `far 2/11`, `close 1/11`) and skips existing-trip slots with scale-invariant blink probability $\beta = 0.02$ BEFORE wind quadrature (never blinks on new-trip fallback to guarantee 100% feasibility; `0.2–0.8 ms`).
8. **`R8` — Pure-C `uint32_t` Bitmask Micro-Set-Partitioning Elite Pool Recombination (`Micro-SP`, Matheuristic)** *(Subramanian et al. 2012 EJOR, 2013 COR)*: Expands $U$ with damaged trips into subproblem $|C_{\text{sub}}| \le 32$, pulls top **`<= 256`** covering/low-cost columns from `ElitePoolV4` + dissolved original trips + optimal singletons, re-evaluates exact current dynamic-wind physics, and solves exact `uint32_t` bitmask MRV Branch-and-Bound (Knuth MRV + admissible fractional LB). **HARD CAPS**: `<= 256` cols, `|C_sub| <= 32`, `MAX_BB_NODES = 2,500`, AND `<= 3.0 ms` abort timer! (Overflow $U \setminus C_{\text{sub}}$ repaired via `R1`.)

### E. Tier 4 — Mode Gate, Destroy Intensity (`q`) & Scale-Invariant Acceptance
- **Mode Gate (`4` classes)**: `0: Macro-Location` (`L1..L7`), `1: Micro-DR` (`D1..D10 × R1..R8 × Q0..Q3`), `2: Intensify` (runs `polish_station_routes_v3` — **upgrading Move A to include wind-aware 2-opt for `L >= 5`** — on `dirty` stations only + 1-pass dirty-boundary cross-station refinement), `3: Shock` (`D1..D10 × R1..R8` at fixed $q_{\text{shock}} = \text{clamp}(\text{round}(0.30 N), 6, 48)$).
- **Destroy Intensity (`Q0..Q3`)**: `{5%, 10%, 16%, 24%}` of $N$, clamped to `[2, min(36, N-1)]`.
- **Acceptance (`A0..A3`)**: `A0` Strict Greedy ($\Delta \le 0$); `A1` RRT-Tight ($C_{\text{cand}} \le C_{\text{best}} + \text{slack}_{\text{tight}}$ annealing `1.5% → 0.1%` of $C_{\text{scale}}$); `A2` RRT-Wide (`4.5% → 0.5%` of $C_{\text{scale}}$); `A3` Scale-Invariant Adaptive SA ($\exp(-\Delta / T_{\text{SA}})$ scaled to $C_{\text{scale}}$ with stagnation reheating).

---

## 2. RL ARCHITECTURE: BI-LEVEL STATION-GRAPH POINTER + HISTORY-GRU PPO (PURE-C `< 45 µs`)

### 2.1 Strictly Scale-Invariant State Representation
1. **Global Search & Physics Vector $g_t \in \mathbb{R}^{52}$** (all dimensionless ratios/quantiles/fractions; zero raw $N, S$, meters, minutes, currency, or vortex parameters; when `!wind.enabled`, aerodynamic channels are identically `0.0f`):
   - **Search Dynamics (18D)**: budget progress $\tau$, log remaining budget, incumbent gap $(C_{\text{cur}}-C_{\text{best}})/(0.10 C_{\text{scale}})$ where $C_{\text{scale}} = \max(C_{\text{init}} - 5N, 10)$, total improvement, last-step relative delta, budget-scaled step stagnation, time stagnation, steps-since-accept, accept/improve/new-best EMAs, normalized gain velocity, RRT-tight slack, SA temp, dirty-station fraction, cooldowns (`loc`, `shock`), log step-time regime.
   - **Solution Structure + Archive Maturity (21D)**: open-station ratio, DABS ratio, fixed-cost excess over LB, fixed share of variable cost, closable/downgradable station fractions, drone duration util (max/mean/std/Gini/overloaded/underutilized), stub-trip & short-trip fractions, mean packing efficiency, LD battery headroom (Q25/Q50), SD headroom (Q25), overlap-target fraction, **`archive_maturity = min(1, elite_updates/30)`**, **`pool_fill_ratio = |ElitePool| / 4096`**.
   - **Generic Aerodynamic Diagnostics (13D, `0.0f` when `w=0`)**: wind active flag, global $\bar{w}/v_a$, $w_{\text{cap}}/v_a$, continuous tailwind index, `TUR`, strong-headwind ($\rho>1.2$) & severe-headwind ($\rho>1.4$) leg fractions, net flight-time drag shift, max & P90 leg drag excess, wind-phase regret mean & P95, wind spatial-temporal speed CV.
2. **Station-Graph Inputs ($S \le 24$, permutation-equivariant & dimensionless)**:
   - **Node features $X_V \in \mathbb{R}^{S \times 12}$**: open flag, tier (`0 / 0.5 / 1.0`), workload util $T_s / D_{\text{tot}}$, normalized fixed cost, served-target share $n_s/N$, normalized station drag ratio, battery headroom min, cover-safe-close flag, cover-safe-downgrade flag, empirical reduced-cost attractiveness $\bar{c}_s / F_1$, overlap-target share, `is_open_in_best` flag.
   - **Edge features $X_E \in \mathbb{R}^{S \times S \times 4}$**: shared-target overlap fraction, normalized inter-station distance $d_{ij}/\bar{d}$, normalized black-box wind-asymmetry stem delta $(RT_{ij}-RT_{ji})/\overline{RT}$, both-open indicator.
3. **Short-Horizon Transition Ring-Buffer $U_{t-5:t} \in \mathbb{R}^{6 \times 14}$**: last $H=6$ transitions `(mode_onehot[4], op_norm, rel_delta_cost, accepted, new_best, infeasible, log_dt_ms, q_norm, accept_norm, loc_changed, stag_flag)`.

### 2.2 Compact Pure-C-Exportable Neural Network (`~50 KB` Weights, L1-Cache Resident!)
- **Station-Graph Encoder**: **2-Layer Edge-Biased Pre-LN Transformer** (`d = 24, H = 4, d_k = 6, FFN = 48`, ~18 KB weights). Outputs per-station embeddings $H_S \in \mathbb{R}^{S \times 24}$ and pooled graph summary $z_{\text{graph}} = [\text{MeanPool}(H_S), \text{MaxPool}(H_S)] \in \mathbb{R}^{48}$.
  - **Incumbent-Dirty Caching (Exact 3×–5× Free Speedup)**: Recompute $H_S$ ONLY when the incumbent solution changes (accepted step); on rejected steps (60–85% of ALNS iterations), reuse cached $H_S$ at **`0 µs`**!
- **History Encoder**: **Freshly-Unrolled $H=6$ `32D` GRU** (`~5 KB` weights, `~3 µs` in C; zero PPO recurrent hidden-state staleness!). Outputs $z_{\text{hist}} \in \mathbb{R}^{32}$.
- **Context Fusion**: `Linear(52 + 48 + 32 -> 128) -> LayerNorm -> SiLU -> ResBlock(128)` $\to h_t \in \mathbb{R}^{128}$.
- **Factorized Autoregressive Heads (with Strict `-1e9` Invalid Action Masking in BOTH PyTorch & C)**:
  1. `Mode Head`: `Linear(128 -> 4)` $\to m_t$.
  2. If `m_t == 0 (Macro-Location)`:
     - `Location Head`: `Linear(128 -> 7)` (`L1..L7`) $\to \ell_t$.
     - If $\ell_t \in \{L2, L3, L4, L6, L7\}$: **Bilinear Station Pointer 1** over $H_S$ conditioned on `[h_t, Emb_L(l_t)]` (masked to strictly feasible/non-tabu stations!) $\to s_1^*$; and if $\ell_t \in \{L3, L6\}$: **Conditional Partner Pointer 2** over $H_S$ conditioned on `[h_t, Emb_L, H_S[s_1^*], X_E[s_1^*, :]]` (strictly masked!) $\to s_2^*$.
     - `Loc-Accept Head`: `MLP([h_t, Emb_L] -> 32 -> 4)` $\to a_t$.
  3. If `m_t ∈ {1, 3} (Micro-DR / Shock)`:
     - `Destroy Head`: `Linear([h_t, Emb_M] -> 10)` (`D1..D10`) $\to d_t$.
     - If $d_t \in \{D7, D8\}$: **Station Pointer** over open stations $H_S$ $\to s_1^*$.
     - `Repair Head | Mode, Destroy`: `MLP([h_t, Emb_M, Emb_D] -> 64 -> 8)` (`R1..R8`) $\to r_t$.
     - If `m_t == 1`: `Intensity Head | D, R`: `MLP([h_t, Emb_D, Emb_R] -> 48 -> 4)` $\to q_t$.
     - `DR-Accept Head | M, D, R, Q`: `MLP([h_t, Emb_M, Emb_D, Emb_R, Emb_Q] -> 48 -> 4)` $\to a_t$.
  4. If `m_t == 2 (Intensify)`: terminal leaf (dirty polish + cross-station refine).
- **Online OOD Residual Logit Adapter (`V4-Full`, ablated vs `V4-ZeroShot` with `eta=0`)**: Zero-initialized 25-float clipped bias $\beta_t \in [-0.5, +0.5]$ updated via discounted EWMA advantage (`< 0.1 µs`).
- **Separate Critic** (training only): `MLP([g_t, z_graph, z_hist] -> 128 -> ResBlock -> 1)`.

### 2.3 Action Masking, Reward & Semi-MDP PPO-GAE
- **Strict Invalid Action Masks** (computed in C): mask `Macro-Loc` if no legal `L1..L7` move exists; mask `L1/L5` during cooldown `< 15`; mask `L3/L4` if no cover-safe consolidation/split exists; mask `Intensify` if `dirty == 0`; mask `Shock` if cooldown `< 8` or $\tau \notin [0.05, 0.92]$; mask `D8` if `overlap_targets < 2`, `D10` if `< 3` elites, `R8` if `pool_size < 16`.
- **Reward (ZERO `r/dt` Reward Hacking!)**:
  $$r_t = 100.0 \frac{\max(0, C_{\text{best},t-1}-C_{\text{best},t})}{C_{\text{scale}}} + 0.05\,\mathbb{1}[\text{new\_best}] + \big(\gamma_t \Phi(s_{t+1}) - \Phi(s_t)\big) - 4.0 \frac{\overline{\Delta t}(a_t)}{T_{\text{budget}}} - 0.02\,\mathbb{1}[\text{fail/noop}] + \mathbb{1}[\text{done}_t]\cdot 10.0 \frac{C_{\text{init}}-\bar{C}_{\text{best,time}}}{C_{\text{scale}}}$$
  where $\Phi(s_t) = -15.0\,\text{clip}((C_{\text{cur},t}-C_{\text{best},t})/C_{\text{scale}}, 0, 0.15)$ (exact PBRS) and $\gamma_t = \text{clip}(\exp(-\overline{\Delta t}(a_t)/(0.15 T_{\text{budget}})), 0.92, 0.995)$ uses **smoothed per-operator duration $\overline{\Delta t}(a_t)$ during training** (eliminating CPU load jitter in GAE!), while evaluation bills **exact `CLOCK_MONOTONIC` wall-clock**.
- **Per-Subaction Clipped PPO + Branch-Normalized Entropy**: Clip each active head's importance ratio individually (`clip_eps = 0.20`) and normalize entropy per branch depth (`[1, 2]` units) so PPO never favors `Micro-DR` over `Intensify` simply for having more sub-heads.

---

## 3. TRAINING & EVALUATION PROTOCOL (36-CORE CPU, ZERO GPU NEEDED)

### 3.1 36-Core Parallel PPO Training (`src/train_v4_selector.py`)
- **Topology**: 32 rollout workers (pinned to cores `0..31`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`) + 1 PPO learner (cores `32..35`, `torch.set_num_threads(4)`).
- **Curriculum (650 updates × 8,192 transitions = 5.33M steps, ~35–45 min on 36 CPU cores)**:
  - Stage 1 (`0..150`): $N \in [20, 80], S \in [4, 10]$, Calm 25% / Mild 25% / Bft 3–4 25% / Bft 5–6 + Shear/Front 25%, $T_{\text{budget}} \in [0.2, 0.5]\text{ s}$.
  - Stage 2 (`151..450`): $N \in [30, 150], S \in [5, 14]$, randomized horizon $T_{\text{budget}} \in [0.4, 2.0]\text{ s}$.
  - Stage 3 (`451..650`): $N \in [80, 180], S \in [8, 16]$, randomized horizon $T_{\text{budget}} \in [1.0, 4.0]\text{ s}$.
- **Validation Selection**: Fixed 36-map stratified validation suite (`seeds 50000..50035`) evaluated every 25 updates; export best actor to `checkpoints/actor_v4_best.bin`.
- **Baseline Tuning on Validation Set**: Tune `RW-ALNS` ($\sigma_1, \sigma_2, \sigma_3, r_{\text{decay}}$) and **Factored Non-Stationary `MAB-ALNS`** (Discounted Thompson Sampling / D-UCB across Mode, Location, Destroy, Repair, Intensity, Accept) on the SAME validation suite `50000..50035`!

### 3.2 Complete Benchmark & Mandatory Ablation Matrix (`src/run_v4_benchmarks.py`)
Run ALL methods inside `libalns_v4.so` under **strict equal single-threaded CPU wall-clock budgets** (`10s` & `30s` anytime curves; 10 seeds/map on Calm-120 & Wind-HD 30; 5 seeds/map on OOD Large-Scale):

1. **Benchmarks**:
   - **B1 — Official Calm-120** (`3_10 .. 10_110`): equal-time comparison vs `Author-Calm-C` + Liu Table 1 Avg/Best/Gurobi-UB/Time.
   - **B2 — Locked `Wind-HD 30` (`W_dyn`, mean `3.58 m/s`)** & **Density Sweep 30 (`N = 30..180`)**.
   - **B3a — Operational Cruise Wind (`Bft 3–4`: mean `4.6 m/s`, cap `<= 8.0 m/s`)** on the 30 HD topologies (verified single-sortie feasible).
   - **B3b — Severe Gust Stress-Test (`Bft 5–6`: mean `5.6 m/s`, cap `<= 10.8 m/s`)** on the 30 HD topologies (verified single-sortie feasible).
   - **B4 — True Zero-Shot OOD Suite (`seeds 95000+`)**: (i) **Unseen Non-Vortex Shear-Jet & Moving Synoptic-Front Wind Fields** (`20` maps), AND (ii) **Large-Scale Unseen `N = 180..240, S = 12..16`** (`20` maps).
2. **Mandatory Methods & Ablations (All on Identical C Engine & Equal Wall-Clock)**:
   - `Calm-TSALNS (in Wind)` (deterministic min-cost safe recourse)
   - `Author-Wind-C` (Liu 4+4+4 ported cleanly to C, equal start `A0`, equal time)
   - `V4-Pool + URS-ALNS` (Uniform Random on exact 25-op pool)
   - `V4-Pool + Tuned-RW-ALNS` (Tuned Classical Roulette on exact 25-op pool)
   - `V4-Pool + Tuned-Factored-MAB-ALNS` (Tuned Non-Stationary Factored Bandit on exact 25-op pool)
   - `MLP + History-GRU PPO (Op-Only)` (same strong heuristic station scorer, NO Station-Graph Pointer)
   - `V4-ZeroShot` (Full Station-Graph Pointer + History-GRU PPO, $\beta_t \equiv 0$)
   - `V4-Full` (Full Station-Graph Pointer + History-GRU PPO + Online Residual $|\beta_t| \le 0.5$)
   - **Isolations**: `MAB w/o {L5, R4, R8}`, `V4 w/o {L5, R4, R8}`, `w/o L5`, `w/o R4`, `w/o R8`, `PPO (gamma=0)`, `w/o D→R Conditioning`, plus **2×2 Factorial `{A0: greedy.build, A1: C1–C3} × {Author-Wind-C, V4-Full}`**!

---

## 4. DELIVERABLES & MANDATORY VERIFICATION GATES

Implement these clean modular files inside `/Users/xxx/Downloads/last/wind_rl_lrphsd/`:
1. `native/alns_engine_v4.c` & `native/alns_actor_c.h` (compiled to `native/libalns_v4.so` / `.dylib`, zero `-fopenmp`, zero mutable globals).
2. `src/env_wrapper_v4.py` (clean `ctypes` interface + OOD wind-field generators: Shear-Jet & Moving Synoptic-Front).
3. `src/rl_selector_v4.py` (PyTorch `StationGraphHistoryPPO`, weight exporter to `actor_v4.bin`, parity tester).
4. `src/train_v4_selector.py` (36-core curriculum PPO trainer + `RW`/`MAB` validation tuner).
5. `src/run_v4_benchmarks.py` (full B1–B4 benchmarks, all mandatory ablations, anytime trajectories, operator-selection logs, compressed `.json.gz` witnesses).
6. `src/audit_and_figures_v4.py` (standalone `tol = 0.0` audit over 100% of V4 witnesses → `results/V4_GLOBAL_AUDIT_RECEIPT.json`, Holm-Bonferroni corrected Wilcoxon & Friedman-Nemenyi stats, and 300-DPI publication figures: anytime convergence curves, 3-tier attribution bars, conditional heatmap $P(R \mid D)$, search-phase & wind-regime operator shift plots, and OOD generalization plot).
7. `run_remote_pipeline_v4.sh` (end-to-end build, unit gates, training, benchmarking, and auditing script — strictly zero hardcoded credentials).

### Automated Unit Gates (MUST ALL PASS BEFORE TRAINING!)
- **Gate 1 (Physics Sanity)**: Closed-loop uniform wind strictly costs more than calm air ($E_{\text{uniform}} > E_{\text{calm}}$); `100` random calls per operator across `L1..L7, D1..D10, R1..R8, C1..C3` pass `audit_solution_zero_tol(..., tol=0.0)` with `0` errors.
- **Gate 2 (C Port Fidelity)**: `Author-Calm-C` matches Liu Table 1 mean (`457.65`) within `<= 0.25%`.
- **Gate 3 (C vs PyTorch Actor Parity)**: `max |logit_C - logit_PyTorch| < 1e-5` across all 4 modes, pointer heads, and masks; verify pure-C inference latency `< 45 µs` worst-case (`< 20 µs` amortized).
- **Gate 4 (Anti-Reward-Hacking)**: Verify no-op / micro-op spam achieves strictly negative cumulative reward.
- **Gate 5 (Latency Caps)**: Verify worst-case call times on `N = 240, S = 16`: `L5 <= 3.5 ms`, `R8 <= 3.5 ms`, `C3` skipped automatically when `S > 12`.
- **Gate 6 (Post-Hoc Operator Pruning Audit)**: Log exact operator usage % across all regimes; flag any operator with `< 1.5%` usage across every regime and `< 0.1%` leave-one-out impact.
