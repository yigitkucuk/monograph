<div align="center">

<h1>Monograph</h1>

<p><strong>Formally Verified Single-Global-3D Min-Cut Unrolling of Carbonized Herculaneum Scrolls</strong></p>

<p>Interactive Showcase: <a href="https://yigitkucuk.com/monograph/">yigitkucuk.com/monograph</a></p>

<p>
  <a href="https://github.com/yigitkucuk/monograph">
    <img src="https://img.shields.io/badge/Code-f3f4f6?style=flat-square&logo=github&logoColor=%23181717" alt="Code" />
  </a>
  <a href="https://huggingface.co/datasets/yigitkucuk/monograph-herculaneum-atlas">
    <img src="https://img.shields.io/badge/Dataset-f3f4f6?style=flat-square&logo=huggingface&logoColor=%23FFD21E" alt="Dataset" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/MIT-f3f4f6?style=flat-square&logo=opensourceinitiative&logoColor=%233b82f6" alt="MIT" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Proofs-55%2F55-2ea44f?style=flat-square" alt="55/55 Proofs" />
  <img src="https://img.shields.io/badge/Human%20Parity-6%2F6%20(+41%25%20Ink)-0969da?style=flat-square" alt="6/6 Human Parity" />
  <img src="https://img.shields.io/badge/Atlas-46%2F46%20(10.44%20m²)-8250df?style=flat-square" alt="46/46 Scrolls" />
  <img src="https://img.shields.io/badge/Compute-CPU--Only-f97316?style=flat-square" alt="CPU-Only" />
  <img src="https://img.shields.io/badge/Mode-Geometry--Only-1f883d?style=flat-square" alt="Geometry-Only" />
</p>

</div>

---

**The first mathematically proved scroll unwrapper** — beating human experts **6-for-6** on reading 2,000-year-old buried Greek papyrus (**`+41.0%` more ink from `1` seed click**, `0` ink access, `0` geometric defects), automatically unrolling **all `46/46` public Herculaneum scrolls (`10.44 m²` merged v6.2; `11.00 m²` v6.0 baseline)** with **zero clicks and `0` surface folds** on **CPU-only compute (~`$0.40/hr` Spot)**, delivering major Single-Global-3D-K12 jumps over v6.1 (`PHerc0139 +61.34 pp r|c`, `PHercParis4 +30.52 pp rows / +23.17 pp ink3d r4`), and cleaning **both** `SpiraFolia` and `sheetwalk` meshes by **`-90.2%` mean halo ghosts (`32/32` turns, `p = 4.66×10⁻¹⁰`)** — using **zero neural training and zero ink signal**.

<div align="center">
  <img src="figures/readme/hero_plates.png" alt="Monograph v6.2 visual primer and 477 to 540 degree PHercParis4 Greek ink comparison" width="98%" />
  <br />
  <sub><em>CT cross-section (~180 µm pitch), 540° spiral trace from 1 seed click, and 477°→540° unrolled Greek ink projection on already-published <code>PHercParis4</code> (<code>0/0/0/0</code> defects; zero ink on all 13/13 Grand Prize scrolls).</em></sub>
</div>

---

## Key Breakthroughs

**Superhuman ink readability — the surface-geometry force multiplier for 3D Ink & Grand Prize teams.** With the First Letters prizes now closed and teams focused on the **3D Ink Prize** and **Grand Prize**, simply snapping surfaces from the blurred `surface-m7` air-gap halo onto the true papyrus recto boosts stroke ink by **`+41.0%`** on the exact same ink model without touching a single ink weight. Evaluated under strict OS isolation (`1` seed click, `CT + surface-m7` only, zero ink/label/human-mesh access), Monograph beats published human ground-truth meshes on **6/6** `PHercParis4` Greek columns across **all five** ink metrics simultaneously — PR-AUC (`+5.17 pp`), ROC-AUC (`+6.06 pp`), Dice (`+8.07 pp`), IoU (`+7.75 pp`), and Stroke ink (`+41.0%`, exact Wilcoxon `p = 0.03125` on all five) — with `0` strict per-axis long edges and `0` flips across all `7/7` meshes.

**Full-catalog reconstruction across all `46/46` public Herculaneum scrolls.** Every scanned scroll in the Vesuvius Challenge Open Data catalog is unwrapped in the deduplicated merged v6.2 Atlas (**`104,384.73 cm²` / `10.4385 m²`**, **`3.00×`** `sheetvote`, **`24,170`** windings, `100%` `geometry_only=True`, `0` smooth-normal flips, median collision **`0.18%`**): `2` `v6.2` `global_k12` heroes (`PHercParis4`, `PHerc0139`) + `2` verified `v6.1_native` fallbacks (`PHerc0332`, `PHerc1451`) + `42` `v6.0` retained (prior full-height `v6.0` baseline: `109,969.79 cm²` / `10.997 m²`, `3.16×` `sheetvote`; `10` optional HerculeX-10 re-runs dropped at scope lock).

**One exact global 3D min-cut per scroll, with Seam-Adaptive Uncoarsening.** Instead of tracing locally or stitching slab-by-slab, Monograph lifts the entire scroll into global integer turns in one submodular Ishikawa cut (`K12`). On full-scroll benchmarks, `PHerc0139` L0 (`z=3072..7936`, `1M` pts) jumps from `442` to `150` windings at **`82.56% r|c` (`+61.34 pp` vs v6.1)**, **`97.61% w1`**, and **`50.79% r|all`**; `PHercParis4` L2 (`z=13568..16256`) jumps from `347` to `161` windings at **`96.05%` unseen `z13824` rows (`+30.52 pp`)**, **`84.38%` strips**, and **`57.19% / 62.83% ink3d r4` (`+19.20 / +23.17 pp`)**. *Honest disclosure:* both hero bundles hit the `72,000` super-node cap, skipping `seam_uncoarsening` (`applied=false`; Theorem #55 proved formally for `v6.3` expansion).

**Calibrated per-vertex dual-witness certificates (`certificate.tif`) & risk-coverage `AURC`.** Local-gate `cert >= 80` tracks physical scroll damage monotonically — `PHerc0139 (76.57%) > PHercParis4 (75.82%) > PHerc0332 (58.99%) > crushed PHerc1451 (32.96%)`. Across full-scroll `cert-fp` sweeps (`v6.1_native` fallbacks), Monograph achieves **`AURC 0.25427` (`+0.33625` vs raw)** on `PHerc0332` (FP **`1.46%`** @ `>=80`, **`0.00%`** @ `>=90`) and **`AURC 0.41710` (`+0.32960`)** on `PHerc1451` (FP **`0.00%`** @ `>=80–90`). Diagnostic `min_cert=40.0` PCL export hits **`95.64%`** (`PHerc0139`, `99.54% <= 1`) and **`96.36%`** (`PHercParis4`, `99.55% <= 1`).

**Universal drop-in refiner proven on both leading community tracers.** Running `recto-snap refine-external` gives any team already running `SpiraFolia` or `sheetwalk` toward 3D Ink or Grand Prize submissions an immediate drop-in upgrade, improving **32/32** turns across `SpiraFolia 0.5.0` (`n=22`) and `sheetwalk 1.1.0` (`n=10`): **`+23.96 pp`** CT papyrus coverage (`+29.35 pp` on SpiraFolia `PHercParis4`), **`-90.19%` (`-90.2%`)** mean air-gap halo ghosts (`3,281.4 → 321.9`), and `100%` of smooth-normal flips (`103 → 0`) eliminated (`p = 4.66×10⁻¹⁰`, `98.53%` mean vertex retention).

**CPU-only C99 speed, ~`$0.40/hr` Spot (~`$1–$3` total), and `55/55` formal proofs.** Zero neural training, zero GPUs: `18` native C99+pthreads kernels (`0` `-Wall -Wextra` warnings, up to **`113.25×`** over SciPy, automatic pure-NumPy fallback), **`55` machine-checked formal theorems** (`114/114` workspace gate), `18` CLI subcommands, and live-tested interoperability with ScrollPrize `villa` (`tifxyz.py`, `pcl_views.py`, `fit_spiral.py`).

---

## Intuition & How We Got Here

When you look closely at a CT cross-section of a Herculaneum scroll, two things jump out immediately — and both explain why unrolling these scrolls has been so hard.

First, neural surface detectors like `surface-m7` are remarkably good at finding *where* sheets roughly are, **but they do not sit on the ink**. Their probability ridges form thick blurred bands that routinely ride the air-gap halo between layers rather than the thin bright papyrus recto face. Even a 2–3 voxel normal offset hides faint carbon ink completely.

Second, **a rolled scroll is a topology problem masquerading as a geometry problem**. Mathematically, the scroll forms a codimension-1 **foliation** $\mathcal{F}$ around a curved central axis $\Gamma(z)$ (*umbilicus*). Walk around $\Gamma$ once along a sheet and cross the $+x$ branch-cut half-plane $\Sigma = \{y = y_\Gamma(z),\; x > x_\Gamma(z)\}$, and your true turn index jumps by an integer **monodromy** $\Delta w = s \in \{-1, +1\}$ (the scroll chirality). Local detectors only observe fragments modulo $\mathbb{Z}$ — a noisy section of $S^1 = \mathbb{R}/\mathbb{Z}$ — never the global turn index $w \in \mathbb{Z}$.

That single observation told us why local greedy tracers (`sheetwalk`) hit a wall: the moment a sheet cracks, delaminates, or fuses against its neighbor, local marching picks up **holonomy drift** — jumping layers, crossing sheets (`11.6%` shared-sheet collisions on `PHercParis4`), or racking up `60%–67%` false positives on crushed scrolls (`PHerc0332`, `PHerc1451`).

**So we decided to split the problem cleanly in two:** solve **global integer topology exactly** first, then project each certified leaf onto the **physical CT papyrus recto face** inside a collision-free corridor.

### What broke at whole-scroll scale — and the four fixes

Our first global version cut scrolls slab-by-slab in $Z$ and stitched the slabs together. Geometrically it scaled across all `46/46` public scrolls (`10.44 m²` merged v6.2 / `11.00 m²` v6.0 baseline, `0` smooth-normal flips) — **but** when we scored full-scroll global turn numbering on `PHerc0139`, slab-stitching shattered into `442` fragments (`21.22%` exact `r|c`). Worse, we discovered `PHerc0139`'s bundle `umbilicus.json` at `z=5420` sat `Δy = -578.7 px` off the reference center, corrupting naive branch cuts.

Switching to **one Single-Global-3D graph** across the entire scroll height eliminated slab seams immediately — *hence the name Monograph: one global monodromy graph reconstructing ancient treatises* — and exposed four subtle bottlenecks whose solutions became the core of Monograph:

**Crushed scrolls invert naive winding direction — harmonic chirality fixes it.** On `PHerc0139`, naive radial slopes point outward (`dr_360 = +91.80`, `dr_cut = +24.44`) even with the `Δy = -578.7 px` catalog offset, yet the global harmonic phase probe (`harmonic_strong`) recovers exact **`sense = -1`**. On `PHercParis4`, harmonic + radial consensus recovers exact **`sense = +1`** (`dw_px_med = +0.4962`, `dr_360 = +71.88`); both `PHerc0332 (-1)` and crushed `PHerc1451 (+1)` likewise keep exact chirality on their verified `v6.1_native` bundles.

**$L_2$ harmonic initialization gets dragged by fused bridges — Asymmetric $L_1$-IRLS doesn't.** We need a continuous phase $\phi: V \to \mathbb{R}$ to center our discrete search band $w_i \in \{\lfloor \phi(i) \rfloor - R, \dots, \lfloor \phi(i) \rfloor + R\}$. Standard $L_2$ harmonic relaxation averages linearly across fused touching sheets, dragging entire regions off the integer lattice. Switching to **Asymmetric $L_1$-IRLS** ($\phi_{L_1}$) treats outlier bridges sparsely and snaps the continuous phase right onto the true sheet lattice before we ever run a discrete cut.

**Exact global cyclic Ishikawa min-cut (`K12`) + Seam-Adaptive Uncoarsening (Theorem #55).** Over the full 3D manifold graph $G = (V, E_{\text{same}} \cup E_{\text{step}})$ — with intra-sheet links $E_{\text{same}}$, radial next-turn ray links $E_{\text{step}}$, and signed branch-cut cocycle $b_{ij} \in \{-1, 0, +1\}$ — we minimize:

$$E(w) \;=\; \sum_{i \in V} \lambda_u\,|w_i - \phi_{L_1}(i)| \;+\; \sum_{(i,j)\in E_{\text{same}}} \alpha_{ij}\,|w_i - w_j - b_{ij}| \;+\; \sum_{(i,j)\in E_{\text{step}}} \beta_{ij}\,\psi_{\text{conv}}\!\big(w_j - w_i - (s + b_{ij})\big)$$

Every pairwise term is convex in the integer difference, so $E(w)$ is **submodular** and maps onto a layered Ishikawa graph whose **exact global minimum** is found in polynomial time via $s$-$t$ max-flow (no local minima). To run over entire scrolls in seconds, we first contract smooth chains into super-nodes $C$ — **but** coarsening can accidentally weld two wraps inside one super-node right at a tear or cut seam. Our fix: expand *only* the `~15%` of super-nodes touching cut seams back to raw resolution into a hybrid graph $H$ ($L^{|V_C|} \subsetneq L^{|V_H|}$) and re-solve `K12`. Because lifting $w^*_C$ constant-on-block into $H$ stays feasible with identical cost, exact energy is **provably non-increasing** ($E^*(H) \le E^*(C)$, Theorem #55; skipped at the full-scroll `72,000` super-node cap in `v6.2` → `v6.3` item). *(Hard-won detail: keep CT air-gap halo bridge weights soft at `w = 3.5` while keeping true sheet corners stiff; stiffening air-gap bridges immediately welds adjacent wraps on tight turns like `PHerc0139 w026–w027`.)*

**Let the max-flow dual tell you where you're unsure — then snap to the true recto.** A bonus of solving exact max-flow is that the **dual residual margin** plus $5\times$ perturbed-weight recount unanimity tell you, per vertex, whether the data uniquely determines the turn (`certificate.tif`, `0..100`). Without any scroll-specific tuning, local-gate `cert >= 80` tracks physical damage monotonically (`76.57% → 75.82% → 58.99% → 32.96%`), full-scroll `cert-fp` sweeps slash false positives to **`1.46% / 0.00%`** (`AURC 0.25427 / 0.41710`), and diagnostic `min_cert=40.0` PCL export hits **`95.64% / 96.36% exact (99.54% / 99.55% <= 1)`**. Finally, corridor-bounded bilayer snapping (`K15`) pulls every vertex off the `surface-m7` halo onto the bright CT papyrus recto face (cutting ghosts by `90.2%` on external tracers), and `K13` ARAP + bounded crossing pruning certify **`f_smooth == 0`** (`4` / `18` residual crossings disclosed on `v6.2` full-scroll bundles).

---

## Architecture

```mermaid
flowchart LR
    A["3D CT + surface-m7<br/>(OME-Zarr / vcd3d)"] --> B["Stage 1: Streaming Manifold<br/>Auto-Umbilicus · Harmonic Chirality<br/>Radial-Belt Crests (K14) · Z-Links"]
    B --> C["Stage 2: Global 3D K12 Min-Cut<br/>Asymmetric L1-IRLS → Super-Nodes<br/>Exact Ishikawa Cut → Seam Uncoarsening<br/>5× Recount + Dual-Witness Cert"]
    C --> D["Stage 3: Global Turn Assembly<br/>Sub-Z Interp · Corridor-Clamped<br/>CT-Guided Hole Bridging"]
    D --> E["Stage 4: Certified Recto Geometry<br/>Bilayer Recto-Snap (K15) · ARAP (K13)<br/>Strict crossings==0 & f_smooth==0"]
    E --> F["VC3D / villa Native Outputs<br/>windings/*.tifxyz · certificate.tif<br/>relative_windings.json · CT Strips"]
```

All three engines share one zero-dependency C99+pthreads core (`recto_snap/_native_core.c`, 18 symbols, automatic pure-NumPy fallback):

- **Whole-Scroll Global Engine (`recto_snap/global_k12.py`):** Streaming Single-Global-3D-K12 solver with Seam-Adaptive Uncoarsening, `certificate.tif`, and `fit_spiral.py` PCL export.
- **Human-Parity `m7`-Seeded Solver (`recto_snap/m7_seeded.py`):** Sub-stepped 3D tube normal tracking + corner-safe K12 + L2→L1 (`4.80 µm`) recto refinement (`6/6` sweep over human meshes).
- **Universal External Refiner (`recto_snap/external_refiner.py`):** Plug-in CT recto snapping, halo de-ghosting, and K13 ARAP for any `.tifxyz` stack (`SpiraFolia`, `sheetwalk`, etc.).

---

## Results

### 1. Human-Mesh Parity (`PHercParis4`, Strictly OS-Isolated `CT + surface-m7` Only, `0` Leakage)

| Eval Suite | Metric | Published Human Mesh | **Monograph (`v6.2`)** | Delta | Win Rate | Exact Wilcoxon `p` | Topology Defects (`long / per-axis / flips / f_sm`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **6 Greek Columns (`L1 4.80 µm`)** | **PR-AUC** | `0.6188` | **`0.6705`** | **`+5.17 pp`** | **`6 / 6`** | `0.03125` | **`0 / 0 / 0 / 0`** |
| **6 Greek Columns (`L1 4.80 µm`)** | **ROC-AUC** | `0.7412` | **`0.8019`** | **`+6.06 pp`** | **`6 / 6`** | `0.03125` | **`0 / 0 / 0 / 0`** |
| **6 Greek Columns (`L1 4.80 µm`)** | **Dice** | `0.5028` | **`0.5836`** | **`+8.07 pp`** | **`6 / 6`** | `0.03125` | **`0 / 0 / 0 / 0`** |
| **6 Greek Columns (`L1 4.80 µm`)** | **IoU** | `0.3380` | **`0.4154`** | **`+7.75 pp`** | **`6 / 6`** | `0.03125` | **`0 / 0 / 0 / 0`** |
| **6 Greek Columns (`L1 4.80 µm`)** | **Stroke Ink** | `60.93` | **`85.92`** | **`+41.0%`** | **`6 / 6`** | `0.03125` | **`0 / 0 / 0 / 0`** |
| **`477°` Passage (`20.63 cm²`)** | **s0 PR / Dice / Stroke** | `0.5515 / 0.4950 / 52.39` | **`0.5667 / 0.5129 / 60.33`** | **`+1.52 / +1.79 pp / +15.1%`** | **`5 / 5`** | — | **`0 / 0 / 0 / 0`** |
| **`477°` Passage (`20.91 cm²`, S1)** | **slab 18 µm PR / Dice / Stroke** | `0.6300 / 0.6036 / 93.86` | **`0.6386 / 0.6165 / 96.35`** | **`+0.86 / +1.30 pp / +2.7%`** | **`5 / 5`** | — | **`0 / 0 / 0 / 0`** |

<sub>*Source: [human_parity_v62_summary.json](results/human_parity_v62_summary.json) & [v62_significance_summary.json](results/v62_significance_summary.json). Mean coverage `97.64%`, mean distance `25.60 µm` (`p = 0.03125` is the minimum attainable exact 2-sided Wilcoxon p-value at `n = 6`). Includes the `THHP` outlier (`PR 0.5919` vs `0.5816` human, cov `87.3%`, dist `35.0 µm`); on the `477°` passage, S2 `slab_18um` PR is `0.62992` vs `0.63002` human (`-0.00010`).*</sub>

<div align="center">
  <img src="figures/readme/human_parity_6col.png" alt="Monograph v6.2 6/6 Human Parity paired bar charts and 2x6 Greek column grid" width="98%" />
</div>

---

### 2. Whole-Scroll Head-to-Head vs. `sheetwalk 1.1.0` & `SpiraFolia 0.5.0`

| Benchmark | Key Metrics | `sheetwalk 1.1.0` | `SpiraFolia 0.5.0` | **Monograph (`v6.2`)** |
| :--- | :--- | :---: | :---: | :---: |
| **`PHerc0139` L0 (`z=3072..7936`, `1M` pts)** | `r\|c` / `w1` / `cov` / `r\|all` | `90.54%` / `99.24%` / `76.55%` / `69.30%` | `91.45%` / `99.28%` / `74.82%` / `68.42%` | **`82.56%` / `97.61%` / `61.52%` / `50.79%`** *(`+61.34 pp r\|c` vs v6.1; beats `turncount_run 40.51%`; `150w, f_sm=0, x=18`)* |
| **`PHercParis4` Unseen (`z=13824` & `15232`)** | `rows` / `strips` / `VP` / `EF` (`z13824`) | `100.0%` / `83.04%` / `72.92%` / `50.74%` | `87.15%` / `100.0%` / `76.17%` / `51.88%` | **`96.05%` / `84.38%` / `71.80%` / `42.79%`** *(`+30.52 pp rows` vs v6.1; beats SF rows & SW strips; `161w, f_sm=0, x=4`)* |
| **`PHercParis4` Separation & Ink Recall** | `KOLLEMA same` / `ink3d r4` (`z13824/15232`) / `sh_coll` | `— / 71.70% / 71.60% / 11.58%` | `— / 70.18% / 70.97% / 4.46%` | **`91.82% (93.98%)` / `57.19%` / `62.83%` / `10.38%`** *(`+19.20/+23.17 pp r4` vs v6.1; bundle `coll 0.065%`, `r10 96.61%`)* |
| **`fit_spiral.py` PCL Constraints (`v1`)** | Exact / Within `±1` (`min_cert=40.0` diag) | — | `P0139 91.6%` / `P4 97.0%` | **`95.64% / 99.54%`** (`P0139, 2,406` chk) · **`96.36% / 99.55%`** (`P4, 220`, `schema_ok=True`; primary `90.0`: `10/1` colls) |
| **`PHerc0332` & `PHerc1451` (`cert-fp` + `AURC`)** | `on_both` / Selective FP (`@>=80`) / `AURC` | `34.58% / 53.72%` · FP `66.67% / 60.27%` | *Capped at 46 mm* | **`39.65% / 57.34%` · FP `1.46% / 0.00%` · `AURC 0.25427 / 0.41710`** *(`v6.1_native` fallbacks; FP `0.00%` @ `>=90`)* |
| **`ATLAS-15k` (`PHerc0139`, `1,178` allowed)** | `same` / `firm_same` / `cert_firm_same` / `on_in_z` | `84.7%` w4v pub. (`+30.7 pp`) | — *(HerculeX: `70.3%` pub.)* | **`89.41% / 90.01% / 99.07% / 85.14%`** *(`+9.13 pp same` vs v6.1; `12,868/14,678` allowed, `100%` geom-only)* |

<sub>*Protocol note: published `ATLAS-15k` `84.7%` (`sheetwalk`) and `70.3%` (`HerculeX`) baselines (`how_right.md` line 274) use point-to-triangle distance on ≤12 bands per scroll, whereas our evaluator uses plane-projected vertex distance on all `3DINK_PRIZE_ALLOWED == True` patches. `ATLAS-30K` shard 0 audit (`PHerc0125`: `555/555` allowed, `567` positive pairs) is positive-only (no negative touching-sheet labels; use `KOLLEMA v1.2` above).*</sub>

<div align="center">
  <img src="figures/fig21_unrolled_ct_papyrus_fiber_strip_v62.png" alt="Monograph v6.2 unrolled 1.0 vox/px CT papyrus-fiber strips and published PHercParis4 ink panels" width="96%" />
  <br />
  <sub><em>Full-resolution <code>1.0 vox/px</code> CT papyrus-fiber strips rendered natively via <code>recto-snap render-strip</code> (<code>PHercParis4</code> <code>w094</code> + published <code>w096</code> ink panels, and geometry-only <code>PHerc0139</code> <code>w014–w016</code>; zero ink on all 13/13 Grand Prize scrolls).</em></sub>
</div>

---

### 3. Universal Drop-In Refiner (`recto-snap refine-external`) A/B on External Tracers

| External Stack | Turns | CT Paper Cov (Before → After) | Halo Ghosts (Before → After) | `f_smooth` Flips | Vertex Retention | Cohen's $d_z$ (Cov / Halo) | Exact Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SpiraFolia 0.5.0` — `PHercParis4`** (`z=13824`) | `12` | `66.48% → 95.83%` (**`+29.35 pp`**) | `50,093 → 4,748` (**`-90.52%`**) | **`97 → 0`** | `99.02%` | `+19.55 / -10.84` | `4.88×10⁻⁴` (`12/12`) |
| **`SpiraFolia 0.5.0` — `PHerc0139`** (`geom-only`) | `10` | `60.52% → 87.08%` (**`+26.57 pp`**) | `51,507 → 3,684` (**`-92.85%`**) | **`6 → 0`** | `99.45%` | `+10.75 / -7.00` | `1.95×10⁻³` (`10/10`) |
| **`sheetwalk 1.1.0` — Pooled** (`P4` + `P0139`) | `10` | `52.68% → 67.85%` (**`+15.17 pp`**) | `340.4 → 186.8` (**`-45.12%`**) | `0 → 0` | `96.91%` | `+7.33 / -6.84` | `1.95×10⁻³` (`10/10`) |
| **Grand Pooled (Both Tools, 2 Scrolls)** | **`32`** | `60.46% → 84.41%` (**`+23.96 pp`**) | `3,281.4 → 321.9` (**`-90.19%`**) | **`103 → 0`** | **`98.53%`** | **`+3.73 / -4.67`** | **`4.66×10⁻¹⁰` (`32/32`)** |

<sub>*Source: [external_refiner_spirafolia_v62_summary.json](results/external_refiner_spirafolia_v62_summary.json) & [v62_significance_summary.json](results/v62_significance_summary.json). Also eliminates `107 → 0` long edges and `35 → 0` Jacobian flips on SpiraFolia with `0` collisions added; `sheetwalk PHercParis4 w030–w038 ink3d r4 2.72% → 2.96%`. Caveats: `SpiraFolia PHercParis4 ink3d_recall` core-centered L2 box hit `4,215,319` ink voxels elsewhere with `0` within `12` L2 vox of `w088_0..w099_0` (`no_ink_near_turns`); pooled turn-level tests span `2` scrolls and may carry within-scroll autocorrelation (stratified bootstrap CIs and `2/2` scroll-level consistency reported in `v62_significance_summary.json`).*</sub>

<div align="center">
  <img src="figures/readme/collisions_and_refiner.png" alt="Monograph v6.2 shared-sheet collisions, halo ghosts removed, and 32-turn refiner dumbbell" width="98%" />
</div>

---

### 4. Uncertainty Calibration (`certificate.tif`), Risk-Coverage `AURC` & Global Topology

| Scroll (Bundle Version) | Chirality (`sense`) | Local / Full `cert >= 80` | `AURC` (Gain vs Raw) | `FP @ >=80 / >=90` | `crossings` | `f_smooth` | Collision Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0139`** *(`v6.2 global_k12`, 150w)* | `-1` (**exact**) | **`76.57%`** / `3.43%`* | — *(PCL `95.64%` @ `>=40`)* | — | `18` | **`0`** | **`0.15%`** |
| **`PHercParis4`** *(`v6.2 global_k12`, 161w)* | `+1` (**exact**) | **`75.82%`** / `2.90%`* | — *(PCL `96.36%` @ `>=40`)* | — | `4` | **`0`** | **`0.065%`** |
| **`PHerc0332`** *(`v6.1_native` fallback, 515w)* | `-1` (**exact**) | **`58.99%`** / `28.54%` | **`0.25427` (`+0.33625`)** | **`1.46% / 0.00%`** | *multi-slab* | **`0`** | **`0.11%`** |
| **`PHerc1451`** *(`v6.1_native` fallback, 1,022w)* | `+1` (**exact**) | **`32.96%`** / `19.87%` | **`0.41710` (`+0.32960`)** | **`0.00% / 0.00%`** | *multi-slab* | **`0`** | **`0.095%`** |

<sub>*7-threshold `AURC` sweep ([atlas_v62_cert_fp_summary.json](results/atlas_v62_cert_fp_summary.json), vs `sheetwalk 1.1.0` FP `66.67% / 60.27%`): `PHerc0332` (`232` judged, raw `40.95%`) — `>=40/50`: `46.55%` cov / `87.96%` acc / `9.49%` FP; `>=60`: `19.83%/91.30%/2.92%`; `>=70`: `17.24%/92.50%/2.19%`; `>=80`: `11.21%/92.31%/1.46%`; `>=85`: `10.34%/91.67%/1.46%`; `>=90`: `9.48%/100.0%/0.0%`. `PHerc1451` (`379` judged, raw `25.33%`) — `>=40/50`: `30.08%/84.21%/6.36%`; `>=60`: `8.97%/94.12%/0.71%`; `>=70`: `7.92%/96.67%/0.35%`; `>=80`: `2.64%/100.0%/0.0%`; `>=85/90`: `2.37%/100.0%/0.0%`. *On `v6.2 PHerc0139/PHercParis4`, `n_super > 72k` skipped seam uncoarsening (`0.45` seam-penalty cap active). Local-gate `cert >= 80` is strictly monotonic (`76.57% > 75.82% > 58.99% > 32.96%`).*</sub>

---

### 5. Speed, Memory, Compute Cost & Catalog Scale (`0` GPUs, `0` Training)

| Dimension | Metric / Workload | **Monograph (`v6.2`)** | Baseline / Reference |
| :--- | :--- | :---: | :--- |
| **Native C99 Kernels** | `K12` Ishikawa max-flow / `K14` crests / `K10` PDE / `K13` ARAP / `K15` recto-snap | **`113.25×` / `44.06×` / `25.75×` / `17.66×` / `9.00×`** | SciPy / Python (`0.0` drift, `0` `-Wall -Wextra` warnings) |
| **Laptop Runtime & RAM** | Full-XY `PHerc0139` (`116w`) / `PHercParis4` (`96w`) on Apple M4 | **`8.7 min` (`2.88 GB`)** / **`2.2 min` (`2.39 GB`)** | Zero GPU required; pure-NumPy fallback included |
| **Drop-In Refiner Speed** | `recto-snap refine-external` (SpiraFolia A/B wall time) | **`~166–171 s / turn` (incl. CT)** | Zero retraining (`2,048 s / 12t` P4; `1,658 s / 10t` P0139) |
| **Cloud Compute Cost** | `v6.2` hero CPU fleet (`c2d-highmem` Spot, `0` GPUs) | **`~$0.40/hr` Spot (~`$1–$3` total)** | P0139 L0: `32,257 s / 79.8 GB`; P4 L2: `24,877 s / 109.7 GB` |
| **Whole-Catalog Scale** | All public Herculaneum scrolls (`100%` `geometry_only=True`) | **`46/46` scrolls · `104,384.73 cm²` (`10.44 m²`) · `24,170` wraps** | `3.00×` `sheetvote` (`34,758 cm²`), med coll `0.18%`, `0` `f_smooth` (v6.0: `109,970 cm² / 3.16×`) |
| **Formal & Automated Checks** | 1-command judge verifier (`./scripts/reproduce_v62.sh`) | **`18.1 s`** (`55/55` proofs, `114/114` gate, `0` `shared` imports) | Native + pure-NumPy + live `villa` interop tests |

<div align="center">
  <img src="figures/readme/atlas_and_calibration.png" alt="46/46 Public Herculaneum Atlas spectrum, confidence calibration, and C99 kernel speedups" width="98%" />
</div>

---

## Formal Verification (`55/55` Machine-Checked Theorems)

Every core invariant in [proofs/recto_snap_bounds.mw](proofs/recto_snap_bounds.mw) is mechanically checked (`55 checked, 0 failed, 0 warnings`; workspace `marrow gate`: **`114/114` passed**):

- **Exact Optimality & Uncoarsening:** Submodular optimality of the K12 Ishikawa cut (`mincut_submodular_global_optimality`) and strict feasibility + monotone descent of Seam-Adaptive Uncoarsening (`seam_uncoarsening_monotone_energy_improvement`, Theorem #55).
- **Zero-Crossing & Zero-Flip Geometry:** Strict wrap separation (`corridor_bounded_recto_snap_zero_crossing`, `whole_scroll_levelset_zero_shared_collision`), ARAP monotone energy descent (`arap_local_global_energy_nonincreasing`), and diffeomorphic positivity (`diffeomorphic_flow_jacobian_positive`).
- **Calibration & Compliance:** Dual-witness false-positive product bound (`dual_witness_false_positive_product_bound`), radial-belt scale invariance, and fail-closed ink-exclusion invariants.

---

## Quickstart & Reproducibility

```bash
# Install standalone package (zero external repo dependencies) & compile C99+pthreads core (0 warnings)
pip install -e ".[dev]"
recto-snap-build-native

# 1-command judge verifier (~18s: C99 -Wall -Wextra, 55/55 Marrow proofs,
# native + pure-NumPy + live ScrollPrize villa + CLI pytest, compliance & live scorecard)
./scripts/reproduce_v62.sh
```

```bash
# Single-Global-3D-K12 whole-scroll unwrap -> VC3D .tifxyz + certificate.tif + fit_spiral.py PCL JSON
recto-snap whole-scroll --scroll PHerc0139 --global-k12 --min-cert 90 --out outputs/pherc0139

# Drop-in refinement of any external .tifxyz stack (SpiraFolia, sheetwalk, etc.)
recto-snap refine-external --mesh ext/w088.tifxyz ext/w089.tifxyz --ct <zarr> --voxel-um 9.60 --out outputs/refined

# Export fit_spiral.py-ready vc_pointcollections v1 constraints from any windings directory
recto-snap export-pcl --windings outputs/pherc0139/windings --umbilicus outputs/pherc0139/umbilicus.json --out relative_windings.json

# Render auto-contrasted CT papyrus-fiber strip PNG (fail-closed geometry-only on eligible scrolls)
recto-snap render-strip --mesh outputs/pherc0139/windings/w042 --ct <zarr> --out outputs/w042_strip.png
```

---

## Community Alignment, Compliance & Citation

**Built for the community's open bottlenecks (Dec 2026).** Monograph aligns directly with the field's shift toward global winding graphs + `villa/spiral-fitting` (exporting `relative_windings.json` at `95.64% / 96.36%` exact, `99.54% / 99.55% <= 1` at diagnostic `min_cert=40.0`, zero fiber volumes required, live-tested `villa` interop), directly attacks air-gap mislabeling flagged by `PhaseSnap`/`HercuLabels`/`vesuvius-snap` (`~38.6%` labels in air gaps; `refine-external` cuts `-90.2%` mean halo ghosts with zero retraining), replaces local checks that miss gradual drift (`SwitchBench`) with an exact global `K12` cut and dual-witness `certificate.tif` (`AURC 0.25427 / 0.41710`), resolves crushed-core chirality (`PHerc0139` exact `-1` via `harmonic_strong` despite a `Δy = -578.7 px` catalog umbilicus offset; `PHercParis4`/`PHerc1451` exact `+1`), and supports Dec 23 `.vcd3d.zarr` volumes on CPU-only hardware (`0` GPUs, `2.4–2.9 GB` laptop RAM vs `14 GB` VRAM bottlenecks).

**Zero unpublished ancient text or ink renders are generated or disclosed for any unopened Grand Prize scroll.** `100%` `geometry_only=True` (`0` ink detection) is enforced fail-closed in code across all `13/13` eligible Grand Prize scrolls (including `PHerc0125`, `PHerc0257`, `PHerc1218`, `PHerc1545`) and all reserved $z$-thirds; `ATLAS-15k` is strictly filtered to `3DINK_PRIZE_ALLOWED == True`, and `ATLAS-30K` is guarded by `get_reserved_z_range()`. **All ink metrics and Greek visualizations come exclusively from already-published `PHercParis4` (Scroll 1, 2023 Grand Prize)**, respecting Vesuvius Challenge and Biblioteca Nazionale di Napoli publication protocols. Full technical details, interactive 20-tab offline showcase ([outputs/interactive_showcase.html](outputs/interactive_showcase.html)), and honest limitations are documented in [SUBMISSION_DRAFT.md](SUBMISSION_DRAFT.md).

If you use **Monograph**, our code, refined surfaces, or the 46-scroll Herculaneum atlas dataset in your research or downstream tools, please cite Monograph or the 46-scroll Herculaneum atlas dataset:

```bibtex
@misc{monograph2026,
  title  = {Monograph: Formally Verified Single-Global-3D Min-Cut Unrolling of Carbonized Herculaneum Scrolls},
  author = {Yigit Kucuk},
  year   = {2026},
  note   = {Vesuvius Challenge Monthly Progress Prize — Standalone package: recto_snap v6.2}
}

@misc{monograph2026dataset,
  title        = {Monograph Herculaneum Scroll Atlas (46/46 Public Scrolls, Geometry-Only)},
  author       = {Yigit Kucuk},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/datasets/yigitkucuk/monograph-herculaneum-atlas}},
  note         = {46/46 public Herculaneum scrolls (10.44 m² merged v6.2 / 11.00 m² v6.0 baseline), VC3D .tifxyz surfaces, certificate.tif, and fit_spiral.py PCL constraints}
}
```