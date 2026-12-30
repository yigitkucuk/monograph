# Changelog

All notable changes to **Monograph (`recto_snap`)** are documented here.
*(Note: the Python package `version` field in `pyproject.toml` remains `"6.0.0"` for compatibility with existing test suites and bundle schemas; release milestones are tagged `v6.2.0`.)*

## v6.2.0 (2026-12-30) — Single-Global-3D-K12 Full-Scroll Heroes & 46/46 Merged Atlas

- **Full-scroll `global_k12` heroes:**
  - `PHerc0139` L0 (`z=3072..7936`, `150` windings, `2,276.67 cm²`, `f_smooth=0`, `coll=0.15%`, `crossings=18`): `r|c` `21.22% → 82.56%` (`+61.34 pp`), `w1` `43.80% → 97.61%`, `r|all` `13.78% → 50.79%` (beats `turncount_run` `40.51%`), `ATLAS-15k same` `80.28% → 89.41%` (`+9.13 pp`, `cert_firm_same 99.07%`).
  - `PHercParis4` L2 (`z=13568..16256`, `161` windings, `2,359.52 cm²`, `f_smooth=0`, `coll=0.065%`, `crossings=4`): unseen `z13824` `counted_rows` `65.53% → 96.05%` (`+30.52 pp`), `strips 84.38%`, `ink3d r4 37.99% → 57.19%`; unseen `z15232` `ink3d r4 39.66% → 62.83%`, `r10 96.61%`.
- **Merged 46/46 geometry-only Atlas (`atlas_v62_summary.json`):** `104,384.73 cm²` (`10.4385 m²`, `3.00×` `sheetvote`), `24,170` windings, `f_smooth=0`, median collision `0.18%`, `100% geometry_only=True`.
- **Verified `v6.1_native` `cert-fp` / `AURC` fallbacks:** `PHerc0332` `AURC 0.25427` (`FP 1.46%` @ `>=80`, `0.00%` @ `>=90`); `PHerc1451` `AURC 0.41710` (`FP 0.00%` @ `>=80–90`).
- **Performance & audit fixes:** Vectorized super-node coarsening (`57×–74×` faster coarse `K12`), `float32`-preserving parallel winding audit (`10M`-vert synthetic stress test in `8.82s`), `18` zero-warning C99+pthreads symbols, `18` CLI subcommands (`+render-strip`, `+export-pcl`, `--global-k12`).
- **Formal proofs:** Expanded from `48` to `55/55` machine-checked claims (`114/114` workspace Marrow gate), adding `seam_uncoarsening_monotone_energy_improvement` (Theorem #55).
- **Visuals & showcase:** Rebuilt `fig17`–`fig21`, 20-tab offline `outputs/interactive_showcase.html`, website-matched Ocean-Ink README figures (`figures/readme/`), and live showcase at `https://yigitkucuk.com/monograph/`.

## v6.1 (2026-12-28) — Zero-Leakage 6/6 Human Parity & Universal External Refiner

- OS-isolated `m7_seeded` solver beating published human meshes on `6/6` `PHercParis4` Greek columns across all 5 metrics (`+41.0%` stroke ink, `PR-AUC 0.6705 > 0.6188`, `p=0.03125`, `0/0/0/0` topology).
- Universal drop-in `refine-external` A/B across `SpiraFolia 0.5.0` (`22/22`) and `sheetwalk 1.1.0` (`10/10`): `32/32` wins, `+23.96 pp` CT papyrus coverage, `−90.2%` mean halo ghosts, `f_smooth 103 → 0` (`p=4.66e-10`).

## v6.0 (2026-12-27) — 46/46 Public Scroll Catalog & C99 K12–K15 Core

- First zero-click surface map across all `46/46` public Herculaneum scrolls (`109,969.79 cm²` / `10.997 m²`, `f_smooth=0`, `100% geometry_only=True`).
- Zero-dependency C99+pthreads kernels `K12`–`K15` (exact cyclic Ishikawa min-cut up to `113.25×`, ARAP, dual-witness crests, corridor-bounded recto snap) with automatic pure-NumPy fallback.

## v5.0 → v0.2 — Multi-Slab Phase, Book-Peel & Proof Foundation

- `40/40` foundational formal proofs in `proofs/recto_snap_bounds.mw`, `5/5` zero-click Book-Peel wraps, Nyquist-safe `slab-phase`, `isosurface` extraction, `multiscroll-iso`, and standalone CLI packaging.
