# Contributing to Monograph (`recto_snap`)

Contributions, bug reports, interoperability improvements (ScrollPrize `villa`, `SpiraFolia`, `sheetwalk`, `fit_spiral.py`), and benchmark reproductions are welcome.

## Strict Cultural-Heritage Requirement

All PRs, tests, fixtures, and issues **must** preserve fail-closed **`geometry_only=True`** (`ink_detection_performed=False`) on every eligible Grand Prize scroll and reserved *z*-third. Never post, attach, or commit unpublished ancient text or ink renders from any unopened Herculaneum scroll.

## Local Development Setup

```bash
pip install -e ".[dev]"
recto-snap-build-native
```

## Verification Checklist

1. **Zero compiler warnings** under `clang -std=c99 -O3 -fno-math-errno -pthread -Wall -Wextra -shared -fPIC recto_snap/_native_core.c -o /tmp/check.so -lm`.
2. **Standalone package hygiene:** zero imports from external monorepo `shared` modules; keep `recto_snap` self-contained with its automatic pure-NumPy fallback intact.
3. **Tests:**
   ```bash
   pytest tests/test_global_k12.py tests/test_cli_v6.py
   ```
   *(Note: two tests in `tests/test_villa_interop_v62.py` check a sibling `.vesuvius-cache/villa` checkout when run inside the original research workspace.)*
4. **Full verifier (when Marrow + `.vesuvius-cache/villa` are present):** `./scripts/reproduce_v62.sh`.
5. **Reproducible numbers:** never edit `results/*.json` by hand to match prose; generate summaries from benchmark scripts.
