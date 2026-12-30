# Security & Cultural-Heritage Policy

## Reporting a Vulnerability

If you discover a security issue in `recto_snap` (for example, unsafe archive extraction, path traversal in `.tifxyz` / Zarr I/O, or a compliance-guard bypass), please open a private security advisory on GitHub or contact the maintainer (**Yigit Kucuk**, `@yigitkucuk`) before disclosing publicly.

## Cultural-Heritage & Non-Disclosure Guardrails

**Monograph enforces fail-closed `geometry_only=True` across all `13/13` eligible Grand Prize scrolls** (including `PHerc0125`, `PHerc0257`, `PHerc1218`, and `PHerc1545`) and all reserved *z*-thirds.

- If you find any code path that could trigger ink detection, render unpublished text, or bypass `get_reserved_z_range()` / `3DINK_PRIZE_ALLOWED == True` filtering, please treat it as a **high-priority bug** and report it immediately.
- Please do **not** post unpublished ink predictions or text renders in public issues, discussions, or pull requests. All ink figures in this repository derive strictly from already-published `PHercParis4` (Scroll 1, 2023 Grand Prize).
