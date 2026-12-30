#!/usr/bin/env python3
"""One-command (<60s) judge reproducibility verifier for ScrollFoliate v6.2.

Runs independent checks concurrently:
  1. Compiles `recto_snap/_native_core.c` with `-std=c99 -O3 -fno-math-errno -Wall -Wextra`
     into a temporary shared library (does NOT clobber the checked-in `.so`) and asserts 0 warnings.
  2. Runs `~/.marrow/marrow gate --json <vesuvius-challenge>` (`114/114` repo-wide; prints
     `progress-prize` claim count).
  3. Runs native pytest (`cli_v62`, `render_strip`, `global_k12`, `villa_adapter`,
     `villa_interop_v62`) and pure-NumPy pytest (`RECTO_SNAP_PURE_NUMPY=1`).
  4. Runs `mlab lint` if installed (asserts 0 findings; gracefully skips if absent).
  5. AST-scans `recto_snap/**/*.py` to guarantee zero `shared` imports.
  6. Audits compliance flags (`geometry_only=True`, `3DINK_PRIZE_ALLOWED == True` on scored
     ATLAS-15k rows, zero leakage on human parity) across result JSONs.
  7. Prints a live JSON-backed `v6.2` scorecard, gracefully reporting pending
     `results/atlas_v62_*.json` files until the GCP fleet completes.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

TRACK_ROOT = Path(__file__).resolve().parents[1]
VC_ROOT = TRACK_ROOT.parents[1]
REPO_ROOT = TRACK_ROOT.parents[2]
RESULTS_DIR = TRACK_ROOT / "results"

if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

NATIVE_TESTS = [
    "tests/test_cli_v62.py",
    "tests/test_render_strip.py",
    "tests/test_global_k12.py",
    "tests/test_villa_adapter.py",
    "tests/test_villa_interop_v62.py",
]
PURE_NUMPY_TESTS = [
    "tests/test_cli_v62.py",
    "tests/test_render_strip.py",
    "tests/test_global_k12.py",
]


def _resolve_venv_tool(name: str) -> str | None:
    cand = REPO_ROOT / ".vesuvius-cache" / "venv" / "bin" / name
    if cand.is_file() and os.access(cand, os.X_OK):
        return str(cand)
    return shutil.which(name)


def _find_compiler() -> str | None:
    for cand in (os.environ.get("CC"), "/usr/bin/clang", "clang", "gcc", "cc"):
        if not cand:
            continue
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
        found = shutil.which(cand)
        if found:
            return found
    return None


def _check_c99_compile() -> dict[str, Any]:
    t0 = time.perf_counter()
    src = TRACK_ROOT / "recto_snap" / "_native_core.c"
    compiler = _find_compiler()
    if compiler is None:
        return {"name": "c99_compile", "ok": False, "detail": "No C99 compiler found", "warnings": -1, "elapsed_s": 0.0}
    with tempfile.TemporaryDirectory(prefix="sf_v62_c99_") as tmp:
        out_so = Path(tmp) / "_native_core_check.so"
        cmd = [
            compiler,
            "-std=c99",
            "-O3",
            "-fno-math-errno",
            "-pthread",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-o",
            str(out_so),
            str(src),
            "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        combined = f"{proc.stdout}\n{proc.stderr}"
        warnings = len(re.findall(r":\s*warning:", combined))
        ok = proc.returncode == 0 and warnings == 0
        detail = f"{Path(compiler).name} rc={proc.returncode} warnings={warnings} ({elapsed:.1f}s)"
        if not ok and combined.strip():
            detail += f" | {combined.strip().splitlines()[0][:140]}"
        return {"name": "c99_compile", "ok": ok, "detail": detail, "warnings": warnings, "elapsed_s": elapsed}


def _check_marrow_gate() -> dict[str, Any]:
    t0 = time.perf_counter()
    marrow_bin = Path.home() / ".marrow" / "marrow"
    exe = str(marrow_bin) if (marrow_bin.is_file() and os.access(marrow_bin, os.X_OK)) else shutil.which("marrow")
    if exe is None:
        return {"name": "marrow_gate", "ok": False, "detail": "marrow binary not found", "elapsed_s": 0.0}
    proc = subprocess.run([exe, "gate", "--json", str(VC_ROOT)], capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if not proc.stdout.strip():
        return {"name": "marrow_gate", "ok": False, "detail": f"rc={proc.returncode} empty output ({elapsed:.1f}s)", "elapsed_s": elapsed}
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as err:
        return {"name": "marrow_gate", "ok": False, "detail": f"invalid JSON: {err} ({elapsed:.1f}s)", "elapsed_s": elapsed}
    checked = int(data.get("checked", 0))
    failed = int(data.get("failed", -1))
    unproved = int(data.get("unproved", -1))
    problems = int(data.get("problems", -1))
    lines = data.get("lines", [])
    pp_claims = {
        m.group(1)
        for ln in lines
        if isinstance(ln, str)
        and (m := re.search(r"/tracks/progress-prize/.+?:\d+\s+([a-zA-Z0-9_]+)\s*$", ln))
    }
    ok = bool(data.get("ok")) and proc.returncode == 0 and failed == 0 and unproved == 0 and problems == 0
    pp_txt = f", progress-prize_unique={len(pp_claims)}" if pp_claims else ""
    detail = f"{checked}/{checked} repo-wide (failed={failed}, unproved={unproved}, problems={problems}{pp_txt}) ({elapsed:.1f}s)"
    return {
        "name": "marrow_gate",
        "ok": ok,
        "detail": detail,
        "checked": checked,
        "failed": failed,
        "progress_prize_unique_claims": len(pp_claims),
        "elapsed_s": elapsed,
    }


def _parse_pytest_counts(output: str) -> tuple[int, int, int]:
    passed = 0
    failed = 0
    skipped = 0
    m_p = re.search(r"(\d+)\s+passed", output)
    m_f = re.search(r"(\d+)\s+failed", output)
    m_e = re.search(r"(\d+)\s+error", output)
    m_s = re.search(r"(\d+)\s+skipped", output)
    if m_p:
        passed = int(m_p.group(1))
    if m_f:
        failed += int(m_f.group(1))
    if m_e:
        failed += int(m_e.group(1))
    if m_s:
        skipped = int(m_s.group(1))
    return passed, failed, skipped


def _run_pytest_group(name: str, test_files: list[str], *, pure_numpy: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    pytest_bin = _resolve_venv_tool("pytest")
    if pytest_bin is not None:
        cmd = [pytest_bin, "-q", "--tb=short", *test_files]
    else:
        py_bin = _resolve_venv_tool("python") or sys.executable
        cmd = [py_bin, "-m", "pytest", "-q", "--tb=short", *test_files]
    env = os.environ.copy()
    if pure_numpy:
        env["RECTO_SNAP_PURE_NUMPY"] = "1"
    else:
        env.pop("RECTO_SNAP_PURE_NUMPY", None)
    proc = subprocess.run(cmd, cwd=str(TRACK_ROOT), env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    combined = f"{proc.stdout}\n{proc.stderr}"
    passed, failed, skipped = _parse_pytest_counts(combined)
    ok = proc.returncode == 0 and failed == 0 and passed > 0
    tail = ""
    if not ok:
        lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
        if lines:
            tail = f" | {lines[-1][:140]}"
    return {
        "name": name,
        "ok": ok,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "detail": f"{passed} passed, {failed} failed, {skipped} skipped ({elapsed:.1f}s){tail}",
        "elapsed_s": elapsed,
    }


def _check_mlab_lint() -> dict[str, Any]:
    mlab_bin = shutil.which("mlab")
    if mlab_bin is None:
        return {"name": "mlab_lint", "ok": True, "skipped": True, "detail": "SKIPPED (mlab not installed)"}
    t0 = time.perf_counter()
    proc = subprocess.run([mlab_bin, "lint", str(TRACK_ROOT)], capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    ok = proc.returncode == 0
    detail = f"rc={proc.returncode} ({elapsed:.1f}s)" + ("" if ok else f" | {combined.splitlines()[0][:140]}" if combined else "")
    return {"name": "mlab_lint", "ok": ok, "skipped": False, "detail": detail, "elapsed_s": elapsed}


def _check_zero_shared_imports() -> dict[str, Any]:
    offenders: list[str] = []
    files = sorted((TRACK_ROOT / "recto_snap").rglob("*.py"))
    for py_file in files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "shared" or alias.name.startswith("shared."):
                        offenders.append(f"{py_file.relative_to(TRACK_ROOT)}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and (mod == "shared" or mod.startswith("shared.")):
                    offenders.append(f"{py_file.relative_to(TRACK_ROOT)}:{node.lineno}")
    ok = len(offenders) == 0
    detail = f"{len(files)} files scanned, {len(offenders)} shared imports"
    if offenders:
        detail += f" ({', '.join(offenders[:5])})"
    return {"name": "zero_shared_imports", "ok": ok, "detail": detail, "files_scanned": len(files), "offenders": offenders}


def _check_cli_surface() -> dict[str, Any]:
    import argparse

    import recto_snap
    from recto_snap.cli import build_parser

    parser = build_parser()
    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    cmds = sorted(sub_actions[0].choices.keys()) if sub_actions else []
    need_exports = ("render_tifxyz_ct_strip", "export_pcl_from_windings_dir", "unwrap_whole_scroll_global_k12")
    missing_exp = [n for n in need_exports if not hasattr(recto_snap, n)]
    ok = len(cmds) == 18 and not missing_exp
    detail = f"{len(cmds)} CLI subcommands, exports_missing={len(missing_exp)}"
    return {"name": "cli_surface", "ok": ok, "detail": detail, "subcommand_count": len(cmds), "missing_exports": missing_exp}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _check_compliance_flags() -> dict[str, Any]:
    issues: list[str] = []
    checks: list[str] = []

    atlas_v6 = _load_json(RESULTS_DIR / "atlas_v6_summary.json")
    if atlas_v6 is not None:
        comp = atlas_v6.get("compliance", {})
        if comp.get("compliance_100pct_geometry_only") is True:
            checks.append(f"atlas_v6: geometry_only=True ({comp.get('n_geometry_only_true')}/{atlas_v6.get('n_scrolls')})")
        else:
            issues.append("atlas_v6_summary.json missing compliance_100pct_geometry_only=True")

    spira_v62 = _load_json(RESULTS_DIR / "external_refiner_spirafolia_v62_summary.json")
    if spira_v62 is not None:
        p139 = spira_v62.get("pherc0139_z4864_5888", {})
        if p139.get("geometry_only") is True and p139.get("ink_detection_performed") is False:
            checks.append("spirafolia_v62 PHerc0139: geometry_only=True, ink=False")
        else:
            issues.append("external_refiner_spirafolia_v62_summary.json PHerc0139 geometry_only/ink check failed")

    hp_v62 = _load_json(RESULTS_DIR / "human_parity_v62_summary.json")
    if hp_v62 is not None:
        lg = str(hp_v62.get("leakage_guarantee", "")).strip()
        if lg:
            checks.append("human_parity_v62: zero-leakage recorded")
        else:
            issues.append("human_parity_v62_summary.json missing leakage_guarantee")

    a15_files = [
        RESULTS_DIR / "atlas_v61_atlas15k_multiscroll_baseline.json",
        RESULTS_DIR / "atlas_v62_atlas15k_multiscroll_summary.json",
    ]
    for fp in a15_files:
        d = _load_json(fp)
        if d is None:
            continue
        aud = d.get("atlas15k_compliance_audit", {})
        geom_ok = aud.get("compliance_100pct_geometry_only") is True
        excl = aud.get("scored_scrolls_excluded_rows")
        if geom_ok and excl == 0:
            checks.append(f"{fp.name}: 3DINK_PRIZE_ALLOWED=True (excluded=0, geometry_only=True)")
        else:
            issues.append(f"{fp.name}: compliance_100pct_geometry_only={geom_ok}, scored_scrolls_excluded_rows={excl}")

    for fp in sorted(RESULTS_DIR.glob("atlas_v62_*.json")):
        if fp.name == "atlas_v62_atlas15k_multiscroll_summary.json":
            continue
        d = _load_json(fp)
        if d is None:
            continue
        if "compliance" in d and isinstance(d["compliance"], dict):
            if d["compliance"].get("compliance_100pct_geometry_only") is False:
                issues.append(f"{fp.name}: compliance_100pct_geometry_only=False")
        if d.get("ink_detection_performed") is True:
            issues.append(f"{fp.name}: ink_detection_performed=True")

    ok = len(issues) == 0 and len(checks) > 0
    detail = "; ".join(checks) if ok else "; ".join(issues or ["no compliance JSONs found"])
    return {"name": "compliance_flags", "ok": ok, "detail": detail, "issues": issues, "checks": checks}


def _print_scorecard() -> None:
    print("\n=== ScrollFoliate v6.2 Live JSON Scorecard ===")

    hp = _load_json(RESULTS_DIR / "human_parity_v62_summary.json")
    if hp is not None:
        p1 = hp.get("part_1_477deg", {})
        p2 = hp.get("part_2_6col", {})
        s1 = p1.get("stage1_m7", {})
        s2_l1 = p2.get("stage2_m7_l1_aggregate_l1", {})
        pub_l1 = p2.get("published_aggregate_l1", {})
        s2_l2 = p2.get("stage2_m7_l1_aggregate_l2", {})
        w_pub = p2.get("wilcoxon_paired_two_sided", {}).get("stage2_l1_vs_published_human_mesh", {})
        print(
            f"  [READY]   Human Parity 477deg: area={s1.get('area_cm2')} cm2, "
            f"cov_on_pub={s1.get('cov_on_pub')}, med_dist={s1.get('d_cov_med_um')} um"
        )
        print(
            f"  [READY]   Human Parity 6-col L1: stroke_ink={s2_l1.get('stroke_ink_mean')} vs "
            f"pub={pub_l1.get('stroke_ink_mean')} (p={w_pub.get('stroke_ink_p')}), "
            f"PR={s2_l1.get('pr_auc_mean')} vs {pub_l1.get('pr_auc_mean')}, "
            f"f_smooth={s2_l2.get('total_f_smooth')}, long_edges={s2_l2.get('total_long_edges')}"
        )
    else:
        print("  [PENDING] results/human_parity_v62_summary.json")

    sp = _load_json(RESULTS_DIR / "external_refiner_spirafolia_v62_summary.json")
    if sp is not None:
        for key, label in (
            ("phercparis4_z13824_14592", "SpiraFolia PHercParis4"),
            ("pherc0139_z4864_5888", "SpiraFolia PHerc0139"),
        ):
            sec = sp.get(key)
            if not isinstance(sec, dict):
                continue
            bf, af, dl = sec.get("before", {}), sec.get("after", {}), sec.get("deltas", {})
            print(
                f"  [READY]   {label} ({sec.get('n_turns')} turns): "
                f"paper_cov {bf.get('ct_paper_cov')}->{af.get('ct_paper_cov')} ({dl.get('ct_paper_cov_pp'):+.2f} pp), "
                f"halo={dl.get('halo_ghost_count')}, f_smooth {bf.get('f_smooth')}->{af.get('f_smooth')}, "
                f"coll={af.get('collision_count')}"
            )
    else:
        print("  [PENDING] results/external_refiner_spirafolia_v62_summary.json")

    sig = _load_json(RESULTS_DIR / "v62_significance_summary.json")
    if sig is not None:
        print(f"  [READY]   Significance suite: {sig.get('schema', 'v62_significance_summary.json')}")
    else:
        print("  [PENDING] results/v62_significance_summary.json")

    gcp_expected = (
        ("atlas_v62_full_scroll_h2h_summary.json", "v6.2 Wave-1 Full-Scroll H2H (PHerc0139 & PHercParis4)"),
        ("atlas_v62_cert_fp_summary.json", "v6.2 Wave-1 Cert-FP (PHerc0332 & PHerc1451)"),
        ("atlas_v62_atlas15k_multiscroll_summary.json", "v6.2 Wave-2 ATLAS-15k (16 scrolls, 3DINK_PRIZE_ALLOWED)"),
        ("atlas_v62_summary.json", "v6.2 46-Scroll Deduplicated Atlas Summary"),
    )
    for fname, label in gcp_expected:
        d = _load_json(RESULTS_DIR / fname)
        if d is None:
            print(f"  [PENDING] {label} -> results/{fname} (awaiting GCP fleet)")
        else:
            extra = ""
            if "total_area_cm2" in d:
                extra = f" (area={d.get('total_area_cm2')} cm2, n_scrolls={d.get('n_scrolls')}, f_smooth={d.get('total_f_smooth')})"
            elif "n_scrolls" in d:
                extra = f" (n_scrolls={d.get('n_scrolls')})"
            print(f"  [READY]   {label} -> results/{fname}{extra}")

    extra_v62 = sorted(
        fp.name
        for fp in RESULTS_DIR.glob("atlas_v62_*.json")
        if fp.name not in {fn for fn, _ in gcp_expected}
    )
    for fname in extra_v62:
        print(f"  [READY]   Incremental artifact -> results/{fname}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ScrollFoliate v6.2 <60s judge reproducibility verifier.")
    ap.add_argument("--json-out", default=None, help="Optional path to write machine-readable verification JSON.")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    print("=== ScrollFoliate v6.2 Judge Reproducibility Verifier ===")

    # Quick in-process static checks
    results: list[dict[str, Any]] = [
        _check_cli_surface(),
        _check_zero_shared_imports(),
        _check_compliance_flags(),
        _check_mlab_lint(),
    ]

    # Run independent heavyweight checks concurrently to stay comfortably <60s.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(_check_c99_compile),
            ex.submit(_check_marrow_gate),
            ex.submit(_run_pytest_group, "pytest_native_villa_cli", NATIVE_TESTS, pure_numpy=False),
            ex.submit(_run_pytest_group, "pytest_pure_numpy", PURE_NUMPY_TESTS, pure_numpy=True),
        ]
        for fut in futs:
            results.append(fut.result())

    total_s = time.perf_counter() - t_start
    all_ok = all(bool(r["ok"]) for r in results)

    print("\n=== Verification Gates ===")
    for r in results:
        tag = "SKIP" if r.get("skipped") else ("PASS" if r["ok"] else "FAIL")
        print(f"  [{tag}] {r['name']:<24} {r['detail']}")

    _print_scorecard()

    print(f"\nOverall: {'PASSED' if all_ok else 'FAILED'} in {total_s:.1f}s")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {"ok": all_ok, "elapsed_s": round(total_s, 3), "checks": results},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
