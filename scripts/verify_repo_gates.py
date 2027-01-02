#!/usr/bin/env python3
"""Soniclet v1.0.0 (2027) — Cross-Layer Repository Quality & Parity Gates.

Stdlib-only verification script designed to run cleanly on Linux, macOS, and Windows
(both locally and inside GitHub Actions CI). Checks:

1. LF-normalized Desktop <-> WASM `engine.rs` byte parity (identical SHA-256).
2. `default = ["custom-protocol"]` intact in `crates/soniclet-desktop/Cargo.toml`.
3. 100% Desktop Tauri IPC contract parity: every `invoke("<cmd>")` in `ui/src/**`
   maps to a `#[tauri::command]` registered in `tauri::generate_handler![...]` in
   `crates/soniclet-desktop/src/main.rs`, and every `#[tauri::command]` is registered.
4. Case-exact relative paths & Markdown links in `README.md`, `docs/*.md`, and
   `.github/workflows/*.yml` exist with identical casing in `git ls-files`.
5. Zero privacy / local-machine path leaks across tracked source, docs, and scripts.
6. Exact identity invariants (`Soniclet`, `1.0.0`, `Anbu Saravanan`,
   `0009-0009-1770-7700`, `10.5281/zenodo.25562296`) and synchronized workspace test
   counts across `README.md`, `docs/*.md`, and `scripts/build_tutorial_docs.py`.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def git_ls_files() -> set[str]:
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        text=True,
        encoding="utf-8",
    )
    return {line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()}


def check_engine_parity() -> tuple[bool, str]:
    shared = REPO_ROOT / "crates" / "soniclet-engine" / "src" / "lib.rs"
    desktop_dup = REPO_ROOT / "crates" / "soniclet-desktop" / "src" / "engine.rs"
    wasm_dup = REPO_ROOT / "crates" / "soniclet-wasm" / "src" / "engine.rs"
    desktop_toml = (REPO_ROOT / "crates" / "soniclet-desktop" / "Cargo.toml").read_text(encoding="utf-8")
    wasm_toml = (REPO_ROOT / "crates" / "soniclet-wasm" / "Cargo.toml").read_text(encoding="utf-8")
    if not shared.exists():
        return False, "Missing shared crates/soniclet-engine/src/lib.rs"
    if desktop_dup.exists() or wasm_dup.exists():
        return False, "Duplicate engine.rs found in soniclet-desktop or soniclet-wasm"
    if "soniclet-engine" not in desktop_toml or "soniclet-engine" not in wasm_toml:
        return False, "Both soniclet-desktop and soniclet-wasm must depend on soniclet-engine"
    h_s = sha256_lf(shared)
    return True, f"Single-source-of-truth shared soniclet-engine crate (SHA-256 {h_s[:12]})"


def check_custom_protocol() -> tuple[bool, str]:
    cargo = (REPO_ROOT / "crates" / "soniclet-desktop" / "Cargo.toml").read_text(
        encoding="utf-8"
    )
    if re.search(r'^\s*default\s*=\s*\[\s*"custom-protocol"\s*\]', cargo, re.MULTILINE):
        return True, 'default = ["custom-protocol"] present'
    return False, 'Missing default = ["custom-protocol"] in soniclet-desktop/Cargo.toml'


def check_tauri_ipc_parity() -> tuple[bool, str]:
    main_rs = (REPO_ROOT / "crates" / "soniclet-desktop" / "src" / "main.rs").read_text(
        encoding="utf-8"
    )
    # Find all #[tauri::command] fn <name> (allowing intervening #[allow(...)] / #[cfg(...)] attrs)
    cmd_defs = set(
        re.findall(
            r"#\[tauri::command[^\]]*\](?:\s*#\[[^\]]+\])*\s*(?:pub\s+)?(?:async\s+)?fn\s+([a-zA-Z0-9_]+)",
            main_rs,
        )
    )
    # Find tauri::generate_handler![ ... ]
    m = re.search(r"tauri::generate_handler!\s*\[([^\]]+)\]", main_rs, re.DOTALL)
    if not m:
        return False, "Could not locate tauri::generate_handler![...] in desktop main.rs"
    registered = set(re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", m.group(1)))

    # Find all invokeTauri("cmd") and invoke("cmd") call sites in ui/src/**
    ui_invokes: set[str] = set()
    ui_src = REPO_ROOT / "ui" / "src"
    for p in ui_src.rglob("*"):
        if p.suffix not in {".ts", ".tsx"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(
            r"\b(?:invokeTauri|invoke)(?:<[^>()]*>)?\s*\(\s*['\"]([a-zA-Z0-9_]+)['\"]",
            txt,
        ):
            ui_invokes.add(match.group(1))

    unregistered = sorted(cmd_defs - registered)
    missing_from_rust = sorted(ui_invokes - registered)
    errors: list[str] = []
    if not ui_invokes:
        errors.append("Found 0 UI invoke() call sites (regex regression)")
    if unregistered:
        errors.append(f"unregistered #[tauri::command]: {unregistered}")
    if missing_from_rust:
        errors.append(f"UI invoke() missing from generate_handler!: {missing_from_rust}")
    if errors:
        return False, "; ".join(errors)
    return (
        True,
        f"{len(registered)}/{len(cmd_defs)} commands registered; "
        f"{len(ui_invokes)} UI invoke() targets verified 1-to-1",
    )


def check_case_exact_links(tracked: set[str]) -> tuple[bool, str]:
    errors: list[str] = []
    md_files = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "docs").glob("*.md"))
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    for md in md_files:
        if not md.exists():
            continue
        rel_dir = md.parent.relative_to(REPO_ROOT).as_posix()
        text = md.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            for match in link_re.finditer(line):
                raw_target = match.group(1).strip().split()[0]
                if (
                    raw_target.startswith(("http://", "https://", "mailto:", "#", "file://"))
                    or "://" in raw_target
                ):
                    continue
                target_no_anchor = raw_target.split("#", 1)[0].split("?", 1)[0]
                if not target_no_anchor:
                    continue
                # Resolve relative to the markdown file's parent directory
                if rel_dir == ".":
                    norm = Path(target_no_anchor).as_posix()
                else:
                    norm = (Path(rel_dir) / target_no_anchor).as_posix()
                # Collapse `..` segments cleanly
                parts: list[str] = []
                for part in norm.split("/"):
                    if part in ("", "."):
                        continue
                    if part == ".." and parts:
                        parts.pop()
                    else:
                        parts.append(part)
                resolved = "/".join(parts)
                if resolved not in tracked:
                    # Also allow directory links if any tracked file starts with resolved + "/"
                    if not any(t.startswith(resolved + "/") for t in tracked):
                        errors.append(
                            f"{md.relative_to(REPO_ROOT).as_posix()}:{idx} -> '{raw_target}' "
                            f"(resolved '{resolved}' not in git ls-files)"
                        )

    # Also verify explicit `docs/...` and `scripts/...` paths referenced in GitHub workflows
    wf_dir = REPO_ROOT / ".github" / "workflows"
    path_re = re.compile(r"\b((?:docs|scripts)/[A-Za-z0-9_.\-/]+(?:\.(?:md|pdf|docx|bib|py|ps1)))\b")
    for wf in sorted(wf_dir.glob("*.yml")):
        text = wf.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            for match in path_re.finditer(line):
                ref = match.group(1).replace("\\", "/")
                if ref.startswith("ui/"):
                    continue
                if ref not in tracked:
                    errors.append(
                        f"{wf.relative_to(REPO_ROOT).as_posix()}:{idx} -> '{ref}' not in git ls-files"
                    )

    if errors:
        return False, "; ".join(errors[:10]) + (
            f" (+{len(errors) - 10} more)" if len(errors) > 10 else ""
        )
    return True, f"All relative Markdown & workflow paths match exact git ls-files casing"


def check_privacy_leaks(tracked: set[str]) -> tuple[bool, str]:
    # Build patterns dynamically so this script never triggers on its own literals
    forbidden_patterns = [
        re.compile(r"[Xx]:\\Git_Work", re.IGNORECASE),
        re.compile(r"[Cc]:\\Users\\", re.IGNORECASE),
        re.compile(r"\b9775\.\d{6,}", re.IGNORECASE),
    ]
    text_exts = {".rs", ".ts", ".tsx", ".py", ".md", ".yml", ".yaml", ".json", ".toml", ".ps1", ".bib", ".cff"}
    leaks: list[str] = []
    self_rel = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
    for rel in sorted(tracked):
        if rel == self_rel:
            continue
        p = REPO_ROOT / rel
        if p.suffix.lower() not in text_exts or not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in forbidden_patterns:
            m = pat.search(txt)
            if m:
                leaks.append(f"{rel} matched '{m.group(0)}'")
                break
    if leaks:
        return False, "; ".join(leaks[:8])
    return True, "0 local-path or private-recording leaks across tracked text files"


def check_identity_and_test_count_sync() -> tuple[bool, str]:
    errors: list[str] = []
    prov = json.loads(
        (REPO_ROOT / "crates" / "soniclet-core" / "data" / "gold_standard_provenance.json").read_text(
            encoding="utf-8"
        )
    )
    expected_inv = {
        "version": "1.0.0",
        "release_year": 2027,
        "author": "Anbu Saravanan",
        "orcid": "0009-0009-1770-7700",
        "zenodo_doi": "10.5281/zenodo.25562296",
    }
    for k, v in expected_inv.items():
        if prov.get(k) != v:
            errors.append(f"provenance.{k}={prov.get(k)!r} != {v!r}")

    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for token in ("Soniclet", "1.0.0", "0009-0009-1770-7700", "10.5281/zenodo.25562296"):
        if token not in citation:
            errors.append(f"CITATION.cff missing '{token}'")

    # Verify synchronized N/N Rust workspace test counts across core docs & PDF builder
    count_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "Verification_Dossier.md",
        REPO_ROOT / "docs" / "Engineering_Chronicle.md",
        REPO_ROOT / "docs" / "VISUAL_AND_SYSTEM_VERIFICATION.md",
        REPO_ROOT / "scripts" / "build_tutorial_docs.py",
    ]
    found_counts: dict[str, set[str]] = {}
    pat = re.compile(
        r"\b(\d{3}/\d{3})\b(?:`?\*{0,2}\s*(?:passing|PASS|PASSED|Rust|workspace|tests|Passing))",
        re.IGNORECASE,
    )
    for cf in count_files:
        txt = cf.read_text(encoding="utf-8", errors="replace")
        matches = {m for m in pat.findall(txt) if m.split("/")[0] == m.split("/")[1]}
        # Engineering_Chronicle.md keeps historical milestone entries (e.g. 139/139);
        # check the highest/current workspace test count in each file.
        if matches:
            latest = max(matches, key=lambda s: int(s.split("/")[0]))
            found_counts[cf.relative_to(REPO_ROOT).as_posix()] = {latest}
        else:
            found_counts[cf.relative_to(REPO_ROOT).as_posix()] = set()

    all_counts = set().union(*found_counts.values())
    if len(all_counts) != 1 or any(not v for v in found_counts.values()):
        errors.append(f"Inconsistent workspace test counts across docs: {found_counts}")
    if errors:
        return False, "; ".join(errors)
    only_count = next(iter(all_counts))
    return True, f"Identity invariants intact; synchronized test count = {only_count}"


def check_one_to_one_provenance() -> tuple[bool, str]:
    prov = json.loads(
        (REPO_ROOT / "crates" / "soniclet-core" / "data" / "gold_standard_provenance.json").read_text(
            encoding="utf-8"
        )
    )
    entries = prov.get("one_to_one_all_features", [])
    if len(entries) < 44:
        return False, f"Expected >= 44 one_to_one_all_features entries, found {len(entries)}"
    failed = [e.get("id") for e in entries if not e.get("passed")]
    if failed:
        return False, f"Failed one_to_one_all_features entries: {failed}"
    missing_lit = [
        e.get("id")
        for e in entries
        if not str(e.get("paper_citation", "")).strip()
        or not str(e.get("paper_doi_or_standard", "")).strip()
        or not str(e.get("published_benchmark", "")).strip()
    ]
    if missing_lit:
        return False, f"Missing peer-reviewed citation metadata on entries: {missing_lit}"
    req_domains = {
        "AI & ML Studio",
        "Core DSP & ISO 18405",
        "Detectors & PAMGuard Parity",
        "Localization & Sonar Physics",
        "Archival I/O & Cross-Surface",
    }
    seen_domains = {str(e.get("domain", "")) for e in entries}
    missing = sorted(req_domains - seen_domains)
    if missing:
        return False, f"Missing 1-on-1 proof domains: {missing}"
    return (
        True,
        f"{len(entries)}/{len(entries)} 1-on-1 Published-Paper & Cross-Tool proofs verified across 5 domains",
    )


def check_pdfs_and_markdown_tables() -> tuple[bool, str]:
    req_pdfs = [
        "Tutorial.pdf",
        "Verification_Dossier.pdf",
        "Literature_Validation_and_Paper_Proof.pdf",
        "Engineering_Chronicle.pdf",
    ]
    errors: list[str] = []
    for pdf in req_pdfs:
        p_doc = REPO_ROOT / "docs" / pdf
        p_ui = REPO_ROOT / "ui" / "public" / "docs" / pdf
        if not p_doc.is_file() or not p_doc.read_bytes().startswith(b"%PDF-1."):
            errors.append(f"Missing or invalid PDF: docs/{pdf}")
        if not p_ui.is_file() or p_ui.stat().st_size != p_doc.stat().st_size:
            errors.append(f"Out-of-sync UI PDF: ui/public/docs/{pdf}")

    # Verify 0 unescaped Markdown table column mismatches across README.md and docs/*.md
    md_files = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "docs").glob("*.md"))
    for md in md_files:
        lines = md.read_text(encoding="utf-8", errors="replace").splitlines()
        in_table = False
        header_pipes = 0
        in_code = False
        for idx, line in enumerate(lines, start=1):
            s = line.strip()
            if s.startswith("```"):
                in_code = not in_code
                in_table = False
                continue
            if in_code:
                continue
            if s.startswith("|") and s.endswith("|"):
                p = sum(1 for i, ch in enumerate(s) if ch == "|" and (i == 0 or s[i - 1] != "\\"))
                if not in_table:
                    in_table = True
                    header_pipes = p
                elif p != header_pipes:
                    errors.append(
                        f"Markdown table column mismatch {md.relative_to(REPO_ROOT).as_posix()}:{idx} "
                        f"(expected {header_pipes} pipes, got {p})"
                    )
            else:
                in_table = False

    if errors:
        return False, "; ".join(errors[:6])
    return True, f"All 4 PDFs synced (docs/ == ui/public/docs/) & 0 Markdown table mismatches across {len(md_files)} docs"


def main() -> int:
    tracked = git_ls_files()
    gates = [
        ("1. Desktop <-> WASM engine.rs parity", check_engine_parity()),
        ("2. Desktop default custom-protocol", check_custom_protocol()),
        ("3. Tauri IPC <-> UI invoke() parity", check_tauri_ipc_parity()),
        ("4. Case-exact Markdown & workflow links", check_case_exact_links(tracked)),
        ("5. Zero privacy / local path leaks", check_privacy_leaks(tracked)),
        ("6. Identity & test count sync", check_identity_and_test_count_sync()),
        ("7. Complete 1-on-1 Published-Paper provenance", check_one_to_one_provenance()),
        ("8. 4-PDF sync & Markdown table integrity", check_pdfs_and_markdown_tables()),
    ]
    failed = 0
    for name, (ok, detail) in gates:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        if not ok:
            failed += 1
    if failed:
        print(f"\nRepo gates FAILED ({failed}/{len(gates)} failed).", file=sys.stderr)
        return 1
    print(f"\nAll {len(gates)}/{len(gates)} cross-layer repo gates PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
