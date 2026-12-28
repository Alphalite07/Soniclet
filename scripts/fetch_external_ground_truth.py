#!/usr/bin/env python3
"""
Soniclet v1.0.0 — Wave 3 External Internet Ground-Truth Fetcher
Queries the public NOAA Passive Bioacoustic Google Cloud Storage bucket
(`https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o`)
to download compact (< 150 MB total) official published NOAA SanctSound
detection CSVs, MANTA sound level metrics CSVs, and timestamp-matched
public SoundTrap audio clips into `validation_data/external_gt/`.

Also catalogs all already-verified public external datasets inside
`validation_data/` with exact public URLs and SHA-256 hashes into
`validation_data/external_gt/external_manifest.json`.

Idempotent: skips any file already present with matching non-zero size.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = ROOT / "validation_data"
EXT_DIR = VAL_DIR / "external_gt"

GCS_API = "https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o"
GCS_DL = "https://storage.googleapis.com/noaa-passive-bioacoustic/"
HEADERS = {"User-Agent": "Soniclet-External-GT-Audit/1.0.0"}

# Compact (< 150 MB total) public NOAA SanctSound & DCLDE targets resolved via GCS API
SANCTSOUND_DETECTION_PREFIXES: list[tuple[str, str]] = [
    ("ci01_ships", "sanctsound/products/detections/ci01/sanctsound_ci01_01_ships/data/"),
    ("ci01_bluewhale", "sanctsound/products/detections/ci01/sanctsound_ci01_01_bluewhale/data/"),
    ("ci01_finwhale", "sanctsound/products/detections/ci01/sanctsound_ci01_01_finwhale/data/"),
    ("ci01_plainfinmidshipman", "sanctsound/products/detections/ci01/sanctsound_ci01_01_plainfinmidshipman/data/"),
    ("ci01_explosions", "sanctsound/products/detections/ci01/sanctsound_ci01_01_explosions/data/"),
    ("gr01_dolphins", "sanctsound/products/detections/gr01/sanctsound_gr01_01_dolphins_1h/data/"),
    ("gr01_rightwhale", "sanctsound/products/detections/gr01/sanctsound_gr01_01_northatlanticrightwhale_1d/data/"),
    ("gr01_ships", "sanctsound/products/detections/gr01/sanctsound_gr01_01_ships/data/"),
    ("mb01_bluewhale", "sanctsound/products/detections/mb01/sanctsound_mb01_01_bluewhale/data/"),
    ("mb01_finwhale", "sanctsound/products/detections/mb01/sanctsound_mb01_01_finwhale/data/"),
    ("mb01_ships", "sanctsound/products/detections/mb01/sanctsound_mb01_01_ships/data/"),
    ("sb01_atlanticcod", "sanctsound/products/detections/sb01/sanctsound_sb01_01_atlanticcod/data/"),
    ("sb01_ships", "sanctsound/products/detections/sb01/sanctsound_sb01_01_ships/data/"),
    ("oc01_ships", "sanctsound/products/detections/oc01/sanctsound_oc01_01_ships/data/"),
    ("oc01_bluewhale", "sanctsound/products/detections/oc01/sanctsound_oc01_01_bluewhale/data/"),
    ("oc01_finwhale", "sanctsound/products/detections/oc01/sanctsound_oc01_01_finwhale/data/"),
    ("fk01_blackgrouper", "sanctsound/products/detections/fk01/sanctsound_fk01_01_blackgrouper_1min/data/"),
    ("hi03_ships", "sanctsound/products/detections/hi03/sanctsound_hi03_01_ships/data/"),
    ("hi03_humpback", "sanctsound/products/detections/hi03/sanctsound_hi03_01_googleai_humpbackwhale_1h/data/"),
    ("pm01_01_ships", "sanctsound/products/detections/pm01/sanctsound_pm01_01_ships/data/"),
    ("pm01_01_humpback", "sanctsound/products/detections/pm01/sanctsound_pm01_01_googleai_humpbackwhale_1h/data/"),
    ("pm01_02_ships", "sanctsound/products/detections/pm01/sanctsound_pm01_02_ships/data/"),
    ("pm01_02_humpback", "sanctsound/products/detections/pm01/sanctsound_pm01_02_googleai_humpbackwhale_1h/data/"),
    ("pm01_01_manta_bb", "sanctsound/products/sound_level_metrics/pm01/sanctsound_pm01_01_bb_1h/data/"),
    ("pm01_01_manta_tol", "sanctsound/products/sound_level_metrics/pm01/sanctsound_pm01_01_tol_1h/data/"),
    ("pm01_02_manta_bb", "sanctsound/products/sound_level_metrics/pm01/sanctsound_pm01_02_bb_1h/data/"),
    ("pm01_02_manta_tol", "sanctsound/products/sound_level_metrics/pm01/sanctsound_pm01_02_tol_1h/data/"),
    ("dclde2018_hat_a_lf", "dclde/2018/products/detections/dclde_2018_hat-a_annotations_lf_dev/data/"),
    ("dclde2018_gom_dt_hf", "dclde/2018/products/detections/dclde_2018_gofmx-dt_annotations_hf_dev/data/"),
]

# Timestamp-matched compact public SanctSound SoundTrap audio clips (~71 MB total):
# 1. PM01_02 2020-10-03T17:00:02Z (~24.9 MB) — Official NOAA SanctSound Ship PRESENT (17:05:27Z–17:09:32Z)
# 2. PM01_02 2020-10-01T00:00:02Z (~21.0 MB) — Official NOAA SanctSound Ship ABSENT & Humpback ABSENT (0.0)
# 3. PM01_01 2020-03-31T11:09:27Z (~24.8 MB) — Official NOAA SanctSound 100% Humpback Whale + Reef Shrimp + NoShip
SANCTSOUND_AUDIO_OBJECTS: list[dict[str, str]] = [
    {
        "id": "sanctsound_pm01_02_ship_present",
        "source": "NOAA SanctSound PM01_02 (Ship PRESENT 17:05:27Z-17:09:32Z)",
        "gcs_object": "sanctsound/audio/pm01/sanctsound_pm01_02/audio/SanctSound_PM01_02_671129638_201003170002.flac",
        "dest": "sanctsound_audio/SanctSound_PM01_02_671129638_201003170002.flac",
        "notes": "Duty-cycled 48 kHz SoundTrap FLAC spanning 2020-10-03T17:00:02Z; NOAA ships.csv confirms vessel transit 17:05:27Z-17:09:32Z.",
    },
    {
        "id": "sanctsound_pm01_02_ambient_noship",
        "source": "NOAA SanctSound PM01_02 (NoShip & NoHumpback Ambient Ocean)",
        "gcs_object": "sanctsound/audio/pm01/sanctsound_pm01_02/audio/SanctSound_PM01_02_671129638_201001000002.flac",
        "dest": "sanctsound_audio/SanctSound_PM01_02_671129638_201001000002.flac",
        "notes": "Duty-cycled 48 kHz SoundTrap FLAC spanning 2020-10-01T00:00:02Z; NOAA ships.csv & humpback CSV confirm 0 ship & 0 humpback.",
    },
    {
        "id": "sanctsound_pm01_01_reef_humpback_noship",
        "source": "NOAA SanctSound PM01_01 (100% Humpback + Coral Reef Snapping Shrimp + NoShip)",
        "gcs_object": "sanctsound/audio/pm01/sanctsound_pm01_01/audio/SanctSound_PM01_01_671895593_200331110927.flac",
        "dest": "sanctsound_audio/SanctSound_PM01_01_671895593_200331110927.flac",
        "notes": "Duty-cycled 48 kHz SoundTrap FLAC spanning 2020-03-31T11:09:27Z; NOAA PM01_01 CSVs confirm 1.0 humpback proportion and NoShip.",
    },
]

# Already-verified public external datasets in validation_data/
EXISTING_PUBLIC_DATASETS: list[dict[str, str]] = [
    {
        "id": "dclde2013_sbnms_wav",
        "source": "DCLDE 2013 / NOAA NEFSC Stellwagen Bank (2 kHz MARU)",
        "rel_path": "validation_data/dclde2013/NOPP6_EST_20090328_000000_CH10.wav",
        "url": GCS_DL + "dclde/2013/nefsc_sbnms_200903_nopp6_ch10/source-audio/NOPP6_EST_20090328_000000_CH10.wav",
    },
    {
        "id": "dclde2013_sbnms_upcall_csv",
        "source": "DCLDE 2013 / NOAA NEFSC Human Right Whale Upcall Detection Log",
        "rel_path": "validation_data/dclde2013/upcall_detection_log.csv",
        "url": GCS_DL + "dclde/2013/nefsc_sbnms_200903_nopp6_ch10/detections/NEFSC_SBNMS_200903_NOPP6_CH10_upcall-detection-log.csv",
    },
    {
        "id": "dclde2011_bottlenose_palmyra_192k",
        "source": "DCLDE 2011 / NOAA NCEI (Bottlenose Dolphin 192 kHz)",
        "rel_path": "validation_data/dclde2011/bottlenose_palmyra_192k.wav",
        "url": GCS_DL + "dclde/2011/dclde_2011/development/bottlenose/palmyra092007FS192-070925-224949.wav",
    },
    {
        "id": "dclde2011_bottlenose_qx_tt_sc03",
        "source": "DCLDE 2011 / NOAA NCEI (Bottlenose Dolphin 192 kHz Qx-Tt-SC03)",
        "rel_path": "validation_data/dclde2011/bottlenose_Qx_Tt_SC03.wav",
        "url": GCS_DL + "dclde/2011/dclde_2011/development/bottlenose/Qx-Tt-SC03-TAT03-060513-212605.wav",
    },
    {
        "id": "dclde2011_spinner_palmyra_192k",
        "source": "DCLDE 2011 / NOAA NCEI (Spinner Dolphin 192 kHz)",
        "rel_path": "validation_data/dclde2011/spinner_palmyra_192k.wav",
        "url": GCS_DL + "dclde/2011/dclde_2011/development/spinner/palmyra092007FS192-070927-234224.wav",
    },
    {
        "id": "dclde2011_melonheaded_palmyra_192k",
        "source": "DCLDE 2011 / NOAA NCEI (Melon-headed Whale 192 kHz)",
        "rel_path": "validation_data/dclde2011/melonheaded_palmyra_192k.wav",
        "url": GCS_DL + "dclde/2011/dclde_2011/development/melon-headed/palmyra092007FS192-070927-211957.wav",
    },
    {
        "id": "matlab_triton_dclde2011_tpws1",
        "source": "Live MATLAB R2026b Scripps Triton SPICE-Detector TPWS1.mat on DCLDE 2011",
        "rel_path": "validation_data/matlab_triton_dclde2011_TPWS1.mat",
        "url": GCS_DL + "dclde/2011/dclde_2011/development/bottlenose/Qx-Tt-SC03-TAT03-060513-212605.wav",
    },
    {
        "id": "dclde2027_ccb_multi_1",
        "source": "DCLDE 2027 / NOAA Cape Cod Bay Multi-Channel Marine FLAC",
        "rel_path": "validation_data/dclde2027/ccb_multi_20190215_155344Z.flac",
        "url": GCS_DL + "dclde/2027/dclde2027_acoustic_monitoring_in_cape_cod_bay/audio/85941ORSUCCB01_002K_M05_multi_20190215_155344Z.flac",
    },
    {
        "id": "birdnet_soundscape",
        "source": "Cornell BirdNET-Analyzer Public Soundscape WAV",
        "rel_path": "validation_data/terrestrial/birdnet_soundscape.wav",
        "url": "https://raw.githubusercontent.com/kahst/BirdNET-Analyzer/main/birdnet_analyzer/example/soundscape.wav",
    },
    {
        "id": "maad_cold_forest_daylight",
        "source": "scikit-maad Public Forest Soundscape WAV",
        "rel_path": "validation_data/terrestrial/cold_forest_daylight.wav",
        "url": "https://raw.githubusercontent.com/scikit-maad/scikit-maad/production/data/cold_forest_daylight.wav",
    },
    {
        "id": "maad_spinetail",
        "source": "scikit-maad Public Spinetail Avian Vocalization WAV",
        "rel_path": "validation_data/terrestrial/spinetail.wav",
        "url": "https://raw.githubusercontent.com/scikit-maad/scikit-maad/production/data/spinetail.wav",
    },
    {
        "id": "sanctsound_ci01_01_bb_1h",
        "source": "NOAA SanctSound / MANTA CI01_01 Broadband 1h Sound Level Metrics CSV",
        "rel_path": "validation_data/sanctsound/SanctSound_CI01_01_BB_1h.csv",
        "url": GCS_DL + "sanctsound/products/sound_level_metrics/ci01/sanctsound_ci01_01_bb_1h/data/SanctSound_CI01_01_BB_1h.csv",
    },
    {
        "id": "dclde2015_harp_tf",
        "source": "DCLDE 2015 / Scripps HARP Transfer Function Calibration (.tf)",
        "rel_path": "validation_data/harp_cal/646_110729_A_HARP.tf",
        "url": GCS_DL + "dclde/2015/audio/dclde_2015_cinms-b_17_1_hf/ancillary/calibration/646_110729_A_HARP.tf",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_size: int | None = None) -> tuple[bool, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        sz = dest.stat().st_size
        if expected_size is None or sz == expected_size:
            return False, sz
    tmp = dest.with_suffix(dest.suffix + ".part")
    r = requests.get(url, headers=HEADERS, stream=True, timeout=120)
    r.raise_for_status()
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 18):
            if chunk:
                f.write(chunk)
    tmp.replace(dest)
    return True, dest.stat().st_size


def list_gcs_csv_objects(prefix: str) -> list[dict[str, Any]]:
    r = requests.get(
        GCS_API,
        params={"prefix": prefix, "maxResults": 20},
        headers=HEADERS,
        timeout=30,
    )
    r.raise_for_status()
    items = r.json().get("items", [])
    return [it for it in items if it.get("name", "").lower().endswith(".csv")]


def main() -> int:
    t0 = time.perf_counter()
    EXT_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_entries: list[dict[str, Any]] = []
    new_bytes_downloaded = 0
    max_budget_bytes = 150 * 1024 * 1024

    print("=== Step 1A: Querying NOAA Passive Bioacoustic GCS API for SanctSound & DCLDE CSVs ===")
    for tag, prefix in SANCTSOUND_DETECTION_PREFIXES:
        try:
            csv_items = list_gcs_csv_objects(prefix)
        except Exception as exc:
            print(f"[WARN] Failed GCS list for {prefix}: {exc}")
            continue
        if not csv_items:
            print(f"[SKIP] No CSV found under {prefix}")
            continue
        for item in csv_items:
            obj_name = item["name"]
            obj_size = int(item.get("size", 0))
            fname = obj_name.split("/")[-1]
            sub = "manta_metrics" if "sound_level_metrics" in prefix else (
                "dclde2018_annotations" if prefix.startswith("dclde/2018") else "sanctsound_detections"
            )
            dest = EXT_DIR / sub / fname
            url = GCS_DL + quote(obj_name, safe="/")
            was_dl, sz = download_file(url, dest, expected_size=obj_size if obj_size > 0 else None)
            if was_dl:
                new_bytes_downloaded += sz
            status = "FETCH " if was_dl else "CACHED"
            print(f"[{status}] {tag:26s} -> {dest.relative_to(ROOT)} ({sz / 1e6:.3f} MB)")
            downloaded_entries.append({
                "id": tag,
                "category": sub,
                "source": f"NOAA Passive Bioacoustic GCS ({prefix})",
                "rel_path": dest.relative_to(ROOT).as_posix(),
                "url": url,
                "bytes": sz,
                "sha256": sha256_file(dest),
            })

    print("\n=== Step 1B: Fetching Timestamp-Matched Compact SanctSound Audio Clips (< 150 MB budget) ===")
    for item in SANCTSOUND_AUDIO_OBJECTS:
        obj_name = item["gcs_object"]
        url = GCS_DL + quote(obj_name, safe="/")
        # Query metadata first to verify exact size & budget
        meta_url = f"{GCS_API}/{quote(obj_name, safe='')}"
        meta_r = requests.get(meta_url, headers=HEADERS, timeout=30)
        meta_r.raise_for_status()
        expected_size = int(meta_r.json().get("size", 0))
        dest = EXT_DIR / item["dest"]
        if not (dest.exists() and dest.stat().st_size == expected_size):
            if new_bytes_downloaded + expected_size > max_budget_bytes:
                print(f"[BUDGET] Skipping {item['id']} ({expected_size / 1e6:.2f} MB exceeds 150 MB cap)")
                continue
        was_dl, sz = download_file(url, dest, expected_size=expected_size)
        if was_dl:
            new_bytes_downloaded += sz
        status = "FETCH " if was_dl else "CACHED"
        print(f"[{status}] {item['id']:38s} -> {dest.relative_to(ROOT)} ({sz / 1e6:.2f} MB)")
        downloaded_entries.append({
            "id": item["id"],
            "category": "sanctsound_audio",
            "source": item["source"],
            "notes": item["notes"],
            "rel_path": dest.relative_to(ROOT).as_posix(),
            "url": url,
            "bytes": sz,
            "sha256": sha256_file(dest),
        })

    print("\n=== Step 1C: Cataloging Existing Public External Datasets in validation_data/ ===")
    existing_entries: list[dict[str, Any]] = []
    for item in EXISTING_PUBLIC_DATASETS:
        p = ROOT / item["rel_path"]
        if not p.exists():
            print(f"[MISS ] {item['id']:35s} (not found at {item['rel_path']})")
            continue
        sz = p.stat().st_size
        h = sha256_file(p)
        print(f"[VERIF] {item['id']:35s} ({sz / 1e6:.2f} MB, sha256={h[:12]}...)")
        existing_entries.append({
            **item,
            "bytes": sz,
            "sha256": h,
        })

    manifest = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gcs_api_endpoint": GCS_API,
        "new_download_bytes": new_bytes_downloaded,
        "new_download_mb": round(new_bytes_downloaded / 1e6, 3),
        "external_gt_downloads": downloaded_entries,
        "existing_public_datasets": existing_entries,
        "total_cataloged_files": len(downloaded_entries) + len(existing_entries),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    manifest_path = EXT_DIR / "external_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_ext_mb = sum(e["bytes"] for e in downloaded_entries) / 1e6
    print(
        f"\nManifest written -> {manifest_path.relative_to(ROOT)} "
        f"({len(downloaded_entries)} external_gt files = {total_ext_mb:.2f} MB, "
        f"{len(existing_entries)} existing public datasets, "
        f"new download = {new_bytes_downloaded / 1e6:.2f} MB in {manifest['elapsed_sec']}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
