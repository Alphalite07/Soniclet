use crate::error::{StoreError, StoreResult};
use crate::model::SelectionRecord;
use chrono::{DateTime, Duration, Utc};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Map common marine mammal / reef / anthropogenic labels to official ITIS Taxonomic Serial Numbers (TSN)
/// (PAMGuard v2.02.19 ITIS Species Code -> NOAA/SDSU Tethys Schema parity).
pub fn lookup_itis_tsn(label: &str) -> (u32, &'static str) {
    let l = label.to_ascii_lowercase();
    if l.contains("blue") || l.contains("bcall") {
        (180528, "Balaenoptera musculus")
    } else if l.contains("finless") || l.contains("neophocaena") {
        (180477, "Neophocaena phocaenoides")
    } else if l.contains("fin") {
        (180527, "Balaenoptera physalus")
    } else if l.contains("humpback") && l.contains("dolphin") || l.contains("sousa") {
        (180421, "Sousa plumbea")
    } else if l.contains("humpback") || l.contains("megaptera") {
        (180530, "Megaptera novaeangliae")
    } else if l.contains("minke") || l.contains("acutorostrata") {
        (180524, "Balaenoptera acutorostrata")
    } else if l.contains("right") || l.contains("eubalaena") {
        (180537, "Eubalaena glacialis")
    } else if l.contains("sperm") || l.contains("physeter") {
        (180488, "Physeter macrocephalus")
    } else if l.contains("blainville") || l.contains("mesoplodon") {
        (180509, "Mesoplodon densirostris")
    } else if l.contains("cuvier")
        || l.contains("beaked")
        || l.contains("ziphius")
        || l.contains("cavirostris")
    {
        (180498, "Ziphius cavirostris")
    } else if l.contains("porpoise") || l.contains("nbhf") || l.contains("phocoena") {
        (180473, "Phocoena phocoena")
    } else if l.contains("orca") || l.contains("killer") || l.contains("orcinus") {
        (180469, "Orcinus orca")
    } else if l.contains("aduncus") {
        (612594, "Tursiops aduncus")
    } else if l.contains("tursiops") || l.contains("bottlenose") {
        (180426, "Tursiops truncatus")
    } else if l.contains("dolphin") || l.contains("delphin") || l.contains("whistle") {
        (180415, "Delphinidae")
    } else if l.contains("shrimp") || l.contains("alpheidae") || l.contains("snap") {
        (96649, "Alpheidae")
    } else if l.contains("fish") || l.contains("sciaen") || l.contains("chorus") {
        (169237, "Sciaenidae")
    } else if l.contains("ship") || l.contains("vessel") {
        (999001, "Anthropogenic: Vessel")
    } else if l.contains("airgun") || l.contains("seismic") {
        (999002, "Anthropogenic: Airgun")
    } else {
        (180403, "Cetacea / Unspecified")
    }
}

/// Default Tethys per-file detection cap matching PAMGuard v2.02.19 Tethys XML auto-chunking (`100,000`).
pub const DEFAULT_TETHYS_CHUNK_LIMIT: usize = 100_000;

/// Export selections to NOAA/SDSU Tethys Detection XML, automatically splitting into numbered
/// multi-part files (`_part001.xml`, `_part002.xml`, ...) whenever `records.len() > max_per_file`.
pub fn export_tethys_xml_chunked(
    records: &[SelectionRecord],
    deployment_id: &str,
    anchor_utc: Option<DateTime<Utc>>,
    base_path: &Path,
    max_per_file: usize,
) -> StoreResult<Vec<PathBuf>> {
    let limit = max_per_file.max(1);
    if records.len() <= limit {
        export_tethys_xml(records, deployment_id, anchor_utc, base_path)?;
        return Ok(vec![base_path.to_path_buf()]);
    }

    let stem = base_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("tethys_detections");
    let ext = base_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("xml");
    let parent = base_path.parent().unwrap_or_else(|| Path::new("."));

    let mut written = Vec::new();
    for (part_idx, chunk) in records.chunks(limit).enumerate() {
        let part_num = part_idx + 1;
        let part_path = parent.join(format!("{stem}_part{part_num:03}.{ext}"));
        let part_deploy_id = format!("{deployment_id}_part{part_num:03}");
        export_tethys_xml(chunk, &part_deploy_id, anchor_utc, &part_path)?;
        written.push(part_path);
    }
    Ok(written)
}

/// Export selections to NOAA/SDSU Tethys Detection XML (`tethys.sdsu.edu` standard).
pub fn export_tethys_xml(
    records: &[SelectionRecord],
    deployment_id: &str,
    anchor_utc: Option<DateTime<Utc>>,
    path: &Path,
) -> StoreResult<()> {
    let f = File::create(path).map_err(|source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut w = BufWriter::new(f);
    let base_utc = anchor_utc.unwrap_or_else(Utc::now);

    let io_err = |source| StoreError::Io {
        path: path.to_path_buf(),
        source,
    };

    writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#).map_err(io_err)?;
    writeln!(
        w,
        r#"<ty:Detections xmlns:ty="http://tethys.sdsu.edu/schema/1.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">"#
    )
    .map_err(io_err)?;
    writeln!(w, "  <Id>{}</Id>", xml_esc(deployment_id)).map_err(io_err)?;
    writeln!(w, "  <Algorithm>").map_err(io_err)?;
    writeln!(w, "    <Software>Soniclet</Software>").map_err(io_err)?;
    writeln!(w, "    <Version>1.0.0</Version>").map_err(io_err)?;
    writeln!(
        w,
        "    <Reference>https://doi.org/10.5281/zenodo.25562296</Reference>"
    )
    .map_err(io_err)?;
    writeln!(w, "  </Algorithm>").map_err(io_err)?;
    writeln!(w, "  <OnEffort>").map_err(io_err)?;

    for r in records {
        let (tsn, sci) = lookup_itis_tsn(&r.label);
        let t_start =
            base_utc + Duration::microseconds((r.begin_time_sec * 1_000_000.0).round() as i64);
        let t_end =
            base_utc + Duration::microseconds((r.end_time_sec * 1_000_000.0).round() as i64);
        writeln!(w, "    <Detection>").map_err(io_err)?;
        writeln!(w, "      <Start>{}</Start>", t_start.to_rfc3339()).map_err(io_err)?;
        writeln!(w, "      <End>{}</End>", t_end.to_rfc3339()).map_err(io_err)?;
        writeln!(w, "      <Channel>{}</Channel>", r.channel).map_err(io_err)?;
        writeln!(
            w,
            "      <SpeciesId Group=\"{}\">{}</SpeciesId>",
            xml_esc(sci),
            tsn
        )
        .map_err(io_err)?;
        writeln!(w, "      <Call>{}</Call>", xml_esc(&r.label)).map_err(io_err)?;
        writeln!(w, "      <Parameters>").map_err(io_err)?;
        writeln!(w, "        <LowFreqHz>{:.2}</LowFreqHz>", r.low_freq_hz).map_err(io_err)?;
        writeln!(w, "        <HighFreqHz>{:.2}</HighFreqHz>", r.high_freq_hz).map_err(io_err)?;
        writeln!(w, "        <Confidence>{:.4}</Confidence>", r.confidence).map_err(io_err)?;
        writeln!(
            w,
            "        <Detector>{}</Detector>",
            xml_esc(&r.detector_source)
        )
        .map_err(io_err)?;
        writeln!(
            w,
            "        <ReviewStatus>{}</ReviewStatus>",
            r.review_status.as_str()
        )
        .map_err(io_err)?;
        writeln!(w, "      </Parameters>").map_err(io_err)?;
        writeln!(w, "    </Detection>").map_err(io_err)?;
    }

    writeln!(w, "  </OnEffort>").map_err(io_err)?;
    writeln!(w, "</ty:Detections>").map_err(io_err)?;
    Ok(())
}

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use soniclet_detect::DetectionEvent;

    #[test]
    fn tethys_expanded_itis_and_multipart_chunking_work() {
        assert_eq!(lookup_itis_tsn("Sousa plumbea").0, 180421);
        assert_eq!(lookup_itis_tsn("Tursiops truncatus").0, 180426);
        assert_eq!(lookup_itis_tsn("Tursiops aduncus").0, 612594);
        assert_eq!(lookup_itis_tsn("Neophocaena finless porpoise").0, 180477);
        assert_eq!(lookup_itis_tsn("Mesoplodon densirostris").0, 180509);
        assert_eq!(lookup_itis_tsn("Alpheidae shrimp").0, 96649);
        assert_eq!(lookup_itis_tsn("Sciaenidae fish chorus").0, 169237);

        let recs: Vec<SelectionRecord> = (0..12)
            .map(|i| {
                let ev = DetectionEvent {
                    start_sec: i as f64,
                    end_sec: i as f64 + 0.5,
                    low_freq_hz: 2000.0,
                    high_freq_hz: 12000.0,
                    peak_freq_hz: Some(6000.0),
                    snr_db: 12.0,
                    confidence: 0.9,
                    label: "Sousa_plumbea".into(),
                    detector: "ROCCA".into(),
                    notes: String::new(),
                };
                SelectionRecord::from_detection("D1", "test.wav", 1, &ev)
            })
            .collect();

        let dir = std::env::temp_dir().join("soniclet_tethys_chunk_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = dir.join("deploy.xml");
        let parts = export_tethys_xml_chunked(&recs, "ARABIAN_01", None, &base, 5).unwrap();
        assert_eq!(
            parts.len(),
            3,
            "12 records with limit=5 must yield 3 XML parts"
        );
        for p in &parts {
            let txt = std::fs::read_to_string(p).unwrap();
            assert!(txt.contains("<ty:Detections"));
            assert!(txt.contains("180421"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lookup_itis_tsn_matches_scientific_binomials() {
        assert_eq!(lookup_itis_tsn("Ziphius cavirostris").0, 180498);
        assert_eq!(lookup_itis_tsn("Tursiops truncatus").0, 180426);
        assert_eq!(lookup_itis_tsn("Physeter macrocephalus").0, 180488);
        assert_eq!(lookup_itis_tsn("Eubalaena glacialis").0, 180537);
        assert_eq!(lookup_itis_tsn("Megaptera novaeangliae").0, 180530);
    }
}
