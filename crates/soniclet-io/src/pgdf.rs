//! Direct PAMGuard Binary (`.pgdf`) Importer.
//!
//! Pure-Rust big-endian parser implementing the exact PAMGuard binary file format
//! (`BinaryHeader.java`, `BinaryInputStream.java`, `DataUnitBaseData.java`,
//! `WhistleBinaryDataSource.java`, `ClickBinaryDataSource.java`) across `fileFormat 1..=6`.
//!
//! All length prefixes and stream bounds are strictly checked before slicing or allocation so
//! corrupt, truncated, or adversarial `.pgdf` files never panic or OOM.

use serde::{Deserialize, Serialize};
use soniclet_core::{SonicError, SonicResult};
use std::path::Path;

pub const PGDF_MAGIC: &[u8; 12] = b"PAMGUARDDATA";

// PAMGuard BinaryTypes constants
pub const FILE_HEADER: i32 = -1;
pub const FILE_FOOTER: i32 = -2;
pub const MODULE_HEADER: i32 = -3;
pub const MODULE_FOOTER: i32 = -4;
pub const DATAGRAM: i32 = -5;
pub const BACKGROUND_DATA: i32 = -6;

// PAMGuard data object type IDs
pub const CLICK_DETECTOR_CLICK: i32 = 1000;
pub const WHISTLE_MOAN_DETECTION: i32 = 2000;
pub const CLICK_TRAIN_DETECTION: i32 = 3000;
pub const GPL_DETECTION: i32 = 4000;
pub const DL_CLASSIFICATION_DETECTION: i32 = 5000;

// DataUnitBaseData s1Contents flags
pub const S1_TIMEMILLISECONDS: u16 = 0x0001;
pub const S1_TIMENANOSECONDS: u16 = 0x0002;
pub const S1_CHANNELMAP: u16 = 0x0004;
pub const S1_UID: u16 = 0x0008;
pub const S1_STARTSAMPLE: u16 = 0x0010;
pub const S1_SAMPLEDURATION: u16 = 0x0020;
pub const S1_FREQUENCYLIMITS: u16 = 0x0040;
pub const S1_MILLISDURATION: u16 = 0x0080;
pub const S1_TIMEDELAYSSECONDS: u16 = 0x0100;
pub const S1_HASBINARYANNOTATIONS: u16 = 0x0200;
pub const S1_HASSEQUENCEMAP: u16 = 0x0400;
pub const S1_HASNOISE: u16 = 0x0800;
pub const S1_HASSIGNAL: u16 = 0x1000;
pub const S1_HASSIGNALEXCESS: u16 = 0x2000;
pub const S1_SEARCHS2: u16 = 0x8000;

/// Parsed PAMGuard `.pgdf` file header (`BinaryHeader.java`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PgdfHeader {
    pub header_format: i32,
    pub pamguard_version: String,
    pub pamguard_branch: String,
    pub data_date_ms: i64,
    pub analysis_date_ms: i64,
    pub file_start_sample: i64,
    pub module_type: String,
    pub module_name: String,
    pub stream_name: String,
}

/// Parsed PAMGuard `DataUnitBaseData` record.
#[derive(Debug, Clone, Default)]
struct BaseData {
    s1_contents: u16,
    time_millis: i64,
    _time_nanos: Option<i64>,
    channel_map: u32,
    uid: i64,
    start_sample: Option<i64>,
    sample_duration: Option<i64>,
    frequency_limits: Option<(f64, f64)>,
    millis_duration: Option<f64>,
    time_delays_sec: Vec<f64>,
    sequence_map: Option<u32>,
    _noise_db: Option<f32>,
    signal_db: Option<f32>,
    signal_excess_db: Option<f32>,
}

/// Single acoustic detection imported from a PAMGuard `.pgdf` binary file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PgdfDetection {
    pub uid: i64,
    pub object_type: i32,
    pub time_millis: i64,
    pub start_sec: f64,
    pub end_sec: f64,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub peak_freq_hz: Option<f64>,
    pub amplitude_db: f64,
    pub channel_map: u32,
    pub detector: String,
    pub label: String,
    pub click_type: Option<i16>,
    pub angles_deg: Vec<f64>,
    /// Whistle & Moan `(slice_number, peak_bin)` contour trace when present.
    pub contour_bins: Vec<(i32, i16)>,
    pub notes: String,
}

/// Complete result of parsing a PAMGuard `.pgdf` binary file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PgdfFileResult {
    pub header: PgdfHeader,
    pub module_version: i32,
    pub sample_rate_used: u32,
    pub detections: Vec<PgdfDetection>,
    pub skipped_records: usize,
    pub has_file_footer: bool,
}

/// Bounds-checked big-endian byte reader (never panics).
struct BeReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BeReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.remaining() {
            return None;
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Some(s)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        if n > self.remaining() {
            return None;
        }
        self.pos += n;
        Some(())
    }

    fn read_u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn read_i8(&mut self) -> Option<i8> {
        self.read_u8().map(|v| v as i8)
    }

    fn read_u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Option<i16> {
        self.read_u16().map(|v| v as i16)
    }

    fn read_i32(&mut self) -> Option<i32> {
        let b = self.take(4)?;
        Some(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i64(&mut self) -> Option<i64> {
        let b = self.take(8)?;
        Some(i64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Option<f32> {
        let b = self.take(4)?;
        Some(f32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_java_utf(&mut self) -> Option<String> {
        let len = self.read_u16()? as usize;
        let bytes = self.take(len)?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn pgdf_err(msg: impl Into<String>) -> SonicError {
    SonicError::UnsupportedFormat {
        path: std::path::PathBuf::from("memory.pgdf"),
        detail: format!("PAMGuard .pgdf parse error: {}", msg.into()),
    }
}

fn read_header(r: &mut BeReader<'_>) -> SonicResult<PgdfHeader> {
    let head_len = r
        .read_i32()
        .ok_or_else(|| pgdf_err("truncated file before header length"))?;
    let head_id = r
        .read_i32()
        .ok_or_else(|| pgdf_err("truncated file before header ID"))?;
    if head_id != FILE_HEADER {
        return Err(pgdf_err(format!(
            "expected FILE_HEADER ({FILE_HEADER}), got {head_id}"
        )));
    }
    if head_len <= 0 {
        return Err(pgdf_err(format!("invalid header length {head_len}")));
    }

    let header_format = r
        .read_i32()
        .ok_or_else(|| pgdf_err("truncated header format"))?;
    if !(1..=6).contains(&header_format) {
        return Err(pgdf_err(format!(
            "unsupported PAMGuard headerFormat {header_format} (expected 1..=6)"
        )));
    }

    let magic = r
        .take(12)
        .ok_or_else(|| pgdf_err("truncated before PAMGUARDDATA magic"))?;
    if magic != PGDF_MAGIC {
        return Err(pgdf_err(format!(
            "invalid magic bytes (expected PAMGUARDDATA, got {:?})",
            String::from_utf8_lossy(magic)
        )));
    }

    let pamguard_version = r
        .read_java_utf()
        .ok_or_else(|| pgdf_err("truncated pamguardVersion"))?;
    let pamguard_branch = r
        .read_java_utf()
        .ok_or_else(|| pgdf_err("truncated pamguardBranch"))?;
    let data_date_ms = r.read_i64().ok_or_else(|| pgdf_err("truncated dataDate"))?;
    let analysis_date_ms = r
        .read_i64()
        .ok_or_else(|| pgdf_err("truncated analysisDate"))?;
    let file_start_sample = r
        .read_i64()
        .ok_or_else(|| pgdf_err("truncated fileStartSample"))?;
    let module_type = r
        .read_java_utf()
        .ok_or_else(|| pgdf_err("truncated moduleType"))?;
    let module_name = r
        .read_java_utf()
        .ok_or_else(|| pgdf_err("truncated moduleName"))?;
    let stream_name = r
        .read_java_utf()
        .ok_or_else(|| pgdf_err("truncated streamName"))?;

    let extra_info_len = r
        .read_i32()
        .ok_or_else(|| pgdf_err("truncated extraInfoLen"))?;
    if extra_info_len < 0 {
        return Err(pgdf_err(format!("negative extraInfoLen {extra_info_len}")));
    }
    r.skip(extra_info_len as usize)
        .ok_or_else(|| pgdf_err("truncated extraInfo bytes"))?;

    Ok(PgdfHeader {
        header_format,
        pamguard_version,
        pamguard_branch,
        data_date_ms,
        analysis_date_ms,
        file_start_sample,
        module_type,
        module_name,
        stream_name,
    })
}

fn read_base_data(r: &mut BeReader<'_>, file_format: i32) -> Option<BaseData> {
    let mut bd = BaseData {
        time_millis: r.read_i64()?,
        ..BaseData::default()
    };

    if file_format == 2 {
        bd._time_nanos = Some(r.read_i64()?);
        bd.channel_map = r.read_i32()? as u32;
    }

    if file_format >= 3 {
        let s1 = r.read_u16()?;
        bd.s1_contents = s1;
        if (s1 & S1_SEARCHS2) != 0 {
            let _s2 = r.read_u16()?;
        }
        if (s1 & S1_TIMENANOSECONDS) != 0 {
            bd._time_nanos = Some(r.read_i64()?);
        }
        if (s1 & S1_CHANNELMAP) != 0 {
            bd.channel_map = r.read_i32()? as u32;
        }
        if (s1 & S1_UID) != 0 {
            bd.uid = r.read_i64()?;
        }
        if (s1 & S1_STARTSAMPLE) != 0 {
            bd.start_sample = Some(r.read_i64()?);
        }
        if (s1 & S1_SAMPLEDURATION) != 0 {
            bd.sample_duration = Some(r.read_i32()? as i64);
        }
        if file_format >= 4 {
            if (s1 & S1_FREQUENCYLIMITS) != 0 {
                let f0 = r.read_f32()? as f64;
                let f1 = r.read_f32()? as f64;
                if f0.is_finite() && f1.is_finite() {
                    bd.frequency_limits = Some((f0.min(f1), f0.max(f1)));
                }
            }
            if (s1 & S1_MILLISDURATION) != 0 {
                let md = r.read_f32()? as f64;
                if md.is_finite() && md >= 0.0 {
                    bd.millis_duration = Some(md);
                }
            }
            if (s1 & S1_TIMEDELAYSSECONDS) != 0 {
                let n_delays = r.read_i16()?;
                if n_delays < 0 {
                    return None;
                }
                let n_d = n_delays as usize;
                if n_d.saturating_mul(4) > r.remaining() {
                    return None;
                }
                let mut delays = Vec::with_capacity(n_d);
                for _ in 0..n_d {
                    let d = r.read_f32()? as f64;
                    delays.push(if d.is_finite() { d } else { 0.0 });
                }
                bd.time_delays_sec = delays;
            }
        }
        if file_format >= 6 && (s1 & S1_HASSEQUENCEMAP) != 0 {
            bd.sequence_map = Some(r.read_i32()? as u32);
        }
        if (s1 & S1_HASNOISE) != 0 {
            bd._noise_db = Some(r.read_f32()?);
        }
        if (s1 & S1_HASSIGNAL) != 0 {
            bd.signal_db = Some(r.read_f32()?);
        }
        if (s1 & S1_HASSIGNALEXCESS) != 0 {
            bd.signal_excess_db = Some(r.read_f32()?);
        }
    }

    Some(bd)
}

fn resolve_start_sec(header: &PgdfHeader, base: &BaseData, fallback_sr: f64) -> f64 {
    if let Some(s) = base.start_sample {
        let rel = s.saturating_sub(header.file_start_sample);
        if rel >= 0 && fallback_sr > 0.0 {
            return rel as f64 / fallback_sr;
        }
    }
    ((base.time_millis.saturating_sub(header.data_date_ms)) as f64 / 1000.0).max(0.0)
}

fn parse_whistle_payload(
    payload: &[u8],
    header: &PgdfHeader,
    base: &BaseData,
    module_version: i32,
    fallback_sr: f64,
    object_type: i32,
) -> Option<PgdfDetection> {
    let mut pr = BeReader::new(payload);
    let mut start_sample = base.start_sample;
    let mut channel_map = base.sequence_map.unwrap_or(base.channel_map);

    if header.header_format <= 3 {
        start_sample = Some(pr.read_i64()?);
        channel_map = pr.read_i32()? as u32;
    }

    let n_slices = pr.read_i16()?;
    if n_slices < 0 {
        return None;
    }
    let n_slices = n_slices as usize;

    let mut amp_db = base.signal_db.map(|v| v as f64).unwrap_or(0.0);
    if module_version >= 1 {
        amp_db = (pr.read_i16()? as f64) / 100.0;
    }

    if header.header_format < 4 {
        let n_delays = pr.read_u8()? as usize;
        if module_version < 2 {
            pr.skip(n_delays.checked_mul(2)?)?;
        } else if module_version == 2 {
            pr.skip(n_delays.checked_mul(4)?)?;
        }
    }

    // Bound pre-allocation by remaining bytes (each slice takes at least 5 bytes: i32 + i8)
    if n_slices.saturating_mul(5) > pr.remaining() {
        return None;
    }

    let mut contour_bins: Vec<(i32, i16)> = Vec::with_capacity(n_slices);
    let mut min_bin = i16::MAX;
    let mut max_bin = i16::MIN;
    let mut first_slice_num: Option<i32> = None;
    let mut last_slice_num: i32 = 0;

    for _ in 0..n_slices {
        let slice_num = pr.read_i32()?;
        let n_peaks = pr.read_i8()?;
        if n_peaks < 0 {
            return None;
        }
        let n_peaks = n_peaks as usize;
        if n_peaks.saturating_mul(8) > pr.remaining() {
            return None;
        }
        if first_slice_num.is_none() {
            first_slice_num = Some(slice_num);
        }
        last_slice_num = slice_num;
        let mut slice_peak_bin: Option<i16> = None;
        for p_idx in 0..n_peaks {
            let b_start = pr.read_i16()?;
            let b_peak = pr.read_i16()?;
            let b_end = pr.read_i16()?;
            let _reserved = pr.read_i16()?;
            min_bin = min_bin.min(b_start.min(b_peak));
            max_bin = max_bin.max(b_end.max(b_peak));
            if p_idx == 0 {
                slice_peak_bin = Some(b_peak);
            }
        }
        if let Some(pk) = slice_peak_bin {
            contour_bins.push((slice_num, pk));
        }
    }

    let start_sec = if let Some(s) = start_sample {
        let rel = s.saturating_sub(header.file_start_sample);
        if rel >= 0 && fallback_sr > 0.0 {
            rel as f64 / fallback_sr
        } else {
            resolve_start_sec(header, base, fallback_sr)
        }
    } else {
        resolve_start_sec(header, base, fallback_sr)
    };

    let dur_sec = if let Some(ms) = base.millis_duration {
        (ms / 1000.0).max(0.005)
    } else if let Some(sd) = base.sample_duration {
        (sd.max(1) as f64 / fallback_sr.max(1.0)).max(0.005)
    } else if let Some(fs) = first_slice_num {
        let span_slices = (last_slice_num.saturating_sub(fs) + 1).max(1) as f64;
        // Nominal PAMGuard default 512-sample FFT hop when duration not stored in base data
        (span_slices * 512.0 / fallback_sr.max(1.0)).max(0.01)
    } else {
        0.05
    };

    let (low_freq_hz, high_freq_hz) = if let Some((lo, hi)) = base.frequency_limits {
        if hi > lo && hi > 0.0 {
            (lo.max(0.0), hi)
        } else {
            estimate_freq_from_bins(min_bin, max_bin, fallback_sr)
        }
    } else {
        estimate_freq_from_bins(min_bin, max_bin, fallback_sr)
    };

    let peak_freq_hz = if !contour_bins.is_empty() && high_freq_hz > low_freq_hz {
        Some(0.5 * (low_freq_hz + high_freq_hz))
    } else {
        None
    };

    Some(PgdfDetection {
        uid: base.uid,
        object_type,
        time_millis: base.time_millis,
        start_sec,
        end_sec: start_sec + dur_sec,
        low_freq_hz,
        high_freq_hz,
        peak_freq_hz,
        amplitude_db: if amp_db.is_finite() { amp_db } else { 0.0 },
        channel_map,
        detector: "PAMGuard_WhistleMoan".into(),
        label: "Whistle_Moan".into(),
        click_type: None,
        angles_deg: Vec::new(),
        contour_bins,
        notes: format!(
            "PGDF Whistle UID {} | {} slices | {:.1} dB | module '{}'",
            base.uid, n_slices, amp_db, header.module_name
        ),
    })
}

fn estimate_freq_from_bins(min_bin: i16, max_bin: i16, sr: f64) -> (f64, f64) {
    if min_bin <= max_bin && min_bin >= 0 {
        let df = sr / 1024.0;
        let lo = (min_bin as f64 * df).clamp(0.0, sr * 0.5);
        let hi = ((max_bin as f64 + 1.0) * df).clamp(lo + 1.0, sr * 0.5);
        (lo, hi)
    } else {
        (0.0, (sr * 0.5).max(1.0))
    }
}

fn parse_click_payload(
    payload: &[u8],
    header: &PgdfHeader,
    base: &BaseData,
    module_version: i32,
    fallback_sr: f64,
    object_type: i32,
) -> Option<PgdfDetection> {
    let mut pr = BeReader::new(payload);
    let mut start_sample = base.start_sample;
    let mut channel_map = base.channel_map;

    if module_version < 4 {
        start_sample = Some(pr.read_i64()?);
        channel_map = pr.read_i32()? as u32;
    }

    let _trigger_list = pr.read_i32()?;
    let click_type = pr.read_i16()?;
    let click_flags = if module_version >= 2 {
        pr.read_i32()?
    } else {
        0
    };

    if module_version < 4 {
        let n_delays = pr.read_i16()?;
        if n_delays < 0 {
            return None;
        }
        pr.skip((n_delays as usize).checked_mul(4)?)?;
    }

    let n_angles = pr.read_i16()?;
    if n_angles < 0 {
        return None;
    }
    let n_ang = n_angles as usize;
    if n_ang.saturating_mul(4) > pr.remaining() {
        return None;
    }
    let mut angles_deg = Vec::with_capacity(n_ang);
    for _ in 0..n_ang {
        let rad = pr.read_f32()? as f64;
        if rad.is_finite() {
            angles_deg.push(rad.to_degrees());
        }
    }

    if module_version >= 3 {
        let n_angle_errors = pr.read_i16()?;
        if n_angle_errors < 0 {
            return None;
        }
        pr.skip((n_angle_errors as usize).checked_mul(4)?)?;
    }

    let duration_samples = if module_version < 4 {
        pr.read_u16()? as i64
    } else {
        base.sample_duration.unwrap_or(64)
    };

    let wave_max = pr.read_f32()? as f64;
    let amplitude_db = if let Some(sig_db) = base.signal_db {
        if sig_db.is_finite() {
            sig_db as f64
        } else {
            20.0 * wave_max.abs().max(1e-12).log10()
        }
    } else if wave_max.is_finite() && wave_max.abs() > 0.0 {
        20.0 * wave_max.abs().max(1e-12).log10()
    } else {
        -120.0
    };

    let start_sec = if let Some(s) = start_sample {
        let rel = s.saturating_sub(header.file_start_sample);
        if rel >= 0 && fallback_sr > 0.0 {
            rel as f64 / fallback_sr
        } else {
            resolve_start_sec(header, base, fallback_sr)
        }
    } else {
        resolve_start_sec(header, base, fallback_sr)
    };

    let dur_sec = if let Some(ms) = base.millis_duration {
        (ms / 1000.0).max(0.0005)
    } else {
        (duration_samples.max(1) as f64 / fallback_sr.max(1.0)).max(0.0005)
    };

    let (low_freq_hz, high_freq_hz) = base
        .frequency_limits
        .filter(|&(lo, hi)| hi > lo && hi > 0.0)
        .unwrap_or((1000.0, (fallback_sr * 0.48).max(2000.0)));

    let label = if click_type > 0 {
        format!("Click_Type{click_type}")
    } else {
        "Click".into()
    };

    let ang_note = if let Some(&a0) = angles_deg.first() {
        format!(" | bearing {:.1} deg", a0)
    } else {
        String::new()
    };

    Some(PgdfDetection {
        uid: base.uid,
        object_type,
        time_millis: base.time_millis,
        start_sec,
        end_sec: start_sec + dur_sec,
        low_freq_hz,
        high_freq_hz,
        peak_freq_hz: Some(0.5 * (low_freq_hz + high_freq_hz)),
        amplitude_db: if amplitude_db.is_finite() {
            amplitude_db
        } else {
            -120.0
        },
        channel_map,
        detector: "PAMGuard_Click".into(),
        label,
        click_type: Some(click_type),
        angles_deg,
        contour_bins: Vec::new(),
        notes: format!(
            "PGDF Click UID {} | type {} flags 0x{:X} | dur {} samps | {:.1} dB{}",
            base.uid, click_type, click_flags, duration_samples, amplitude_db, ang_note
        ),
    })
}

/// Parse PAMGuard `.pgdf` binary bytes in memory (Desktop, WASM, and CLI).
pub fn parse_pgdf_bytes(bytes: &[u8], fallback_sr: Option<u32>) -> SonicResult<PgdfFileResult> {
    let mut r = BeReader::new(bytes);
    let header = read_header(&mut r)?;
    let sr_u32 = fallback_sr.unwrap_or(96_000).max(1);
    let sr_f64 = sr_u32 as f64;

    let mut module_version: i32 = 2;
    let mut detections: Vec<PgdfDetection> = Vec::new();
    let mut skipped_records = 0usize;
    let mut has_file_footer = false;

    let mod_lc = format!(
        "{} {} {}",
        header.module_type, header.module_name, header.stream_name
    )
    .to_ascii_lowercase();
    let module_is_whistle = mod_lc.contains("whistle") || mod_lc.contains("moan");
    let module_is_click_train =
        mod_lc.contains("click train") || mod_lc.contains("clicktrain") || mod_lc.contains("ctd");
    let module_is_gpl = mod_lc.contains("gpl") || mod_lc.contains("generalized power");
    let module_is_dl = mod_lc.contains("deep learning")
        || mod_lc.contains("dl classification")
        || mod_lc.contains("rawdl")
        || mod_lc.contains("delphinid");
    let module_is_click = mod_lc.contains("click") && !module_is_click_train;

    while r.remaining() >= 8 {
        let Some(mut object_length) = r.read_i32() else {
            break;
        };
        let Some(object_type) = r.read_i32() else {
            break;
        };
        if object_length <= 0 {
            break;
        }

        match object_type {
            FILE_FOOTER => {
                if object_length == 36 {
                    object_length = 48;
                }
                let rem_footer = (object_length - 8).max(0) as usize;
                let _ = r.skip(rem_footer.min(r.remaining()));
                has_file_footer = true;
                break;
            }
            MODULE_HEADER => {
                let Some(mv) = r.read_i32() else {
                    break;
                };
                module_version = mv;
                if object_length >= 16 {
                    let Some(buff_len) = r.read_i32() else {
                        break;
                    };
                    if buff_len < 0 || r.skip(buff_len as usize).is_none() {
                        break;
                    }
                }
            }
            MODULE_FOOTER => {
                let Some(buff_len) = r.read_i32() else {
                    break;
                };
                if buff_len < 0 || r.skip(buff_len as usize).is_none() {
                    break;
                }
            }
            DATAGRAM => {
                let buff_len = (object_length - 8).max(0) as usize;
                if r.skip(buff_len).is_none() {
                    break;
                }
            }
            _ => {
                let Some(base) = read_base_data(&mut r, header.header_format) else {
                    break;
                };
                let Some(mut binary_data_len) = r.read_i32() else {
                    break;
                };
                // PAMGuard <= v1.15 compatibility quirk from BinaryInputStream.java
                if binary_data_len.saturating_add(12) == object_length && header.header_format < 2 {
                    binary_data_len = binary_data_len.saturating_sub(8);
                }
                if binary_data_len < 0 {
                    break;
                }
                let Some(payload) = r.take(binary_data_len as usize) else {
                    break;
                };

                if (base.s1_contents & S1_HASBINARYANNOTATIONS) != 0 {
                    let Some(ann_len) = r.read_i16() else {
                        break;
                    };
                    if ann_len < 2 {
                        break;
                    }
                    if r.skip((ann_len - 2) as usize).is_none() {
                        break;
                    }
                }

                if object_type == BACKGROUND_DATA {
                    skipped_records += 1;
                    continue;
                }

                let parsed = if object_type == WHISTLE_MOAN_DETECTION
                    || (module_is_whistle && object_type != CLICK_DETECTOR_CLICK)
                {
                    parse_whistle_payload(
                        payload,
                        &header,
                        &base,
                        module_version,
                        sr_f64,
                        object_type,
                    )
                } else if object_type == CLICK_TRAIN_DETECTION || module_is_click_train {
                    let start_sec = resolve_start_sec(&header, &base, sr_f64);
                    let dur_sec = base
                        .millis_duration
                        .map(|ms| ms / 1000.0)
                        .or_else(|| base.sample_duration.map(|d| d as f64 / sr_f64))
                        .unwrap_or(0.5)
                        .max(0.01);
                    let (lo, hi) = base
                        .frequency_limits
                        .unwrap_or((2_000.0, (sr_f64 * 0.48).max(4_000.0)));
                    Some(PgdfDetection {
                        uid: base.uid,
                        object_type,
                        time_millis: base.time_millis,
                        start_sec,
                        end_sec: start_sec + dur_sec,
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        peak_freq_hz: Some(0.5 * (lo + hi)),
                        amplitude_db: base.signal_db.or(base.signal_excess_db).unwrap_or(0.0)
                            as f64,
                        channel_map: base.sequence_map.unwrap_or(base.channel_map),
                        detector: "PAMGuard_ClickTrain".into(),
                        label: format!("ClickTrain_{}", base.uid),
                        click_type: None,
                        angles_deg: Vec::new(),
                        contour_bins: Vec::new(),
                        notes: format!(
                            "PGDF ClickTrain UID {} | payload {} B | module '{}'",
                            base.uid,
                            payload.len(),
                            header.module_name
                        ),
                    })
                } else if object_type == GPL_DETECTION || module_is_gpl {
                    let start_sec = resolve_start_sec(&header, &base, sr_f64);
                    let dur_sec = base
                        .millis_duration
                        .map(|ms| ms / 1000.0)
                        .or_else(|| base.sample_duration.map(|d| d as f64 / sr_f64))
                        .unwrap_or(0.5)
                        .max(0.01);
                    let (lo, hi) = base
                        .frequency_limits
                        .unwrap_or((15.0, (sr_f64 * 0.45).clamp(20.0, 500.0)));
                    Some(PgdfDetection {
                        uid: base.uid,
                        object_type,
                        time_millis: base.time_millis,
                        start_sec,
                        end_sec: start_sec + dur_sec,
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        peak_freq_hz: Some(0.5 * (lo + hi)),
                        amplitude_db: base.signal_excess_db.or(base.signal_db).unwrap_or(0.0)
                            as f64,
                        channel_map: base.sequence_map.unwrap_or(base.channel_map),
                        detector: "PAMGuard_GPL".into(),
                        label: "GPL_Detection".into(),
                        click_type: None,
                        angles_deg: Vec::new(),
                        contour_bins: Vec::new(),
                        notes: format!(
                            "PGDF GPL UID {} | payload {} B | module '{}'",
                            base.uid,
                            payload.len(),
                            header.module_name
                        ),
                    })
                } else if object_type == DL_CLASSIFICATION_DETECTION || module_is_dl {
                    let start_sec = resolve_start_sec(&header, &base, sr_f64);
                    let dur_sec = base
                        .millis_duration
                        .map(|ms| ms / 1000.0)
                        .or_else(|| base.sample_duration.map(|d| d as f64 / sr_f64))
                        .unwrap_or(1.0)
                        .max(0.01);
                    let (lo, hi) = base
                        .frequency_limits
                        .unwrap_or((0.0, (sr_f64 * 0.5).max(1.0)));
                    // Optional leading f32 probability in DL payload if >= 4 bytes and finite in [0, 1]
                    let prob_note = if payload.len() >= 4 {
                        let p =
                            f32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                        if p.is_finite() && (0.0..=1.0).contains(&p) {
                            format!(" | p={:.3}", p)
                        } else {
                            String::new()
                        }
                    } else {
                        String::new()
                    };
                    Some(PgdfDetection {
                        uid: base.uid,
                        object_type,
                        time_millis: base.time_millis,
                        start_sec,
                        end_sec: start_sec + dur_sec,
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        peak_freq_hz: Some(0.5 * (lo + hi)),
                        amplitude_db: base.signal_db.or(base.signal_excess_db).unwrap_or(0.0)
                            as f64,
                        channel_map: base.sequence_map.unwrap_or(base.channel_map),
                        detector: "PAMGuard_DeepLearning".into(),
                        label: if header.stream_name.is_empty() {
                            "DL_Classification".into()
                        } else {
                            header.stream_name.clone()
                        },
                        click_type: None,
                        angles_deg: Vec::new(),
                        contour_bins: Vec::new(),
                        notes: format!(
                            "PGDF DeepLearning UID {} | payload {} B{} | module '{}'",
                            base.uid,
                            payload.len(),
                            prob_note,
                            header.module_name
                        ),
                    })
                } else if object_type == CLICK_DETECTOR_CLICK || module_is_click {
                    parse_click_payload(
                        payload,
                        &header,
                        &base,
                        module_version,
                        sr_f64,
                        object_type,
                    )
                } else {
                    // Generic PAMGuard DataUnit fallback using DataUnitBaseData metadata
                    let start_sec = resolve_start_sec(&header, &base, sr_f64);
                    let dur_sec = base
                        .millis_duration
                        .map(|ms| ms / 1000.0)
                        .or_else(|| base.sample_duration.map(|d| d as f64 / sr_f64))
                        .unwrap_or(0.05)
                        .max(0.001);
                    let (lo, hi) = base
                        .frequency_limits
                        .unwrap_or((0.0, (sr_f64 * 0.5).max(1.0)));
                    Some(PgdfDetection {
                        uid: base.uid,
                        object_type,
                        time_millis: base.time_millis,
                        start_sec,
                        end_sec: start_sec + dur_sec,
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        peak_freq_hz: None,
                        amplitude_db: base.signal_db.or(base.signal_excess_db).unwrap_or(0.0)
                            as f64,
                        channel_map: base.sequence_map.unwrap_or(base.channel_map),
                        detector: format!("PAMGuard_{}", header.module_type),
                        label: header.stream_name.clone(),
                        click_type: None,
                        angles_deg: Vec::new(),
                        contour_bins: Vec::new(),
                        notes: format!("PGDF Generic Unit UID {} (type {})", base.uid, object_type),
                    })
                };

                if let Some(det) = parsed {
                    detections.push(det);
                } else {
                    skipped_records += 1;
                }
            }
        }
    }

    Ok(PgdfFileResult {
        header,
        module_version,
        sample_rate_used: sr_u32,
        detections,
        skipped_records,
        has_file_footer,
    })
}

/// Read and parse a PAMGuard `.pgdf` file from disk.
pub fn parse_pgdf_file(path: &Path, fallback_sr: Option<u32>) -> SonicResult<PgdfFileResult> {
    let bytes = std::fs::read(path).map_err(|source| SonicError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_pgdf_bytes(&bytes, fallback_sr)
}

// ============================================================================
// DETERMINISTIC FIXTURE WRITERS (Tests, CLI Smoke Fixtures, Round-Trip Verification)
// ============================================================================

fn write_java_utf(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u16).to_be_bytes());
    buf.extend_from_slice(b);
}

fn write_header(
    buf: &mut Vec<u8>,
    file_format: i32,
    module_type: &str,
    module_name: &str,
    stream_name: &str,
    data_date_ms: i64,
) {
    let mut body = Vec::new();
    body.extend_from_slice(&FILE_HEADER.to_be_bytes());
    body.extend_from_slice(&file_format.to_be_bytes());
    body.extend_from_slice(PGDF_MAGIC);
    write_java_utf(&mut body, "2.02.13");
    write_java_utf(&mut body, "CORE");
    body.extend_from_slice(&data_date_ms.to_be_bytes());
    body.extend_from_slice(&(data_date_ms + 1000).to_be_bytes());
    body.extend_from_slice(&0i64.to_be_bytes()); // fileStartSample
    write_java_utf(&mut body, module_type);
    write_java_utf(&mut body, module_name);
    write_java_utf(&mut body, stream_name);
    body.extend_from_slice(&0i32.to_be_bytes()); // extraInfoLen

    let head_len = (4 + body.len()) as i32;
    buf.extend_from_slice(&head_len.to_be_bytes());
    buf.extend_from_slice(&body);
}

fn write_file_footer(buf: &mut Vec<u8>, n_objects: i32, data_date_ms: i64) {
    let mut payload = Vec::new();
    payload.extend_from_slice(&n_objects.to_be_bytes());
    payload.extend_from_slice(&data_date_ms.to_be_bytes());
    payload.extend_from_slice(&(data_date_ms + 60_000).to_be_bytes());
    payload.extend_from_slice(&0i64.to_be_bytes());
    payload.extend_from_slice(&0i64.to_be_bytes());
    payload.extend_from_slice(&0i64.to_be_bytes());
    let obj_len = (8 + payload.len()) as i32;
    buf.extend_from_slice(&obj_len.to_be_bytes());
    buf.extend_from_slice(&FILE_FOOTER.to_be_bytes());
    buf.extend_from_slice(&payload);
}

/// Build a valid big-endian PAMGuard `.pgdf` Whistle & Moan binary fixture (2 contours + module header + footer).
pub fn write_pgdf_whistle_fixture(file_format: i32) -> Vec<u8> {
    let fmt = file_format.clamp(4, 6);
    let mut out = Vec::new();
    let data_date_ms = 1_700_000_000_000_i64;
    write_header(
        &mut out,
        fmt,
        "WhistlesMoans",
        "Whistle and Moan Detector",
        "Contours",
        data_date_ms,
    );

    // MODULE_HEADER (-3): moduleVersion = 2, delayScale = 1000
    let mh_payload = 1000i32.to_be_bytes();
    out.extend_from_slice(&(16i32 + mh_payload.len() as i32).to_be_bytes());
    out.extend_from_slice(&MODULE_HEADER.to_be_bytes());
    out.extend_from_slice(&2i32.to_be_bytes());
    out.extend_from_slice(&(mh_payload.len() as i32).to_be_bytes());
    out.extend_from_slice(&mh_payload);

    // Emit 2 whistle detections (at t=1.5s and t=4.2s @ 96 kHz)
    let fixtures: [(i64, i64, i32, f32, f32, f32, i16); 2] = [
        (1001, 144_000, 48_000, 6_200.0, 14_800.0, 500.0, 12850), // 128.50 dB
        (1002, 403_200, 38_400, 8_100.0, 16_400.0, 400.0, 13120), // 131.20 dB
    ];

    for (idx, &(uid, start_samp, samp_dur, f_lo, f_hi, ms_dur, amp_centidb)) in
        fixtures.iter().enumerate()
    {
        let mut base = Vec::new();
        base.extend_from_slice(&(data_date_ms + (start_samp * 1000 / 96_000)).to_be_bytes());
        let s1: u16 = S1_TIMEMILLISECONDS
            | S1_CHANNELMAP
            | S1_UID
            | S1_STARTSAMPLE
            | S1_SAMPLEDURATION
            | S1_FREQUENCYLIMITS
            | S1_MILLISDURATION;
        base.extend_from_slice(&s1.to_be_bytes());
        base.extend_from_slice(&1i32.to_be_bytes()); // channel 0
        base.extend_from_slice(&uid.to_be_bytes());
        base.extend_from_slice(&start_samp.to_be_bytes());
        base.extend_from_slice(&samp_dur.to_be_bytes());
        base.extend_from_slice(&f_lo.to_be_bytes());
        base.extend_from_slice(&f_hi.to_be_bytes());
        base.extend_from_slice(&ms_dur.to_be_bytes());

        // Whistle payload: nSlices=3, amplitude_centidb, 3 slices each with 1 peak (4 i16s)
        let mut payload = Vec::new();
        payload.extend_from_slice(&3i16.to_be_bytes());
        payload.extend_from_slice(&amp_centidb.to_be_bytes());
        for s in 0..3i32 {
            payload.extend_from_slice(&((idx as i32) * 100 + s).to_be_bytes());
            payload.push(1u8); // nPeaks = 1
            let bin = (80 + s * 15) as i16;
            payload.extend_from_slice(&(bin - 2).to_be_bytes());
            payload.extend_from_slice(&bin.to_be_bytes());
            payload.extend_from_slice(&(bin + 2).to_be_bytes());
            payload.extend_from_slice(&0i16.to_be_bytes());
        }

        let obj_len = (8 + base.len() + 4 + payload.len()) as i32;
        out.extend_from_slice(&obj_len.to_be_bytes());
        out.extend_from_slice(&WHISTLE_MOAN_DETECTION.to_be_bytes());
        out.extend_from_slice(&base);
        out.extend_from_slice(&(payload.len() as i32).to_be_bytes());
        out.extend_from_slice(&payload);
    }

    write_file_footer(&mut out, 2, data_date_ms);
    out
}

/// Build a valid big-endian PAMGuard `.pgdf` Click Detector binary fixture (3 clicks + module header + footer).
pub fn write_pgdf_click_fixture(file_format: i32) -> Vec<u8> {
    let fmt = file_format.clamp(4, 6);
    let mut out = Vec::new();
    let data_date_ms = 1_700_000_000_000_i64;
    write_header(
        &mut out,
        fmt,
        "Click Detector",
        "Click Detector",
        "Clicks",
        data_date_ms,
    );

    // MODULE_HEADER (-3): moduleVersion = 4, empty payload
    out.extend_from_slice(&16i32.to_be_bytes());
    out.extend_from_slice(&MODULE_HEADER.to_be_bytes());
    out.extend_from_slice(&4i32.to_be_bytes());
    out.extend_from_slice(&0i32.to_be_bytes());

    let clicks: [(i64, i64, i32, i16, f32, f32); 3] = [
        (2001, 48_000, 128, 1, std::f32::consts::FRAC_PI_6, 0.85), // t=0.5s, 30 deg, waveMax=0.85
        (2002, 96_000, 128, 2, std::f32::consts::FRAC_PI_3, 0.62), // t=1.0s, 60 deg, waveMax=0.62
        (2003, 192_000, 96, 1, std::f32::consts::FRAC_PI_2, 0.91), // t=2.0s, 90 deg, waveMax=0.91
    ];

    for &(uid, start_samp, dur_samps, click_type, angle_rad, wave_max) in &clicks {
        let mut base = Vec::new();
        base.extend_from_slice(&(data_date_ms + (start_samp * 1000 / 96_000)).to_be_bytes());
        let s1: u16 = S1_TIMEMILLISECONDS
            | S1_CHANNELMAP
            | S1_UID
            | S1_STARTSAMPLE
            | S1_SAMPLEDURATION
            | S1_FREQUENCYLIMITS;
        base.extend_from_slice(&s1.to_be_bytes());
        base.extend_from_slice(&1i32.to_be_bytes()); // ch 0
        base.extend_from_slice(&uid.to_be_bytes());
        base.extend_from_slice(&start_samp.to_be_bytes());
        base.extend_from_slice(&dur_samps.to_be_bytes());
        base.extend_from_slice(&20_000.0f32.to_be_bytes());
        base.extend_from_slice(&45_000.0f32.to_be_bytes());

        // Click v4 payload: triggerList(i32), clickType(i16), clickFlags(i32), nAngles(i16)+angles,
        // nAngleErrors(i16)+errors, waveMax(f32), compressed wave bytes (1 ch * dur_samps)
        let mut payload = Vec::new();
        payload.extend_from_slice(&1i32.to_be_bytes()); // triggerList
        payload.extend_from_slice(&click_type.to_be_bytes());
        payload.extend_from_slice(&0i32.to_be_bytes()); // clickFlags
        payload.extend_from_slice(&1i16.to_be_bytes()); // nAngles = 1
        payload.extend_from_slice(&angle_rad.to_be_bytes());
        payload.extend_from_slice(&0i16.to_be_bytes()); // nAngleErrors = 0
        payload.extend_from_slice(&wave_max.to_be_bytes());
        payload.extend(std::iter::repeat_n(0u8, dur_samps as usize));

        let obj_len = (8 + base.len() + 4 + payload.len()) as i32;
        out.extend_from_slice(&obj_len.to_be_bytes());
        out.extend_from_slice(&CLICK_DETECTOR_CLICK.to_be_bytes());
        out.extend_from_slice(&base);
        out.extend_from_slice(&(payload.len() as i32).to_be_bytes());
        out.extend_from_slice(&payload);
    }

    write_file_footer(&mut out, 3, data_date_ms);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_whistle_pgdf_fixture_exact() {
        let bytes = write_pgdf_whistle_fixture(6);
        let parsed = parse_pgdf_bytes(&bytes, Some(96_000)).expect("whistle pgdf parse failed");
        assert_eq!(parsed.header.header_format, 6);
        assert_eq!(parsed.header.module_type, "WhistlesMoans");
        assert_eq!(parsed.module_version, 2);
        assert!(parsed.has_file_footer);
        assert_eq!(parsed.detections.len(), 2);

        let d0 = &parsed.detections[0];
        assert_eq!(d0.uid, 1001);
        assert!((d0.start_sec - 1.5).abs() < 1e-6);
        assert!((d0.end_sec - 2.0).abs() < 1e-6);
        assert!((d0.low_freq_hz - 6_200.0).abs() < 1e-3);
        assert!((d0.high_freq_hz - 14_800.0).abs() < 1e-3);
        assert!((d0.amplitude_db - 128.50).abs() < 1e-3);
        assert_eq!(d0.contour_bins.len(), 3);
    }

    #[test]
    fn roundtrip_click_pgdf_fixture_exact() {
        let bytes = write_pgdf_click_fixture(6);
        let parsed = parse_pgdf_bytes(&bytes, Some(96_000)).expect("click pgdf parse failed");
        assert_eq!(parsed.header.header_format, 6);
        assert_eq!(parsed.module_version, 4);
        assert!(parsed.has_file_footer);
        assert_eq!(parsed.detections.len(), 3);

        let c0 = &parsed.detections[0];
        assert_eq!(c0.uid, 2001);
        assert_eq!(c0.click_type, Some(1));
        assert!((c0.start_sec - 0.5).abs() < 1e-6);
        assert!((c0.angles_deg[0] - 30.0).abs() < 1e-3);
        let expected_db = 20.0 * 0.85_f64.log10();
        assert!((c0.amplitude_db - expected_db).abs() < 1e-3);
    }

    #[test]
    fn rejects_corrupt_truncated_and_wrong_magic_without_panics() {
        // 1. Empty & short buffers
        assert!(parse_pgdf_bytes(&[], None).is_err());
        assert!(parse_pgdf_bytes(&[0u8; 10], None).is_err());

        // 2. Wrong magic bytes
        let mut bad_magic = write_pgdf_whistle_fixture(6);
        bad_magic[12..24].copy_from_slice(b"NOTPAMGUARD!");
        assert!(parse_pgdf_bytes(&bad_magic, Some(96_000)).is_err());

        // 3. Unsupported headerFormat (99)
        let mut bad_fmt = write_pgdf_whistle_fixture(6);
        bad_fmt[8..12].copy_from_slice(&99i32.to_be_bytes());
        assert!(parse_pgdf_bytes(&bad_fmt, Some(96_000)).is_err());

        // 4. Every possible truncation prefix of both fixtures must NEVER panic!
        let whistle = write_pgdf_whistle_fixture(6);
        for cut in 0..whistle.len() {
            let _ = parse_pgdf_bytes(&whistle[..cut], Some(96_000));
        }
        let click = write_pgdf_click_fixture(6);
        for cut in 0..click.len() {
            let _ = parse_pgdf_bytes(&click[..cut], Some(96_000));
        }

        // 5. Adversarial huge object/payload length after valid header must NOT panic or OOM
        let mut adv = write_pgdf_whistle_fixture(6);
        let hdr_end = 90.min(adv.len());
        adv.truncate(hdr_end);
        adv.extend_from_slice(&i32::MAX.to_be_bytes());
        adv.extend_from_slice(&WHISTLE_MOAN_DETECTION.to_be_bytes());
        adv.extend_from_slice(&[0xFF; 64]);
        let _ = parse_pgdf_bytes(&adv, Some(96_000));
    }

    #[test]
    fn roundtrip_click_train_gpl_and_deep_learning_pgdf_records() {
        let build_generic_pgdf = |mod_type: &str,
                                  mod_name: &str,
                                  stream: &str,
                                  obj_type: i32,
                                  payload: &[u8]|
         -> Vec<u8> {
            let mut b = Vec::new();
            let mut hdr = Vec::new();
            hdr.extend_from_slice(&6i32.to_be_bytes());
            hdr.extend_from_slice(PGDF_MAGIC);
            for s in ["2.02.19", "CORE"] {
                hdr.extend_from_slice(&(s.len() as u16).to_be_bytes());
                hdr.extend_from_slice(s.as_bytes());
            }
            hdr.extend_from_slice(&1_700_000_000_000i64.to_be_bytes());
            hdr.extend_from_slice(&1_700_000_000_000i64.to_be_bytes());
            hdr.extend_from_slice(&0i64.to_be_bytes());
            for s in [mod_type, mod_name, stream] {
                hdr.extend_from_slice(&(s.len() as u16).to_be_bytes());
                hdr.extend_from_slice(s.as_bytes());
            }
            hdr.extend_from_slice(&0i32.to_be_bytes());
            b.extend_from_slice(&((hdr.len() + 8) as i32).to_be_bytes());
            b.extend_from_slice(&FILE_HEADER.to_be_bytes());
            b.extend_from_slice(&hdr);

            // One data unit with UID, StartSample, FreqLimits, MillisDuration
            let mut du = Vec::new();
            du.extend_from_slice(&1_700_000_002_000i64.to_be_bytes()); // +2.0 s
            let s1: u16 =
                S1_CHANNELMAP | S1_UID | S1_STARTSAMPLE | S1_FREQUENCYLIMITS | S1_MILLISDURATION;
            du.extend_from_slice(&s1.to_be_bytes());
            du.extend_from_slice(&1i32.to_be_bytes()); // channel map
            du.extend_from_slice(&777i64.to_be_bytes()); // uid
            du.extend_from_slice(&192_000i64.to_be_bytes()); // start_sample = 2.0 s @ 96k
            du.extend_from_slice(&1200.0f32.to_be_bytes()); // f_lo
            du.extend_from_slice(&8400.0f32.to_be_bytes()); // f_hi
            du.extend_from_slice(&1500.0f32.to_be_bytes()); // 1.5 s duration
            du.extend_from_slice(&(payload.len() as i32).to_be_bytes());
            du.extend_from_slice(payload);
            b.extend_from_slice(&((du.len() + 8) as i32).to_be_bytes());
            b.extend_from_slice(&obj_type.to_be_bytes());
            b.extend_from_slice(&du);
            b
        };

        let ct = parse_pgdf_bytes(
            &build_generic_pgdf(
                "Click Train Detector",
                "CTD",
                "Click Trains",
                CLICK_TRAIN_DETECTION,
                &[1, 2, 3, 4],
            ),
            Some(96_000),
        )
        .unwrap();
        assert_eq!(ct.detections.len(), 1);
        assert_eq!(ct.detections[0].detector, "PAMGuard_ClickTrain");
        assert!((ct.detections[0].start_sec - 2.0).abs() < 1e-6);

        let gpl = parse_pgdf_bytes(
            &build_generic_pgdf(
                "GPL Detector",
                "GPL",
                "GPL Detections",
                GPL_DETECTION,
                &[0, 0, 0, 0],
            ),
            Some(96_000),
        )
        .unwrap();
        assert_eq!(gpl.detections.len(), 1);
        assert_eq!(gpl.detections[0].detector, "PAMGuard_GPL");

        let dl = parse_pgdf_bytes(
            &build_generic_pgdf(
                "Deep Learning Classifier",
                "DL",
                "Delphinid_DL",
                DL_CLASSIFICATION_DETECTION,
                &0.91f32.to_be_bytes(),
            ),
            Some(96_000),
        )
        .unwrap();
        assert_eq!(dl.detections.len(), 1);
        assert_eq!(dl.detections[0].detector, "PAMGuard_DeepLearning");
        assert!(dl.detections[0].notes.contains("p=0.910"));
    }
}
