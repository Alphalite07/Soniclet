pub mod ltsa;
pub mod pgdf;
pub mod sniff;
pub mod sud_hrp;
pub mod universal;
pub mod xwav;

pub use ltsa::{Ltsa64File, LtsaDirectoryEntry, LtsaFile, LtsaHeader};
pub use pgdf::{
    parse_pgdf_bytes, parse_pgdf_file, write_pgdf_click_fixture, write_pgdf_whistle_fixture,
    PgdfDetection, PgdfFileResult, PgdfHeader,
};
pub use sniff::{sniff_bytes, sniff_file, ContainerKind};
pub use sud_hrp::{inspect_hrp_bytes, inspect_sud_bytes, HrpHeaderInfo, SudHeaderInfo};
pub use universal::{AudioFileHealth, AudioMetadata, UniversalAudioSource};
pub use xwav::{HarpHeader, HarpRawFileEntry, WavHeader, XwavHeader};
