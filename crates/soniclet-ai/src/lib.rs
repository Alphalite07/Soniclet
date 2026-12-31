pub mod agile;
pub mod birdnet;
pub mod cnn;
pub mod error;
pub mod eval;
pub mod features;
pub mod flowchart;
pub mod manifest;
pub mod mining;
pub mod onnx_export;
pub mod onnx_runtime;
pub mod pamguard_dl;
pub mod segmentation;
pub mod self_test;
pub mod similarity;

pub use agile::{
    train_agile_classifier, AgileModel, AgileSampleGrads, AgileTrainConfig, AgileTrainOutput,
    EpochMetrics,
};
pub use birdnet::{scan_audio_with_onnx, BirdNetScanConfig, GeoTemporalFilter};
pub use cnn::{train_spec_cnn, SpecCnnConfig, SpecCnnModel, SpecCnnOutput, SpecCnnSampleGrads};
pub use error::{AiError, AiResult};
pub use eval::{
    apply_temperature_softmax, compute_binary_average_precision, compute_ece,
    evaluate_event_detections, evaluate_predictions, export_pytorch_training_bundle,
    fit_temperature_scaling, ClassMetrics, ClassificationReport, EventIoUReport,
};
pub use features::{
    extract_builtin_acoustic_embedding, extract_mel_patch_2d, extract_mel_patch_2d_with_pcen,
    resample_linear, BUILTIN_EMBEDDING_DIM,
};
pub use flowchart::{
    FlowEdge, FlowExecutionResult, FlowGraph, FlowNode, FlowNodeKind, NodeRunReport,
};
pub use manifest::{ModelInputKind, ModelManifest, ModelOutputKind};
pub use mining::{apply_time_shift_jitter, mine_background_windows, NegativeMiningMode};
pub use onnx_export::{
    encode_agile_mlp_to_onnx_bytes, export_agile_mlp_to_onnx, export_spec_cnn_to_onnx,
};
pub use onnx_runtime::{sigmoid, softmax, OnnxSession};
pub use pamguard_dl::{
    run_pamguard_dl_pipeline, PamGuardFramework, PamGuardNormMode, PamGuardTransformConfig,
};
pub use segmentation::{
    encode_conv2d_sigmoid_mask_onnx, extract_contours_from_mask_2d, run_segmentation_mask_2d,
    SegmentedWhistleContour,
};
pub use self_test::run_live_gold_standard_self_test;
pub use similarity::{ClusterPoint2D, EmbeddingItem, Pca2dResult, SimilarityHit, SimilarityIndex};
