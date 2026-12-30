use soniclet_detect::physics_bench::{
    format_benchmark_markdown, generate_synthetic_scene_by_id, run_full_physics_benchmark,
};

#[test]
fn golden_physics_scenes_are_finite_and_benchmark_runs_cleanly() {
    for scene_id in [
        "calibrated_spectral",
        "dolphin_whistles_harmonics",
        "sperm_whale_ipi_echoes",
        "coastal_reef_shrimp_dolphin",
        "baleen_sweep_shipping",
        "multi_hydrophone_moving_whale",
    ] {
        let sc = generate_synthetic_scene_by_id(scene_id, 12.0);
        assert!(sc.sample_rate > 0.0);
        assert!(!sc.samples_channels.is_empty());
        assert!(!sc.ground_truth.is_empty());
        for ch in &sc.samples_channels {
            assert!(!ch.is_empty());
            assert!(
                ch.iter().all(|v| v.is_finite()),
                "Non-finite sample in synthetic scene {scene_id}"
            );
        }
    }

    let report = run_full_physics_benchmark();
    let md = format_benchmark_markdown(&report);
    println!("\n=== SONICLET GOLDEN PHYSICS BENCHMARK REPORT ===\n{md}");
    assert!(report.spectral.parseval_err_db.is_finite());
    assert_eq!(report.whistles_by_snr.len(), 4);
    assert_eq!(report.baleen_by_snr.len(), 3);
}
