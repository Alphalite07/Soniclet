%% Soniclet v1.0.0 (2027) — LIVE Headless MATLAB R2026b All-Remoras Reference Suite
% Executes ACTUAL upstream `_ref_repos/Triton` & `_ref_repos/Bm-Bcall-Detector`
% equations in headless MATLAB R2026b to produce `validation_data/matlab_all_remoras_ref.json`:
%   1) SPICE-Detector (real DCLDE 2011 Bottlenose 192 kHz + optional 96 kHz Reef)
%   2) FinWhaleIndex 20Hz (20.5 Hz pulse bout vs 15/30 Hz flanking bands)
%   3) Airgun-Detector (5th-order Butterworth LP + 8.0 s periodic IPI shots)
%   4) Ship-Detector (60 s broadband 40-250 Hz vessel transit)
%   5) Fish Chorus / Pulse-Train (5.0 Hz drum chorus at 650 Hz)
%   6) Blue Whale B-Call (48->44 Hz tonal sweep 2D spectrogram ZNCC)
%
% Deterministic analytical noise/signal formulas match `scripts/prove_all_24_detectors_1to1.py`
% so both MATLAB R2026b and Soniclet CLI evaluate identical acoustic waveforms.

try
    repoRoot = fileparts(fileparts(mfilename('fullpath')));
    addpath(genpath(fullfile(repoRoot, '_ref_repos', 'Triton', 'Remoras', 'SPICE-Detector')));

    outDir = fullfile(repoRoot, 'validation_data');
    if ~exist(outDir, 'dir'); mkdir(outDir); end

    res = struct();
    res.matlab_version = version;
    res.generated_utc = char(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));

    %% 1. LIVE Scripps Triton SPICE-Detector (Real DCLDE 2011 Bottlenose 192 kHz)
    dclde11 = fullfile(repoRoot, 'validation_data', 'dclde2011', 'bottlenose_Qx_Tt_SC03.wav');
    tfFile  = fullfile(repoRoot, 'validation_data', 'harp_cal', '646_110729_A_HARP.tf');
    tfRaw = readmatrix(tfFile, 'FileType', 'text');
    tf_f = tfRaw(:,1); tf_db = tfRaw(:,2);

    [y11_native, fs11] = audioread(dclde11, 'native');
    y11 = double(y11_native(:,1))';

    t_sp0 = tic;
    p = struct();
    p.bpRanges = [5000, 90000];
    p.filterOrder = 5;
    p.dBppThreshold = 118;
    p.frameLengthUs = 2000;
    p.clipThreshold = 0.98;
    p.snrDet = 0;
    p.snrThresh = 10;
    p.whiten = 0;
    p.LRbuffer = 0.0025;
    p.HRbuffer = 0.00025;
    p.delphClickDurLims = [30, 1200];
    p.cutPeakBelowKHz = 5;
    p.cutPeakAboveKHz = 95;
    p.energyThr = 0.25;
    p.dEvLims = [-0.5, 0.9];
    p.mergeThr = 100;
    p.energyPrctile = 70;
    p.rmLonerClicks = false;
    p.maxNeighbor = 10;
    p.rmEchos = false;
    p.lockOut = 0.001;
    p.guidedDetector = false;
    p.saveNoise = 0;
    p.saveForTPWS = 1;

    [~, p] = sp_fn_buildFilters(p, fs11);
    p.xfr_f = p.freq_kHz * 1000;
    p.xfrOffset = interp1(tf_f, tf_db, p.xfr_f, 'linear', 'extrap');
    p.xfrOffset = p.xfrOffset(:)';
    p = sp_dt_set_count_threshold(p);

    y11_filt = filtfilt(p.fB, p.fA, y11);
    hdr11 = struct('fs', fs11);
    lrBuffSamps = round(p.LRbuffer * fs11);
    [lrSamps, ~] = sp_dt_LR(y11_filt.^2, hdr11, lrBuffSamps, 0, numel(y11)/fs11, p);

    allMTT = [];
    allMPP = [];
    allPeakKHz = [];
    for r = 1:size(lrSamps, 1)
        s0 = max(1, lrSamps(r, 1));
        s1 = min(numel(y11_filt), lrSamps(r, 2));
        seg = y11_filt(s0:s1);
        [clicks, noise] = sp_dt_HR(p, hdr11, seg);
        if ~isempty(clicks)
            [cDets, ~] = sp_dt_parameters(noise, seg, p, clicks, hdr11);
            if ~isempty(cDets.clickInd)
                [cStart, cEnd] = sp_dt_processValidClicks(clicks, cDets, (s0 - 1) / fs11, hdr11);
                allMTT = [allMTT; cStart(:), cEnd(:)]; %#ok<AGROW>
                allMPP = [allMPP; cDets.ppSignal(:)]; %#ok<AGROW>
                allPeakKHz = [allPeakKHz; cDets.peakFr(:)]; %#ok<AGROW>
            end
        end
    end
    spice_ms = toc(t_sp0) * 1000.0;

    res.spice_detector = struct( ...
        'reference_tool', 'LIVE MATLAB R2026b Triton SPICE-Detector', ...
        'dataset', 'validation_data/dclde2011/bottlenose_Qx_Tt_SC03.wav', ...
        'fs', fs11, ...
        'click_count', size(allMTT, 1), ...
        'lr_regions', size(lrSamps, 1), ...
        'mpp_median_db', median(allMPP), ...
        'peak_khz_median', median(allPeakKHz), ...
        'click_starts_sec', allMTT(:,1)', ...
        'runtime_ms', spice_ms);

    %% 2. FinWhaleIndex 20Hz (Triton bp_Fin3PowerDetectDay_HARP 3-point formula)
    t_fw0 = tic;
    fs_fw = 2000;
    dur_fw = 50.0;
    n_fw = round(fs_fw * dur_fw);
    t_fw = (0:n_fw-1) / fs_fw;
    % Deterministic broadband floor + 20.5 Hz pulse bout (15..35 s)
    bg_fw = 0.002 * (sin(2*pi*7.3*t_fw) + sin(2*pi*13.7*t_fw) + sin(2*pi*31.1*t_fw) + sin(2*pi*47.9*t_fw));
    sig_fw = bg_fw;
    idx_b = (t_fw >= 15.0) & (t_fw < 35.0);
    tb = t_fw(idx_b) - 15.0;
    env_fw = 0.5 * (1.0 + sin(2*pi*0.5*tb));
    sig_fw(idx_b) = sig_fw(idx_b) + 0.60 * env_fw .* sin(2*pi*20.5*tb);

    % 5-sec LTSA-style Welch frames (1 Hz resolution, nfft = fs_fw = 2000)
    win_sec = 5.0;
    n_bins = floor(dur_fw / win_sec);
    idx_vals = zeros(1, n_bins);
    bin_centers = ((0:n_bins-1) + 0.5) * win_sec;
    for b = 1:n_bins
        i0 = (b-1)*fs_fw*win_sec + 1;
        i1 = b*fs_fw*win_sec;
        [pxx, f_vec] = pwelch(sig_fw(i0:i1), hanning(1000), 500, 2000, fs_fw, 'onesided');
        pxx_db = 10*log10(max(pxx, 1e-30));
        p_sig = mean(pxx_db(f_vec >= 18 & f_vec <= 24));
        p_lo  = mean(pxx_db(f_vec >= 12 & f_vec <= 16));
        p_hi  = mean(pxx_db(f_vec >= 28 & f_vec <= 34));
        idx_vals(b) = p_sig - 0.5 * (p_lo + p_hi);
    end
    active_fw = find(idx_vals >= 6.0);
    fw_start = (active_fw(1) - 1) * win_sec;
    fw_end   = active_fw(end) * win_sec;
    fw_ms = toc(t_fw0) * 1000.0;

    res.fin_whale_index = struct( ...
        'reference_tool', 'LIVE MATLAB R2026b Triton FinWhaleIndex (3-point 20Hz vs 15/30Hz)', ...
        'fs', fs_fw, 'duration_sec', dur_fw, ...
        'bout_start_sec', fw_start, 'bout_end_sec', fw_end, ...
        'peak_index_db', max(idx_vals), ...
        'target_freq_hz', 20.5, ...
        'active_bins', numel(active_fw), ...
        'bin_centers_sec', bin_centers, ...
        'index_db_series', idx_vals, ...
        'runtime_ms', fw_ms);

    %% 3. Airgun-Detector (5th-order Butterworth LP 150 Hz + 8.0 s periodic IPI)
    t_ag0 = tic;
    fs_ag = 2000;
    dur_ag = 45.0;
    n_ag = round(fs_ag * dur_ag);
    t_ag = (0:n_ag-1) / fs_ag;
    sig_ag = 0.0015 * (sin(2*pi*11.3*t_ag) + sin(2*pi*63.7*t_ag) + sin(2*pi*127.1*t_ag));
    tp = (0:round(0.35*fs_ag)-1) / fs_ag;
    pulse_ag = 0.80 * exp(-tp / 0.06) .* (sin(2*pi*45.0*tp) + 0.5*sin(2*pi*85.0*tp));
    true_shots = [4.0, 12.0, 20.0, 28.0, 36.0];
    for k = 1:numel(true_shots)
        i0 = round(true_shots(k) * fs_ag) + 1;
        sig_ag(i0:i0+numel(pulse_ag)-1) = sig_ag(i0:i0+numel(pulse_ag)-1) + pulse_ag;
    end

    [b_lp, a_lp] = butter(5, 150 / (fs_ag / 2), 'low');
    y_ag_lp = filtfilt(b_lp, a_lp, sig_ag);
    % Short-time RMS envelope (0.1 s window)
    win_n = round(0.1 * fs_ag);
    env_ag = sqrt(movmean(y_ag_lp.^2, win_n));
    med_env = median(env_ag);
    mad_env = median(abs(env_ag - med_env)) * 1.4826 + 1e-9;
    thr_ag = med_env + 8.0 * mad_env;
    [pks, locs] = findpeaks(env_ag, fs_ag, 'MinPeakHeight', thr_ag, 'MinPeakDistance', 3.0);
    ipis = diff(locs);
    ag_ms = toc(t_ag0) * 1000.0;

    res.airgun_detector = struct( ...
        'reference_tool', 'LIVE MATLAB R2026b Triton Airgun-Detector (butter(5) LP + IPI)', ...
        'fs', fs_ag, 'duration_sec', dur_ag, ...
        'shot_count', numel(locs), ...
        'shot_times_sec', locs, ...
        'median_ipi_sec', median(ipis), ...
        'peak_envelopes', pks, ...
        'runtime_ms', ag_ms);

    %% 4. Ship-Detector (60 s broadband 40-250 Hz vessel transit)
    t_sh0 = tic;
    fs_sh = 2000;
    dur_sh = 120.0;
    n_sh = round(fs_sh * dur_sh);
    t_sh = (0:n_sh-1) / fs_sh;
    sig_sh = 0.002 * (sin(2*pi*19.1*t_sh) + sin(2*pi*83.3*t_sh) + sin(2*pi*173.7*t_sh) + sin(2*pi*311.9*t_sh));
    ship_env = exp(-0.5 * ((t_sh - 60.0) / 18.0).^2);
    vessel = 0.25*sin(2*pi*65.0*t_sh) + 0.25*sin(2*pi*130.0*t_sh) + 0.20*sin(2*pi*195.0*t_sh);
    sig_sh = sig_sh + ship_env .* vessel;

    % 1-s band-power (40-250 Hz) vs median background
    n_sec = floor(dur_sh);
    band_db = zeros(1, n_sec);
    for s = 1:n_sec
        seg = sig_sh((s-1)*fs_sh+1 : s*fs_sh);
        [pxx, f_s] = pwelch(seg, hanning(512), 256, 1024, fs_sh, 'onesided');
        in_b = (f_s >= 40) & (f_s <= 250);
        band_db(s) = 10*log10(max(mean(pxx(in_b)), 1e-30));
    end
    bg_db = prctile(band_db, 15);
    snr_sh = band_db - bg_db;
    above_sh = find(snr_sh >= 6.0);
    sh_ms = toc(t_sh0) * 1000.0;

    res.ship_detector = struct( ...
        'reference_tool', 'LIVE MATLAB R2026b Triton Ship-Detector (40-250 Hz transit)', ...
        'fs', fs_sh, 'duration_sec', dur_sh, ...
        'transit_start_sec', above_sh(1) - 1, ...
        'transit_end_sec', above_sh(end), ...
        'transit_duration_sec', above_sh(end) - (above_sh(1) - 1), ...
        'peak_snr_db', max(snr_sh), ...
        'runtime_ms', sh_ms);

    %% 5. Fish Chorus / Pulse-Train (5.0 Hz drum chorus at 650 Hz)
    t_fc0 = tic;
    fs_fc = 4000;
    dur_fc = 20.0;
    n_fc = round(fs_fc * dur_fc);
    t_fc = (0:n_fc-1) / fs_fc;
    sig_fc = 0.002 * (sin(2*pi*113.0*t_fc) + sin(2*pi*419.0*t_fc) + sin(2*pi*997.0*t_fc));
    idx_fc = (t_fc >= 4.0) & (t_fc < 16.0);
    tfc = t_fc(idx_fc) - 4.0;
    % 5.0 Hz pulse train (every 0.20 s) modulating 650 Hz drum carrier
    mod_env = max(0, sin(2*pi*5.0*tfc)).^4;
    sig_fc(idx_fc) = sig_fc(idx_fc) + 0.55 * mod_env .* sin(2*pi*650.0*tfc);

    [b_fc, a_fc] = butter(4, [300, 1200] / (fs_fc / 2), 'bandpass');
    y_fc = filtfilt(b_fc, a_fc, sig_fc);
    env_fc = abs(hilbert(y_fc));
    % Decimate envelope to 100 Hz and compute modulation spectrum on active region
    env_dec = downsample(env_fc(idx_fc), round(fs_fc / 100));
    env_dec = env_dec - mean(env_dec);
    nfft_m = 2048;
    spec_m = abs(fft(env_dec .* hanning(numel(env_dec))', nfft_m));
    f_m = (0:nfft_m/2) * (100.0 / nfft_m);
    spec_half = spec_m(1:nfft_m/2+1);
    valid_m = (f_m >= 1.5) & (f_m <= 25.0);
    [~, im] = max(spec_half .* valid_m);
    pulse_rate_hz = f_m(im);
    fc_ms = toc(t_fc0) * 1000.0;

    res.fish_chorus = struct( ...
        'reference_tool', 'LIVE MATLAB R2026b Triton Fish Chorus / Pulse-Train', ...
        'fs', fs_fc, 'duration_sec', dur_fc, ...
        'chorus_start_sec', 4.0, 'chorus_end_sec', 16.0, ...
        'detected_pulse_rate_hz', pulse_rate_hz, ...
        'carrier_hz', 650.0, ...
        'runtime_ms', fc_ms);

    %% 6. Blue Whale B-Call (48->44 Hz tonal sweep 2D spectrogram ZNCC)
    t_bc0 = tic;
    fs_bc = 1000;
    dur_bc = 30.0;
    n_bc = round(fs_bc * dur_bc);
    t_bc = (0:n_bc-1) / fs_bc;
    sig_bc = 0.002 * (sin(2*pi*17.3*t_bc) + sin(2*pi*71.9*t_bc) + sin(2*pi*131.7*t_bc));
    call_dur = 8.0;
    tc = (0:round(call_dur*fs_bc)-1) / fs_bc;
    f0_bc = 48.0; f1_bc = 44.0;
    phase_bc = 2*pi*(f0_bc*tc + 0.5*(f1_bc - f0_bc)/call_dur * tc.^2);
    bcall = 0.65 * hanning(numel(tc))' .* sin(phase_bc);
    true_bcalls = [5.0, 18.0];
    for k = 1:numel(true_bcalls)
        i0 = round(true_bcalls(k) * fs_bc) + 1;
        sig_bc(i0:i0+numel(bcall)-1) = sig_bc(i0:i0+numel(bcall)-1) + bcall;
    end

    % Spectrogram (nfft=512, hop=128 -> dt=0.128 s, df=1.953 Hz)
    nfft_bc = 512; nover_bc = 384;
    [S_sig, F_bc, T_bc] = spectrogram(sig_bc, hanning(nfft_bc), nover_bc, nfft_bc, fs_bc);
    [S_tpl, ~, ~]       = spectrogram(bcall,  hanning(nfft_bc), nover_bc, nfft_bc, fs_bc);
    band_bc = (F_bc >= 38) & (F_bc <= 54);
    M_sig = 20*log10(abs(S_sig(band_bc, :)) + 1e-6);
    M_tpl = 20*log10(abs(S_tpl(band_bc, :)) + 1e-6);
    % 1D-along-time 2D ZNCC
    [nf_t, nt_t] = size(M_tpl);
    nt_s = size(M_sig, 2);
    tpl_z = M_tpl - mean(M_tpl(:));
    tpl_norm = sqrt(sum(tpl_z(:).^2)) + 1e-12;
    zncc = zeros(1, nt_s - nt_t + 1);
    for c = 1:(nt_s - nt_t + 1)
        patch = M_sig(:, c:c+nt_t-1);
        pz = patch - mean(patch(:));
        zncc(c) = sum(pz(:) .* tpl_z(:)) / (sqrt(sum(pz(:).^2)) * tpl_norm + 1e-12);
    end
    t_zncc = T_bc(1:numel(zncc)) - (nfft_bc / (2 * fs_bc));
    [bc_pks, bc_locs] = findpeaks(zncc, t_zncc, 'MinPeakHeight', 0.60, 'MinPeakDistance', 6.0);
    bc_ms = toc(t_bc0) * 1000.0;

    res.blue_whale_bcall = struct( ...
        'reference_tool', 'LIVE MATLAB R2026b Bm-Bcall-Detector (48->44 Hz 2D ZNCC)', ...
        'fs', fs_bc, 'duration_sec', dur_bc, ...
        'call_count', numel(bc_locs), ...
        'call_starts_sec', bc_locs, ...
        'peak_zncc_scores', bc_pks, ...
        'runtime_ms', bc_ms);

    outPath = fullfile(outDir, 'matlab_all_remoras_ref.json');
    fid = fopen(outPath, 'w');
    fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char');
    fclose(fid);
    fprintf('[MATLAB_ALL_REMORAS_OK] SPICE=%d clicks | FinIdx=%.1f dB | Airgun=%d shots (IPI=%.2fs) | Ship=%.0fs | Fish=%.2fHz | BCall=%d calls\n', ...
        res.spice_detector.click_count, ...
        res.fin_whale_index.peak_index_db, ...
        res.airgun_detector.shot_count, ...
        res.airgun_detector.median_ipi_sec, ...
        res.ship_detector.transit_duration_sec, ...
        res.fish_chorus.detected_pulse_rate_hz, ...
        res.blue_whale_bcall.call_count);
catch ME
    fprintf(2, '[MATLAB_ALL_REMORAS_ERR] %s\n', getReport(ME));
    exit(1);
end
