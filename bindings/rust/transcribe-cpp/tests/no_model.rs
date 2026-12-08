//! No-model tests: version/ABI introspection, the version gate, device
//! discovery, and error mapping. These always run (including on forks).

mod common;

use transcribe_cpp::{
    abi_struct_size, backend_available, compiled_version, device_count, devices, header_hash,
    init_backends_default, version, AbiStruct, Backend, DeviceType, Error, Itn, Model, Pnc,
    RunOptions, TranscriptStyle,
};

#[test]
fn version_gate_agrees() {
    // The pre-1.0 base-version lock: the linked library and the generated
    // bindings must report the same MAJOR.MINOR.PATCH.
    let ver = version();
    let base_ver = ver.split_whitespace().next().unwrap_or(&ver);
    assert_eq!(base_ver, compiled_version());
    assert!(!version().is_empty());
}

#[test]
fn header_hash_is_pinned() {
    // sha256/16 over the FFI surface — 16 hex chars.
    let h = header_hash();
    assert_eq!(h.len(), 16, "hash: {h}");
    assert!(h.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn abi_struct_sizes_are_live() {
    // Real calls into the native library returning runtime layout values.
    for which in [
        AbiStruct::RunParams,
        AbiStruct::Capabilities,
        AbiStruct::Segment,
        AbiStruct::SpeakerSegment,
        AbiStruct::SessionLimits,
        AbiStruct::BackendInitParams,
        AbiStruct::DiarizeInfo,
        AbiStruct::DiarizeSessionParams,
        AbiStruct::DiarizeParams,
        AbiStruct::LangIdInfo,
        AbiStruct::LangIdSessionParams,
        AbiStruct::LangIdParams,
        AbiStruct::LangIdResult,
        AbiStruct::LangIdCandidate,
        AbiStruct::VadInfo,
        AbiStruct::VadSessionParams,
        AbiStruct::VadParams,
        AbiStruct::VadResult,
        AbiStruct::VadSegment,
        AbiStruct::TurnInfo,
        AbiStruct::TurnSessionParams,
        AbiStruct::TurnParams,
        AbiStruct::TurnResult,
        AbiStruct::DiarizeResult,
    ] {
        assert!(abi_struct_size(which) > 0, "{which:?} reported size 0");
    }
}

#[test]
fn generic_text_control_options_round_trip() {
    let options = RunOptions {
        pnc: Pnc::Off,
        itn: Itn::On,
        ..Default::default()
    };
    assert_eq!(options.pnc, Pnc::Off);
    assert_eq!(options.itn, Itn::On);
}

#[test]
fn transcript_style_option_round_trips() {
    assert_eq!(
        RunOptions::default().transcript_style,
        TranscriptStyle::Default
    );
    assert_eq!(TranscriptStyle::default(), TranscriptStyle::Default);
    let options = RunOptions {
        transcript_style: TranscriptStyle::Clean,
        ..Default::default()
    };
    assert_eq!(options.transcript_style, TranscriptStyle::Clean);
    assert_ne!(TranscriptStyle::Verbatim, TranscriptStyle::Clean);
}

#[test]
fn at_least_a_cpu_device() {
    // A compiled-in build has the CPU backend registered already; a
    // dynamic-backends build registers it once the modules load. Establish it in
    // every posture, then assert the floor.
    init_backends_default().expect("init_backends_default");
    assert!(device_count() >= 1);
    assert!(backend_available(Backend::Cpu));
    let devices = devices();
    assert!(devices.iter().any(|d| d.kind == "cpu"), "{devices:?}");
}

#[test]
fn devices_is_non_empty() {
    // Every build has at least the CPU device registered after backend init.
    init_backends_default().expect("init_backends_default");
    let devices = devices();
    assert!(!devices.is_empty(), "devices() returned empty");
}

fn is_canonical_uuid(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 36
        && b.iter().enumerate().all(|(i, &c)| match i {
            8 | 13 | 18 | 23 => c == b'-',
            _ => c.is_ascii_digit() || (b'a'..=b'f').contains(&c),
        })
        && b.iter().any(|&c| c != b'0' && c != b'-')
}

#[test]
fn canonical_uuid_check() {
    assert!(is_canonical_uuid("8680499a-0100-0000-0002-000000000000"));
    assert!(!is_canonical_uuid(""));
    assert!(!is_canonical_uuid("00000000-0000-0000-0000-000000000000"));
    assert!(!is_canonical_uuid("8680499A-0100-0000-0002-000000000000"));
    assert!(!is_canonical_uuid("8680499a-0100-0000-0002-00000000000"));
}

#[test]
fn device_fields_are_well_formed() {
    // Walk every enumerated device and check the invariants the binding
    // promises: the registry index matches its position, the device-type axis
    // is consistent for a CPU device, and the string fields are well-formed
    // (device_id is None or non-empty; device_uuid is None or canonical;
    // name/kind are never empty).
    init_backends_default().expect("init_backends_default");
    let devices = devices();
    for (i, dev) in devices.iter().enumerate() {
        // Enumerated devices carry their registry index = position.
        assert_eq!(dev.index, Some(i), "device {i}: {dev:?}");

        // name / kind are always populated.
        assert!(!dev.name.is_empty(), "device {i} empty name: {dev:?}");
        assert!(!dev.kind.is_empty(), "device {i} empty kind: {dev:?}");

        // device_id is either absent or a non-empty stable id.
        if let Some(id) = &dev.device_id {
            assert!(!id.is_empty(), "device {i} empty device_id: {dev:?}");
        }

        // device_uuid is either absent or 36 chars of lower-case 8-4-4-4-12
        // hex, never all zeros.
        if let Some(uuid) = &dev.device_uuid {
            assert!(
                is_canonical_uuid(uuid),
                "device {i} bad device_uuid: {dev:?}"
            );
        }

        // The "cpu" kind must report the CPU device-type (the one cross-build
        // invariant we can assert without depending on present hardware).
        if dev.kind == "cpu" {
            assert_eq!(
                dev.device_type,
                DeviceType::Cpu,
                "cpu-kind device {i} not DeviceType::Cpu: {dev:?}"
            );
        }
    }
}

#[test]
fn missing_file_is_not_found() {
    // Register backends first so a dynamic-backends build reaches the file check
    // (a zero-device load would otherwise fail on the backend, not the path).
    init_backends_default().expect("init_backends_default");
    let err = Model::load("/no/such/model.gguf").unwrap_err();
    assert!(
        matches!(err, Error::ModelFileNotFound(_)),
        "got {err:?} (status {})",
        err.raw_status()
    );
}

#[test]
fn junk_file_is_model_load_error() {
    init_backends_default().expect("init_backends_default");
    let dir = std::env::temp_dir();
    let path = dir.join("transcribe-rs-junk.gguf");
    std::fs::write(&path, b"not a gguf file at all").unwrap();
    let err = Model::load(&path).unwrap_err();
    let _ = std::fs::remove_file(&path);
    assert!(
        matches!(err, Error::ModelLoad(_)),
        "got {err:?} (status {})",
        err.raw_status()
    );
}

#[test]
fn handles_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}
    assert_send_sync::<Model>();
    assert_send::<transcribe_cpp::Session>();
    assert_send::<transcribe_cpp::DiarizeSession>();
    assert_send::<transcribe_cpp::LangIdSession>();
    assert_send::<transcribe_cpp::VadSession>();
    assert_send::<transcribe_cpp::TurnSession>();
    // Sessions are intentionally NOT Sync (single-threaded use).
}

#[test]
fn stream_options_vad_defaults() {
    let opts = transcribe_cpp::StreamOptions::default();
    assert!(opts.enable_vad);
    assert!((opts.vad_threshold - 0.50).abs() < 1e-4);
    assert_eq!(opts.vad_prefill_ms, 450);
    assert_eq!(opts.vad_hangover_ms, 1200);
}

#[test]
fn vad_lifecycle_and_network_on_every_frame() {
    let mut vad = transcribe_cpp::VoiceActivityDetector::new(0.50).expect("VAD init");

    // Pure silence frame
    let silence = [0.0f32; 256];
    let raw_score = vad.predict_frame(&silence);
    assert!((0.0..0.5).contains(&raw_score));

    // process_frame scores every frame with the network (no -45 dBFS energy
    // shortcut, so a quiet microphone can still reach speech): silence gets
    // the same raw score predict_frame reports, below the threshold. Mirrors
    // tests/api_smoke.c test_vad_abi.
    vad.reset();
    let (speaking, frame_score) = vad.process_frame(&silence);
    assert!(!speaking);
    assert!((frame_score - raw_score).abs() < 1e-6);

    // Audible audio
    let mut audio = [0.0f32; 256];
    for (i, sample) in audio.iter_mut().enumerate() {
        *sample = 0.2 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin();
    }
    vad.reset();
    let nn_score = vad.predict_frame(&audio);
    vad.reset();
    let (_audio_speaking, audio_score) = vad.process_frame(&audio);
    assert!((audio_score - nn_score).abs() < 1e-4);

    vad.set_threshold(0.35);
}
