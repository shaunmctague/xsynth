use std::path::PathBuf;

use self::{parse::parse_tokens_resolved, region::parse_sf_root};

mod grammar;
mod parse;
mod region;
pub use parse::{SfzParseError, SfzValidationError};
pub use region::{AmpegEnvelopeParams, RegionParams, ResolvedLoop, TriggerType};

/// Parses an SFZ file and returns its regions in a vector.
pub fn parse_soundfont(sfz_path: impl Into<PathBuf>) -> Result<Vec<RegionParams>, SfzParseError> {
    let sfz_path = sfz_path.into();
    let sfz_path: PathBuf = sfz_path
        .canonicalize()
        .map_err(|_| SfzParseError::FailedToReadFile(sfz_path))?;

    let tokens = parse_tokens_resolved(&sfz_path)?;

    // Unwrap here is safe because the path is confirmed to be a file due to `parse_all_tokens`
    // and therefore it will always have a parent folder. The path is also canonicalized.
    let parent_path = sfz_path.parent().unwrap().into();

    let regions = parse_sf_root(tokens.into_iter(), parent_path);

    Ok(regions)
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{Path, PathBuf},
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::{parse_soundfont, ResolvedLoop};
    use crate::LoopMode;

    fn create_temp_dir(label: &str) -> PathBuf {
        let unique = format!(
            "xsynth-sfz-test-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn write(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, contents).unwrap();
    }

    #[test]
    fn parse_soundfont_resolves_includes_and_defines() {
        let dir = create_temp_dir("include-define");
        let sfz_path = dir.join("instrument.sfz");
        let inc_path = dir.join("include.sfz");
        let sample_path = dir.join("samples").join("snare.wav");

        write(&sample_path, "");
        write(
            &inc_path,
            r#"
<group>
lovel=1
sample=$SAMPLE_NAME
"#,
        );
        write(
            &sfz_path,
            r#"
#define $SAMPLE_NAME snare.wav
<control>
default_path=samples/
#include "include.sfz"
<region>
hivel=80
"#,
        );

        let regions = parse_soundfont(&sfz_path).unwrap();

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].velrange, 1..=80);
        assert_eq!(regions[0].sample_path, sample_path.canonicalize().unwrap());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn parse_soundfont_inherits_parent_group_values() {
        let dir = create_temp_dir("inheritance");
        let sfz_path = dir.join("instrument.sfz");
        let sample_path = dir.join("samples").join("tone.wav");

        write(&sample_path, "");
        write(
            &sfz_path,
            r#"
<global>
lokey=c3
<group>
hikey=d3
volume=-6
<region>
sample=samples/tone.wav
"#,
        );

        let regions = parse_soundfont(&sfz_path).unwrap();

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].keyrange, 48..=50);
        assert_eq!(regions[0].volume, -6);

        fs::remove_dir_all(dir).unwrap();
    }

    /// MOVE FORK / 2026-09-12: ARIA extended CCs (>= 128). The runtime
    /// binding must NOT be recorded — `CcState` is 128 atomics, so it
    /// would panic at voice spawn — but the static bake against
    /// `set_hdcc<N>` MUST still happen, because that is the whole
    /// envelope for libraries like Splendid Grand Piano. Dropping the
    /// opcode at parse satisfies the first half and silently breaks the
    /// second: the instrument loads, plays, and has the wrong decay.
    #[test]
    fn aria_oncc_above_127_bakes_statically_and_binds_nothing() {
        let dir = create_temp_dir("oncc-extended");
        let sfz_path = dir.join("instrument.sfz");
        let sample_path = dir.join("samples").join("tone.wav");

        write(&sample_path, "");
        write(
            &sfz_path,
            r#"
<control>
set_hdcc133=0.5
<group>
ampeg_decay=1.0
ampeg_decay_oncc133=-0.6
<region>
sample=samples/tone.wav
"#,
        );

        let regions = parse_soundfont(&sfz_path).unwrap();

        assert_eq!(regions.len(), 1);
        // 1.0 + (-0.6 * 0.5)
        assert!(
            (regions[0].ampeg_envelope.ampeg_decay - 0.7).abs() < 1e-6,
            "extended-CC contribution was not folded into the base: {}",
            regions[0].ampeg_envelope.ampeg_decay
        );
        assert!(
            regions[0].ampeg_decay_oncc.is_empty(),
            "CC >= 128 must not reach the runtime list: {:?}",
            regions[0].ampeg_decay_oncc
        );
    }

    /// The control: an ordinary CC keeps BOTH halves, so the guard above
    /// cannot be widened into "extended CCs are just dropped".
    #[test]
    fn aria_oncc_below_128_bakes_and_binds() {
        let dir = create_temp_dir("oncc-ordinary");
        let sfz_path = dir.join("instrument.sfz");
        let sample_path = dir.join("samples").join("tone.wav");

        write(&sample_path, "");
        write(
            &sfz_path,
            r#"
<control>
set_hdcc72=0.5
<group>
ampeg_decay=1.0
ampeg_decay_oncc72=-0.6
<region>
sample=samples/tone.wav
"#,
        );

        let regions = parse_soundfont(&sfz_path).unwrap();

        assert_eq!(regions.len(), 1);
        assert!((regions[0].ampeg_envelope.ampeg_decay - 0.7).abs() < 1e-6);
        assert_eq!(regions[0].ampeg_decay_oncc.len(), 1);
        let (cc, value, cc_init) = regions[0].ampeg_decay_oncc[0];
        assert_eq!(cc, 72);
        assert!((value - -0.6).abs() < 1e-6);
        assert!((cc_init - 0.5).abs() < 1e-6);
    }

    /// MOVE FORK / 2026-12-15: parse `body` (one or more headers ending
    /// in a single region using samples/tone.wav) and resolve its loop
    /// against an embedded loop of (100, 900).
    fn resolve_with_embedded(label: &str, body: &str, embedded: Option<(u32, u32)>) -> ResolvedLoop {
        let dir = create_temp_dir(label);
        let sfz_path = dir.join("instrument.sfz");
        write(&dir.join("samples").join("tone.wav"), "");
        write(&sfz_path, body);
        let regions = parse_soundfont(&sfz_path).unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(regions.len(), 1);
        regions[0].resolve_loop(embedded)
    }

    const EMB: Option<(u32, u32)> = Some((100, 900));

    fn lp(mode: LoopMode, start: u32, end: u32, from_embedded: bool) -> ResolvedLoop {
        ResolvedLoop { mode, start, end, from_embedded }
    }

    #[test]
    fn loop_unset_with_embedded_loop_defaults_to_continuous() {
        let r = resolve_with_embedded("loop-default", "<region> sample=samples/tone.wav\n", EMB);
        assert_eq!(r, lp(LoopMode::LoopContinuous, 100, 900, true));
    }

    #[test]
    fn loop_unset_without_embedded_loop_is_unchanged() {
        let r = resolve_with_embedded("loop-none", "<region> sample=samples/tone.wav\n", None);
        assert_eq!(r, lp(LoopMode::NoLoop, 0, 0, false));
    }

    #[test]
    fn explicit_no_loop_and_one_shot_disable_embedded_loop() {
        for mode in ["no_loop", "one_shot"] {
            let r = resolve_with_embedded(
                "loop-off",
                &format!("<region> sample=samples/tone.wav loop_mode={mode}\n"),
                EMB,
            );
            assert!(!r.from_embedded, "{mode}");
            assert!(matches!(r.mode, LoopMode::NoLoop | LoopMode::OneShot), "{mode}");
        }
    }

    #[test]
    fn fully_explicit_loop_ignores_embedded_loop() {
        let body = "<region> sample=samples/tone.wav loop_mode=loop_sustain loop_start=10 loop_end=20\n";
        let r = resolve_with_embedded("loop-explicit", body, EMB);
        assert_eq!(r, lp(LoopMode::LoopSustain, 10, 20, false));
        // And it is what the region resolved to before embedded loops.
        assert_eq!(r, resolve_with_embedded("loop-explicit-none", body, None));
    }

    #[test]
    fn explicit_mode_takes_unset_points_from_embedded_loop() {
        let r = resolve_with_embedded(
            "loop-mode-only",
            "<region> sample=samples/tone.wav loop_mode=loop_sustain\n",
            EMB,
        );
        assert_eq!(r, lp(LoopMode::LoopSustain, 100, 900, true));
        let r = resolve_with_embedded(
            "loop-mode-start",
            "<region> sample=samples/tone.wav loop_mode=loop_continuous loop_start=300\n",
            EMB,
        );
        assert_eq!(r, lp(LoopMode::LoopContinuous, 300, 900, true));
        let r = resolve_with_embedded(
            "loop-mode-end",
            "<region> sample=samples/tone.wav loop_mode=loop_continuous loop_end=500\n",
            EMB,
        );
        assert_eq!(r, lp(LoopMode::LoopContinuous, 100, 500, true));
    }

    /// sfizz: points without a mode loop (continuous) only when the
    /// sample has a loop of its own; otherwise the mode stays no_loop.
    #[test]
    fn points_without_mode_follow_sfizz() {
        let body = "<region> sample=samples/tone.wav loop_start=0 loop_end=46057\n";
        let r = resolve_with_embedded("loop-points-noemb", body, None);
        assert_eq!(r, lp(LoopMode::NoLoop, 0, 46057, false));
        let r = resolve_with_embedded("loop-points-emb", body, EMB);
        assert_eq!(r, lp(LoopMode::LoopContinuous, 0, 46057, true));
        // One point set: the other comes from the file.
        let r = resolve_with_embedded(
            "loop-start-only",
            "<region> sample=samples/tone.wav loop_start=200\n",
            EMB,
        );
        assert_eq!(r, lp(LoopMode::LoopContinuous, 200, 900, true));
    }

    #[test]
    fn crossed_explicit_and_embedded_points_do_not_loop() {
        let r = resolve_with_embedded(
            "loop-crossed",
            "<region> sample=samples/tone.wav loop_start=950\n",
            EMB,
        );
        assert_eq!(r.mode, LoopMode::NoLoop);
    }

    #[test]
    fn inherited_loop_opcodes_count_as_explicit() {
        for header in ["global", "master", "group"] {
            let r = resolve_with_embedded(
                "loop-inherit-off",
                &format!("<{header}> loop_mode=no_loop\n<region> sample=samples/tone.wav\n"),
                EMB,
            );
            assert_eq!(r, lp(LoopMode::NoLoop, 0, 0, false), "{header}");
            let r = resolve_with_embedded(
                "loop-inherit-end",
                &format!("<{header}> loop_end=400\n<region> sample=samples/tone.wav\n"),
                EMB,
            );
            assert_eq!(r, lp(LoopMode::LoopContinuous, 100, 400, true), "{header}");
        }
        // A sibling group's setting does not leak into the next group.
        let r = resolve_with_embedded(
            "loop-sibling",
            "<group> loop_mode=no_loop\n<group>\n<region> sample=samples/tone.wav\n",
            EMB,
        );
        assert_eq!(r, lp(LoopMode::LoopContinuous, 100, 900, true));
    }

    #[test]
    fn loopmode_alias_counts_as_explicit() {
        let r = resolve_with_embedded(
            "loop-alias",
            "<region> sample=samples/tone.wav loopmode=one_shot\n",
            EMB,
        );
        assert_eq!(r, lp(LoopMode::OneShot, 0, 0, false));
    }

    #[test]
    fn release_trigger_without_mode_ignores_embedded_loop() {
        let r = resolve_with_embedded(
            "loop-release",
            "<region> sample=samples/tone.wav trigger=release\n",
            EMB,
        );
        assert_eq!(r, lp(LoopMode::NoLoop, 0, 0, false));
        // An explicit looping mode still takes the file's points.
        let r = resolve_with_embedded(
            "loop-release-mode",
            "<region> sample=samples/tone.wav trigger=release loop_mode=loop_continuous\n",
            EMB,
        );
        assert_eq!(r, lp(LoopMode::LoopContinuous, 100, 900, true));
    }

    /// Live (non-ampeg) `_oncc` bases have no static bake at all, so an
    /// extended CC there is dropped outright rather than half-applied.
    #[test]
    fn live_oncc_above_127_is_dropped() {
        let dir = create_temp_dir("oncc-live-extended");
        let sfz_path = dir.join("instrument.sfz");
        let sample_path = dir.join("samples").join("tone.wav");

        write(&sample_path, "");
        write(
            &sfz_path,
            r#"
<control>
set_hdcc133=0.5
<group>
volume_oncc133=6
pan_oncc133=50
<region>
sample=samples/tone.wav
"#,
        );

        let regions = parse_soundfont(&sfz_path).unwrap();

        assert_eq!(regions.len(), 1);
        assert!(regions[0].volume_oncc.is_empty());
        assert!(regions[0].pan_oncc.is_empty());
    }
}
