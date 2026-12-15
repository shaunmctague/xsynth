use crate::{helpers::FREQS, voice::EnvelopeDescriptor};
use std::path::PathBuf;
use xsynth_soundfonts::sfz::{AmpegEnvelopeParams, RegionParams, ResolvedLoop};
use xsynth_soundfonts::{convert_sample_index, LoopMode};

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct SampleCache {
    pub(super) path: PathBuf,
}

impl SampleCache {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

pub(super) fn get_speed_mult_from_keys(key: u8, base_key: u8) -> f32 {
    let base_freq = FREQS[base_key as usize];
    let freq = FREQS[key as usize];
    freq / base_freq
}

pub(super) fn key_vel_to_index(key: u8, vel: u8) -> usize {
    (key as usize) * 128 + (vel as usize)
}

pub(super) fn cents_factor(cents: f32) -> f32 {
    2.0f32.powf(cents / 1200.0)
}

pub(super) fn sample_cache_from_region_params(region_params: &RegionParams) -> SampleCache {
    SampleCache::new(region_params.sample_path.clone())
}

/// MOVE FORK / 2026-12-15: a region's loop in the frames its voice
/// indexes. See `region_loop_frames`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct RegionLoopFrames {
    pub(super) mode: LoopMode,
    pub(super) start: u32,
    pub(super) end: u32,
}

/// MOVE FORK / 2026-12-15: convert a resolved SFZ loop (source frames)
/// into LoopParams frames.
///
/// Loops entirely from the SFZ keep the historical conversion bit for
/// bit: no loop when start == end, points converted source rate ->
/// output rate.
///
/// Loops that take anything from the sample file are converted to
/// `data_rate`, the rate of the buffer the voice indexes (the output rate
/// for heap / `.x44c` data, the file's own rate for direct WAV / FLAC
/// streaming), and the end is clamped to the buffer. Converting those to
/// the output rate as well would put an EMU sample's loop end past the
/// end of a 33380 Hz file and play silence every cycle. When the data
/// is at the output rate the two conversions agree.
pub(super) fn region_loop_frames(
    resolved: &ResolvedLoop,
    src_rate: u32,
    data_rate: u32,
    data_frames: Option<usize>,
    output_rate: u32,
) -> RegionLoopFrames {
    if !resolved.from_embedded {
        return RegionLoopFrames {
            mode: if resolved.start == resolved.end {
                LoopMode::NoLoop
            } else {
                resolved.mode
            },
            start: convert_sample_index(resolved.start, src_rate, output_rate),
            end: convert_sample_index(resolved.end, src_rate, output_rate),
        };
    }
    let mut start = convert_sample_index(resolved.start, src_rate, data_rate);
    let mut end = convert_sample_index(resolved.end, src_rate, data_rate);
    if let Some(frames) = data_frames {
        let last = frames.saturating_sub(1) as u32;
        start = start.min(last);
        end = end.min(last);
    }
    let mode = if start < end { resolved.mode } else { LoopMode::NoLoop };
    RegionLoopFrames { mode, start, end }
}

pub(super) fn envelope_descriptor_from_region_params(
    region_params: &AmpegEnvelopeParams,
) -> EnvelopeDescriptor {
    let env = region_params;
    EnvelopeDescriptor {
        start_percent: env.ampeg_start / 100.0,
        delay: env.ampeg_delay,
        attack: env.ampeg_attack,
        hold: env.ampeg_hold,
        decay: env.ampeg_decay,
        sustain_percent: env.ampeg_sustain / 100.0,
        release: env.ampeg_release,
    }
}
