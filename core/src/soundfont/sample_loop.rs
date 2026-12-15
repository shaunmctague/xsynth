//! MOVE FORK / 2026-12-15: loop points embedded in sample files.
//!
//! The SFZ spec defaults `loop_mode` to `loop_continuous` when the sample
//! has a loop, and `loop_start` / `loop_end` to that loop. This module
//! reads it once per sample at load time (never on the audio thread),
//! always from the original WAV / FLAC -- an `.x44c` cache holds audio
//! only.
//!
//! Sources, first match wins:
//!   - WAV: the first loop of the RIFF `smpl` chunk.
//!   - FLAC: a `smpl` chunk carried in an APPLICATION `riff` block (what
//!     `flac --keep-foreign-metadata` writes, and what sfizz reads); else
//!     Vorbis comments `LOOP_START`/`LOOPSTART` with `LOOP_END`/`LOOPEND`
//!     (inclusive, as `smpl`) or `LOOP_LENGTH`/`LOOPLENGTH`.
//!
//! Points are source frames with an inclusive end, like SFZ `loop_end`.
//! The end is clamped to the last frame and a loop must satisfy
//! start < end, else the sample counts as having no loop.

use std::{
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

/// Largest `smpl` chunk prefix we read: the 36-byte header + one loop.
const SMPL_FIRST_LOOP_BYTES: usize = 36 + 24;
/// Vorbis comment blocks bigger than this are skipped (cover art lives
/// in PICTURE blocks; real comment blocks are a few hundred bytes).
const MAX_VORBIS_BLOCK: usize = 1 << 20;

/// First embedded loop of the sample at `path`, as (start, end) in
/// source frames, end inclusive. None when the file has no usable loop,
/// isn't a WAV / FLAC, or can't be read.
pub(crate) fn read_embedded_loop(path: &Path) -> Option<(u32, u32)> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let mut r = BufReader::new(File::open(path).ok()?);
    match ext.as_str() {
        "wav" | "wave" => wav_loop(&mut r).ok().flatten(),
        "flac" => flac_loop(&mut r).ok().flatten(),
        _ => None,
    }
}

/// First loop of a `smpl` chunk body (the bytes after the 8-byte chunk
/// header) as raw (start, end). The end is inclusive per the RIFF spec.
/// None when it declares no loops or is too short to hold one. The loop
/// type is ignored: like sfizz, forward / alternating / backward loops
/// all play forward.
pub(crate) fn parse_smpl_chunk(body: &[u8]) -> Option<(u32, u32)> {
    if body.len() < SMPL_FIRST_LOOP_BYTES {
        return None;
    }
    let u32_at = |i: usize| u32::from_le_bytes([body[i], body[i + 1], body[i + 2], body[i + 3]]);
    let num_loops = u32_at(28);
    if num_loops == 0 {
        return None;
    }
    // Loop record: cue id, type, start, end, fraction, play count.
    Some((u32_at(36 + 8), u32_at(36 + 12)))
}

/// Validate a raw (start, end-inclusive) loop against the sample length.
/// `total_frames` None means unknown (no clamp).
fn validate(raw: (u64, u64), total_frames: Option<u64>) -> Option<(u32, u32)> {
    let (start, mut end) = raw;
    if let Some(total) = total_frames {
        if total == 0 {
            return None;
        }
        end = end.min(total - 1);
    }
    if start >= end || end > u32::MAX as u64 {
        return None;
    }
    Some((start as u32, end as u32))
}

fn read_tag<R: Read>(r: &mut R) -> io::Result<[u8; 4]> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn read_u32_le<R: Read>(r: &mut R) -> io::Result<u32> {
    Ok(u32::from_le_bytes(read_tag(r)?))
}

fn read_prefix<R: Read>(r: &mut R, len: usize, cap: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; len.min(cap)];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

/// Embedded loop of a RIFF/WAVE stream. Walks chunk headers only, so
/// the `data` chunk is skipped with a seek, not read.
pub(crate) fn wav_loop<R: Read + Seek>(r: &mut R) -> io::Result<Option<(u32, u32)>> {
    if &read_tag(r)? != b"RIFF" {
        return Ok(None);
    }
    let _riff_size = read_u32_le(r)?;
    if &read_tag(r)? != b"WAVE" {
        return Ok(None);
    }
    let mut block_align: Option<u64> = None;
    let mut data_bytes: Option<u64> = None;
    let mut smpl: Option<(u32, u32)> = None;
    loop {
        let tag = match read_tag(r) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        };
        let size = match read_u32_le(r) {
            Ok(s) => s as u64,
            Err(_) => break,
        };
        // RIFF chunks are word-aligned.
        let padded = size + (size & 1);
        let mut consumed = 0u64;
        match &tag {
            b"fmt " if size >= 16 => {
                let fmt = read_prefix(r, 16, 16)?;
                consumed = 16;
                let align = u16::from_le_bytes([fmt[12], fmt[13]]) as u64;
                if align > 0 {
                    block_align = Some(align);
                }
            }
            b"data" => data_bytes = Some(size),
            b"smpl" if smpl.is_none() => {
                let body = read_prefix(r, size as usize, SMPL_FIRST_LOOP_BYTES)?;
                consumed = body.len() as u64;
                smpl = parse_smpl_chunk(&body);
            }
            _ => {}
        }
        r.seek(SeekFrom::Current((padded - consumed) as i64))?;
    }
    let Some(raw) = smpl else { return Ok(None) };
    let total = match (data_bytes, block_align) {
        (Some(d), Some(a)) => Some(d / a),
        _ => None,
    };
    Ok(validate((raw.0 as u64, raw.1 as u64), total))
}

/// Embedded loop of a FLAC stream: `riff`/`smpl` APPLICATION block,
/// else Vorbis loop comments. Reads metadata blocks only.
pub(crate) fn flac_loop<R: Read + Seek>(r: &mut R) -> io::Result<Option<(u32, u32)>> {
    let mut magic = read_tag(r)?;
    if &magic[..3] == b"ID3" {
        // ID3v2 prefix: 10-byte header, syncsafe size, optional footer.
        let mut rest = [0u8; 6];
        r.read_exact(&mut rest)?;
        let size = rest[2..6]
            .iter()
            .fold(0u64, |acc, &b| (acc << 7) | (b & 0x7f) as u64);
        let footer = if rest[1] & 0x10 != 0 { 10 } else { 0 };
        r.seek(SeekFrom::Current((size + footer) as i64))?;
        magic = read_tag(r)?;
    }
    if &magic != b"fLaC" {
        return Ok(None);
    }
    let mut total: Option<u64> = None;
    let mut smpl: Option<(u32, u32)> = None;
    let mut vorbis: Option<(u64, u64)> = None;
    loop {
        let hdr = read_tag(r)?;
        let last = hdr[0] & 0x80 != 0;
        let block_type = hdr[0] & 0x7f;
        let len = u32::from_be_bytes([0, hdr[1], hdr[2], hdr[3]]) as usize;
        let mut consumed = 0usize;
        match block_type {
            0 if len >= 18 => {
                let si = read_prefix(r, 18, 18)?;
                consumed = 18;
                // 36-bit total samples at bits 108..144 of STREAMINFO.
                let n = ((si[13] as u64 & 0x0f) << 32)
                    | u32::from_be_bytes([si[14], si[15], si[16], si[17]]) as u64;
                if n > 0 {
                    total = Some(n);
                }
            }
            2 if len >= 12 && smpl.is_none() => {
                // APPLICATION: 4-byte id, then (for `riff`) one RIFF chunk.
                let head = read_prefix(r, 12, 12)?;
                consumed = 12;
                if &head[0..4] == b"riff" && &head[4..8] == b"smpl" {
                    let chunk = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
                    let body_len = chunk.min(len - 12);
                    let body = read_prefix(r, body_len, SMPL_FIRST_LOOP_BYTES)?;
                    consumed += body.len();
                    smpl = parse_smpl_chunk(&body);
                }
            }
            4 if len <= MAX_VORBIS_BLOCK && vorbis.is_none() => {
                let body = read_prefix(r, len, len)?;
                consumed = len;
                vorbis = parse_vorbis_loop(&body);
            }
            _ => {}
        }
        r.seek(SeekFrom::Current((len - consumed) as i64))?;
        if last {
            break;
        }
    }
    let raw = match (smpl, vorbis) {
        (Some((s, e)), _) => (s as u64, e as u64),
        (None, Some(v)) => v,
        (None, None) => return Ok(None),
    };
    Ok(validate(raw, total))
}

/// Loop from a Vorbis comment block body: (start, end-inclusive).
pub(crate) fn parse_vorbis_loop(body: &[u8]) -> Option<(u64, u64)> {
    let mut pos = 0usize;
    let next_u32 = |pos: &mut usize| -> Option<usize> {
        let b = body.get(*pos..*pos + 4)?;
        *pos += 4;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let vendor_len = next_u32(&mut pos)?;
    pos = pos.checked_add(vendor_len)?;
    let count = next_u32(&mut pos)?;
    let (mut start, mut end, mut length) = (None, None, None);
    for _ in 0..count {
        let len = next_u32(&mut pos)?;
        let comment = body.get(pos..pos.checked_add(len)?)?;
        pos += len;
        let Ok(comment) = std::str::from_utf8(comment) else { continue };
        let Some((key, value)) = comment.split_once('=') else { continue };
        let Ok(value) = value.trim().parse::<u64>() else { continue };
        match key.trim().to_ascii_uppercase().as_str() {
            "LOOP_START" | "LOOPSTART" => start = Some(value),
            "LOOP_END" | "LOOPEND" => end = Some(value),
            "LOOP_LENGTH" | "LOOPLENGTH" => length = Some(value),
            _ => {}
        }
    }
    let start = start?;
    let end = match (end, length) {
        (Some(e), _) => e,
        (None, Some(l)) if l > 0 => start + l - 1,
        _ => return None,
    };
    Some((start, end))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Cursor;

    /// `smpl` chunk body with the given loops (start, end-inclusive).
    pub(crate) fn smpl_body(loops: &[(u32, u32)]) -> Vec<u8> {
        let mut b = Vec::new();
        for v in [0u32, 0, 22675, 60, 0, 0, 0, loops.len() as u32, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for &(s, e) in loops {
            for v in [0u32, 0, s, e, 0, 0] {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        b
    }

    fn chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut c = tag.to_vec();
        c.extend_from_slice(&(body.len() as u32).to_le_bytes());
        c.extend_from_slice(body);
        if body.len() & 1 == 1 {
            c.push(0);
        }
        c
    }

    /// Mono 16-bit WAV with `frames` frames, extra chunks after `data`.
    pub(crate) fn wav_bytes(frames: u32, extra: &[Vec<u8>]) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
        fmt.extend_from_slice(&1u16.to_le_bytes()); // mono
        fmt.extend_from_slice(&44100u32.to_le_bytes());
        fmt.extend_from_slice(&(44100u32 * 2).to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes()); // block align
        fmt.extend_from_slice(&16u16.to_le_bytes());
        let mut body = b"WAVE".to_vec();
        body.extend(chunk(b"fmt ", &fmt));
        body.extend(chunk(b"data", &vec![0u8; frames as usize * 2]));
        for c in extra {
            body.extend_from_slice(c);
        }
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend(body);
        out
    }

    pub(crate) fn wav_with_loop(frames: u32, lp: Option<(u32, u32)>) -> Vec<u8> {
        match lp {
            Some(l) => wav_bytes(frames, &[chunk(b"smpl", &smpl_body(&[l]))]),
            None => wav_bytes(frames, &[]),
        }
    }

    fn flac_block(kind: u8, last: bool, body: &[u8]) -> Vec<u8> {
        let len = body.len() as u32;
        let mut b = vec![kind | if last { 0x80 } else { 0 }];
        b.extend_from_slice(&len.to_be_bytes()[1..]);
        b.extend_from_slice(body);
        b
    }

    fn streaminfo(total: u64) -> Vec<u8> {
        let mut si = vec![0u8; 34];
        si[10] = 0x0a; // 44100 Hz, upper bits; irrelevant to the parser
        si[13] = ((total >> 32) & 0x0f) as u8;
        si[14..18].copy_from_slice(&(total as u32).to_be_bytes());
        si
    }

    fn riff_app(chunk_tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut b = b"riff".to_vec();
        b.extend(chunk(chunk_tag, body));
        b
    }

    fn vorbis(comments: &[&str]) -> Vec<u8> {
        let vendor = b"test";
        let mut b = (vendor.len() as u32).to_le_bytes().to_vec();
        b.extend_from_slice(vendor);
        b.extend_from_slice(&(comments.len() as u32).to_le_bytes());
        for c in comments {
            b.extend_from_slice(&(c.len() as u32).to_le_bytes());
            b.extend_from_slice(c.as_bytes());
        }
        b
    }

    /// FLAC metadata (no audio frames -- the parser never reads them),
    /// laid out the way `flac --keep-foreign-metadata` writes a WAV's
    /// chunks: one APPLICATION `riff` block per chunk.
    fn flac_bytes(total: u64, blocks: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut out = b"fLaC".to_vec();
        out.extend(flac_block(0, blocks.is_empty(), &streaminfo(total)));
        for (i, (kind, body)) in blocks.iter().enumerate() {
            out.extend(flac_block(*kind, i + 1 == blocks.len(), body));
        }
        out
    }

    #[test]
    fn smpl_chunk_first_loop_end_inclusive() {
        assert_eq!(parse_smpl_chunk(&smpl_body(&[(71, 24822)])), Some((71, 24822)));
        // Only the first loop is used.
        assert_eq!(
            parse_smpl_chunk(&smpl_body(&[(10, 20), (30, 40)])),
            Some((10, 20))
        );
    }

    #[test]
    fn smpl_chunk_without_loops_is_none() {
        // Serum's Cimbasso FLACs carry exactly this: smpl, 0 loops.
        assert_eq!(parse_smpl_chunk(&smpl_body(&[])), None);
        // Declares a loop but is truncated before it.
        let mut b = smpl_body(&[(1, 2)]);
        b.truncate(50);
        assert_eq!(parse_smpl_chunk(&b), None);
    }

    #[test]
    fn wav_smpl_after_data_is_found() {
        let wav = wav_with_loop(24828, Some((71, 24822)));
        assert_eq!(wav_loop(&mut Cursor::new(wav)).unwrap(), Some((71, 24822)));
    }

    #[test]
    fn wav_without_smpl_is_none() {
        let wav = wav_with_loop(1000, None);
        assert_eq!(wav_loop(&mut Cursor::new(wav)).unwrap(), None);
    }

    #[test]
    fn wav_odd_chunk_padding_and_unknown_chunks_are_skipped() {
        let wav = wav_bytes(
            1000,
            &[chunk(b"junk", b"odd"), chunk(b"smpl", &smpl_body(&[(5, 900)]))],
        );
        assert_eq!(wav_loop(&mut Cursor::new(wav)).unwrap(), Some((5, 900)));
    }

    #[test]
    fn wav_loop_end_is_clamped_and_degenerate_loops_dropped() {
        let past_end = wav_with_loop(1000, Some((10, 5000)));
        assert_eq!(wav_loop(&mut Cursor::new(past_end)).unwrap(), Some((10, 999)));
        let empty = wav_with_loop(1000, Some((500, 500)));
        assert_eq!(wav_loop(&mut Cursor::new(empty)).unwrap(), None);
        let start_past_end = wav_with_loop(1000, Some((1500, 2000)));
        assert_eq!(wav_loop(&mut Cursor::new(start_past_end)).unwrap(), None);
    }

    #[test]
    fn flac_riff_smpl_application_block() {
        let flac = flac_bytes(
            500_000,
            &[
                (2, b"riffRIFF\x00\x00\x00\x00WAVE".to_vec()),
                (2, riff_app(b"fmt ", &[0u8; 16])),
                (2, riff_app(b"data", &[])),
                (2, riff_app(b"smpl", &smpl_body(&[(155080, 496359)]))),
                (1, vec![0u8; 64]), // padding
            ],
        );
        assert_eq!(flac_loop(&mut Cursor::new(flac)).unwrap(), Some((155080, 496359)));
    }

    #[test]
    fn flac_smpl_with_zero_loops_has_no_loop() {
        let flac = flac_bytes(117023, &[(2, riff_app(b"smpl", &smpl_body(&[])))]);
        assert_eq!(flac_loop(&mut Cursor::new(flac)).unwrap(), None);
    }

    #[test]
    fn flac_vorbis_loop_start_end() {
        let flac = flac_bytes(500_000, &[(4, vorbis(&["TITLE=x", "loop_start=164291", "loop_end=495445"]))]);
        assert_eq!(flac_loop(&mut Cursor::new(flac)).unwrap(), Some((164291, 495445)));
    }

    #[test]
    fn flac_vorbis_loopstart_looplength() {
        let flac = flac_bytes(10_000, &[(4, vorbis(&["LOOPSTART=100", "LOOPLENGTH=400"]))]);
        assert_eq!(flac_loop(&mut Cursor::new(flac)).unwrap(), Some((100, 499)));
    }

    #[test]
    fn flac_vorbis_needs_both_points() {
        let flac = flac_bytes(10_000, &[(4, vorbis(&["LOOPSTART=100"]))]);
        assert_eq!(flac_loop(&mut Cursor::new(flac)).unwrap(), None);
    }

    #[test]
    fn flac_smpl_wins_over_vorbis() {
        let flac = flac_bytes(
            10_000,
            &[
                (4, vorbis(&["LOOP_START=1", "LOOP_END=2000"])),
                (2, riff_app(b"smpl", &smpl_body(&[(300, 600)]))),
            ],
        );
        assert_eq!(flac_loop(&mut Cursor::new(flac)).unwrap(), Some((300, 600)));
    }

    #[test]
    fn flac_without_loop_metadata_is_none() {
        let flac = flac_bytes(10_000, &[(4, vorbis(&["TITLE=x"]))]);
        assert_eq!(flac_loop(&mut Cursor::new(flac)).unwrap(), None);
        assert_eq!(flac_loop(&mut Cursor::new(b"RIFF....".to_vec())).unwrap(), None);
    }

    #[test]
    fn read_embedded_loop_dispatches_on_extension() {
        let dir = std::env::temp_dir().join(format!("xsynth-sample-loop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("a.WAV");
        std::fs::write(&wav, wav_with_loop(1000, Some((10, 900)))).unwrap();
        assert_eq!(read_embedded_loop(&wav), Some((10, 900)));
        let other = dir.join("a.aif");
        std::fs::write(&other, wav_with_loop(1000, Some((10, 900)))).unwrap();
        assert_eq!(read_embedded_loop(&other), None);
        assert_eq!(read_embedded_loop(&dir.join("missing.wav")), None);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
