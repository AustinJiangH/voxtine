//! Helpers shared between every Chatterbox-family architecture.
//!
//! Both `chatterbox::turbo` (the original English-only Turbo
//! engine) and `chatterbox_mtl` (the multilingual sibling we ship
//! under a separate parent module) want the same handful of pure-Rust
//! helpers: `punc_norm`, `apply_repetition_penalty`, `argmax`,
//! `split_sentences`, `collapse_whitespace`. Pulling them into one
//! module keeps each engine's `mod.rs` focused on the wire-format
//! deviations (input names, KV-cache shape, decoder input layout)
//! rather than re-stating identical text-prep code.
//!
//! Keep this file pure-Rust + dependency-free — no `ort`, no
//! tokenizers, no model paths. The point is that the same helpers
//! work whether you're running Turbo or Multilingual, and a future
//! Bark / XTTS sibling can reuse them too without picking up arch
//! gunk.
//!
//! These helpers are `pub(crate)` so engines elsewhere in
//! `inference::architectures` can pull them in without leaking to
//! library consumers.

#![cfg(any(feature = "arch-chatterbox", feature = "arch-chatterbox-mtl"))]

/// Trim whitespace, capitalise the first character, ensure the string
/// ends with terminal punctuation (`.`, `!`, or `?`), and collapse
/// internal runs of whitespace to single spaces. Mirrors Resemble's
/// `tts_turbo.py::punc_norm` so the LM sees inputs in the same shape
/// the upstream code would have produced.
pub(crate) fn punc_norm(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // Capitalise the first character if it's a lowercase letter.
    let mut chars = trimmed.chars();
    let first = chars.next().expect("non-empty after trim");
    let mut out = String::with_capacity(trimmed.len() + 1);
    if first.is_lowercase() {
        out.extend(first.to_uppercase());
    } else {
        out.push(first);
    }
    out.extend(chars);

    // Append a period if the last char isn't terminal punctuation.
    let last = out.chars().last().expect("non-empty out");
    if !matches!(last, '.' | '!' | '?') {
        out.push('.');
    }

    // Collapse internal whitespace runs to a single ASCII space.
    collapse_whitespace(&out)
}

/// `re.sub(r"\s+", " ", s)` equivalent. Avoids pulling in `regex`
/// just for this — `punc_norm` is the only call site today, but the
/// helper is `pub(crate)` so other arches that want the same
/// behaviour can reuse it.
pub(crate) fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

/// HuggingFace-convention repetition penalty. For each token already
/// emitted, divide the corresponding logit by `penalty` if it's
/// positive, multiply if it's non-positive. Mutates in place.
///
/// Walks the unique set of generated tokens — if two indices map to
/// the same logit slot we only adjust once (HF's reference doesn't
/// double-apply). Negative tokens and tokens past `logits.len()` are
/// silently skipped so callers don't have to pre-filter.
pub(crate) fn apply_repetition_penalty(logits: &mut [f32], generated: &[i64], penalty: f32) {
    if penalty == 1.0 || generated.is_empty() {
        return;
    }
    let mut seen = std::collections::HashSet::with_capacity(generated.len());
    for &tok in generated {
        if tok < 0 {
            continue;
        }
        let i = tok as usize;
        if i >= logits.len() {
            continue;
        }
        if !seen.insert(i) {
            continue;
        }
        logits[i] = if logits[i] > 0.0 {
            logits[i] / penalty
        } else {
            logits[i] * penalty
        };
    }
}

/// Greedy argmax over a vector of logits. Returns the index of the
/// largest entry. Ties pick the first index; an empty input returns
/// `0` (callers should guard against that case before sampling).
pub(crate) fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best
}

/// Phrase-level split copied verbatim from Kokoro / Piper so every
/// TTS adapter feels identical from the orchestrator's perspective.
/// Splits on `.!?;:,` + CJK equivalents, force-splits any chunk over
/// `max_chars` at a whitespace boundary.
///
/// Returns string slices borrowed from the input — caller is responsible
/// for keeping `text` alive for the result's lifetime. The slices are
/// already trimmed of leading/trailing whitespace.
pub(crate) fn split_sentences(text: &str, max_chars: usize) -> Vec<&str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let is_break = |c: char| {
        matches!(
            c,
            '.' | '!'
                | '?'
                | ';'
                | ':'
                | ','
                | '。'
                | '！'
                | '？'
                | '；'
                | '，'
                | '、'
        )
    };

    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if is_break(ch) {
            let end = idx + ch.len_utf8();
            let piece = text[start..end].trim();
            if !piece.is_empty() {
                out.push(piece);
            }
            start = end;
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    if out.is_empty() {
        out.push(trimmed);
    }

    let mut result: Vec<&str> = Vec::with_capacity(out.len());
    for chunk in out {
        let mut remaining = chunk;
        while remaining.chars().count() > max_chars {
            let byte_cap = remaining
                .char_indices()
                .nth(max_chars)
                .map_or(remaining.len(), |(i, _)| i);
            let slice = &remaining[..byte_cap];
            let split_at = slice.rfind(char::is_whitespace).unwrap_or(byte_cap);
            let (head, tail) = remaining.split_at(split_at);
            let head = head.trim();
            if !head.is_empty() {
                result.push(head);
            }
            remaining = tail.trim_start();
        }
        let remaining = remaining.trim();
        if !remaining.is_empty() {
            result.push(remaining);
        }
    }
    result
}

/// Truncate a string to `n` characters with a trailing ellipsis when
/// it had to be cut. Used by both engines' `tracing::debug!` lines so
/// long synthesis inputs don't blow up log readability.
pub(crate) fn preview(text: &str, n: usize) -> String {
    let mut s: String = text.chars().take(n).collect();
    if text.chars().count() > n {
        s.push('…');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- punc_norm --------------------------------------------------

    #[test]
    fn punc_norm_empty_is_empty() {
        assert_eq!(punc_norm(""), "");
        assert_eq!(punc_norm("   "), "");
        assert_eq!(punc_norm("\t\n\r"), "");
    }

    #[test]
    fn punc_norm_capitalises_first_letter() {
        assert_eq!(punc_norm("hello world."), "Hello world.");
    }

    #[test]
    fn punc_norm_leaves_already_capital_alone() {
        assert_eq!(punc_norm("Hello world."), "Hello world.");
    }

    #[test]
    fn punc_norm_appends_period_when_no_terminator() {
        assert_eq!(punc_norm("hello world"), "Hello world.");
    }

    #[test]
    fn punc_norm_keeps_existing_terminators() {
        assert_eq!(punc_norm("Hello world?"), "Hello world?");
        assert_eq!(punc_norm("Wow!"), "Wow!");
        assert_eq!(punc_norm("yes."), "Yes.");
    }

    #[test]
    fn punc_norm_collapses_whitespace_runs() {
        assert_eq!(
            punc_norm("hello   there   world"),
            "Hello there world."
        );
        assert_eq!(punc_norm("a\t\nb"), "A b.");
    }

    #[test]
    fn punc_norm_handles_first_char_already_terminal() {
        // Pathological — just verify we don't crash.
        assert_eq!(punc_norm("?"), "?");
    }

    // ---- collapse_whitespace ---------------------------------------

    #[test]
    fn collapse_whitespace_collapses_runs() {
        assert_eq!(collapse_whitespace("a   b\t\tc"), "a b c");
    }

    #[test]
    fn collapse_whitespace_preserves_leading_trailing_ws_collapsed() {
        // Leading + trailing runs both collapse to single spaces; the
        // helper is not a trim().
        assert_eq!(collapse_whitespace("   x   "), " x ");
    }

    // ---- apply_repetition_penalty -----------------------------------

    #[test]
    fn rep_penalty_divides_positive_logits() {
        let mut logits = vec![2.0f32, 1.0, 4.0];
        apply_repetition_penalty(&mut logits, &[0, 2], 2.0);
        assert!((logits[0] - 1.0).abs() < 1e-6, "logits[0] = {}", logits[0]);
        assert!((logits[1] - 1.0).abs() < 1e-6, "logits[1] untouched");
        assert!((logits[2] - 2.0).abs() < 1e-6, "logits[2] = {}", logits[2]);
    }

    #[test]
    fn rep_penalty_multiplies_non_positive_logits() {
        let mut logits = vec![-2.0f32, 0.0, 1.0];
        apply_repetition_penalty(&mut logits, &[0, 1], 2.0);
        assert!((logits[0] - -4.0).abs() < 1e-6);
        // 0.0 is non-positive: 0.0 * 2.0 = 0.0 — still zero.
        assert!(logits[1].abs() < 1e-6);
        assert!((logits[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rep_penalty_does_not_double_apply() {
        let mut logits = vec![4.0f32];
        apply_repetition_penalty(&mut logits, &[0, 0, 0], 2.0);
        assert!(
            (logits[0] - 2.0).abs() < 1e-6,
            "expected single application: got {}",
            logits[0]
        );
    }

    #[test]
    fn rep_penalty_no_op_when_penalty_one() {
        let original = vec![1.0f32, -1.0, 0.5];
        let mut logits = original.clone();
        apply_repetition_penalty(&mut logits, &[0, 1, 2], 1.0);
        assert_eq!(logits, original);
    }

    #[test]
    fn rep_penalty_ignores_out_of_range_tokens() {
        let mut logits = vec![1.0f32, 1.0];
        apply_repetition_penalty(&mut logits, &[5, -1, 0], 2.0);
        assert!((logits[0] - 0.5).abs() < 1e-6);
        assert!((logits[1] - 1.0).abs() < 1e-6);
    }

    // ---- argmax -----------------------------------------------------

    #[test]
    fn argmax_picks_largest() {
        assert_eq!(argmax(&[1.0, 5.0, 3.0]), 1);
        assert_eq!(argmax(&[-1.0, -5.0, -3.0]), 0);
    }

    #[test]
    fn argmax_ties_pick_first() {
        assert_eq!(argmax(&[2.0, 2.0, 2.0]), 0);
    }

    // ---- split_sentences -------------------------------------------

    #[test]
    fn split_sentences_chunks_multi_sentence_input() {
        let out = split_sentences("Hi. How are you? Fine!", 80);
        assert_eq!(out, vec!["Hi.", "How are you?", "Fine!"]);
    }

    #[test]
    fn split_sentences_passes_through_short_unpunctuated() {
        let out = split_sentences("hello world", 80);
        assert_eq!(out, vec!["hello world"]);
    }

    #[test]
    fn split_sentences_force_splits_long_chunks_at_whitespace() {
        let out = split_sentences(
            "this is a very long sentence with no terminators forcing a split somewhere",
            20,
        );
        // Every emitted chunk should be ≤ max_chars when there's a
        // whitespace boundary available.
        for chunk in &out {
            assert!(chunk.chars().count() <= 20, "chunk too long: {chunk:?}");
        }
        // And every word survives — concat preserves content.
        let joined = out.join(" ");
        assert!(joined.contains("this is a very long"));
        assert!(joined.contains("forcing a split"));
    }

    #[test]
    fn split_sentences_handles_cjk_breaks() {
        let out = split_sentences("你好。今天怎么样？", 80);
        // Chinese full stop + question mark both split.
        assert_eq!(out, vec!["你好。", "今天怎么样？"]);
    }

    // ---- preview ----------------------------------------------------

    #[test]
    fn preview_appends_ellipsis_when_truncated() {
        assert_eq!(preview("abcdefghij", 5), "abcde…");
    }

    #[test]
    fn preview_passes_through_short_inputs() {
        assert_eq!(preview("abc", 5), "abc");
    }
}
