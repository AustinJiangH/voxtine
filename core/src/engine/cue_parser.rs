//! Parses parenthesised emotion cues out of an LLM sentence.
//!
//! Some prompts coax models into surfacing non-verbal emotion / action
//! cues inline with the spoken text:
//!
//! ```text
//! "Hello (sigh) how are you doing today (giggle)?"
//! ```
//!
//! Those `(...)` spans are useful as expression triggers for a
//! frontend avatar (`voxpett` and friends) but must NOT reach the
//! TTS, where they'd be read aloud as "open paren sigh close paren".
//! This module strips them out and returns the parsed tag list
//! separately.
//!
//! Scanner-based (no regex dep). One pass over the chars; O(n).

/// Strip `(...)` cue tags from `text`. Returns the list of trimmed
/// tags (in encounter order) and the cleaned sentence with collapsed
/// inter-word whitespace.
///
/// Behaviour:
/// * Each `(` … `)` span is removed; the inside is captured as a tag.
/// * Empty `()` and whitespace-only `(   )` cues are dropped.
/// * Unmatched `(` (no closing `)` before end of string) passes
///   through verbatim — TTS will read it, which is the safe fallback
///   for malformed input.
/// * Multiple consecutive whitespace runs in the cleaned text collapse
///   to a single space; leading / trailing whitespace is trimmed.
pub fn split_cues(text: &str) -> (Vec<String>, String) {
    let mut cues = Vec::new();
    let mut cleaned = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '(' {
            cleaned.push(c);
            continue;
        }
        let mut tag = String::new();
        let mut closed = false;
        for inner in chars.by_ref() {
            if inner == ')' {
                closed = true;
                break;
            }
            tag.push(inner);
        }
        if closed {
            let trimmed = tag.trim();
            if !trimmed.is_empty() {
                cues.push(trimmed.to_string());
            }
        } else {
            // Unmatched '(' — restore the consumed prefix verbatim so
            // the TTS still has *something* to read instead of silently
            // dropping a chunk of the sentence.
            cleaned.push('(');
            cleaned.push_str(&tag);
        }
    }
    let cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    (cues, cleaned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_single_cue() {
        let (cues, cleaned) = split_cues("Hello (sigh) world");
        assert_eq!(cues, vec!["sigh"]);
        assert_eq!(cleaned, "Hello world");
    }

    #[test]
    fn strips_multiple_cues() {
        let (cues, cleaned) = split_cues("(giggle) Wait, (sigh) what?");
        assert_eq!(cues, vec!["giggle", "sigh"]);
        assert_eq!(cleaned, "Wait, what?");
    }

    #[test]
    fn multi_word_cue_kept_intact() {
        let (cues, cleaned) = split_cues("She said (running fast) okay.");
        assert_eq!(cues, vec!["running fast"]);
        assert_eq!(cleaned, "She said okay.");
    }

    #[test]
    fn tag_inner_whitespace_trimmed() {
        let (cues, _) = split_cues("hi (  laugh  ) bye");
        assert_eq!(cues, vec!["laugh"]);
    }

    #[test]
    fn empty_and_blank_cues_dropped() {
        let (cues, cleaned) = split_cues("a () b (   ) c");
        assert!(cues.is_empty(), "expected no cues, got {cues:?}");
        assert_eq!(cleaned, "a b c");
    }

    #[test]
    fn unmatched_open_paren_passes_through() {
        let (cues, cleaned) = split_cues("hello (world");
        assert!(cues.is_empty());
        assert_eq!(cleaned, "hello (world");
    }

    #[test]
    fn no_cues_round_trips_with_normalised_whitespace() {
        let (cues, cleaned) = split_cues("Plain   sentence.");
        assert!(cues.is_empty());
        assert_eq!(cleaned, "Plain sentence.");
    }

    #[test]
    fn unicode_cue_and_text() {
        let (cues, cleaned) = split_cues("¿Hola (suspiro) cómo estás?");
        assert_eq!(cues, vec!["suspiro"]);
        assert_eq!(cleaned, "¿Hola cómo estás?");
    }
}
