//! KV-cache prefix matching.
//!
//! Backends with a persistent KV cache (llama.cpp, future MLX) reuse
//! the cached prefix across turns by comparing the new tokenised prompt
//! against the tokens the cache currently holds. The longest common
//! prefix is the watermark up to which the cache is valid; everything
//! past it must be evicted before decoding the new suffix.

/// Length of the longest common prefix between two slices of `PartialEq`
/// items. Generic so backends can call it with their native token type
/// (`LlamaToken` for llama.cpp, `i32` / `u32` arrays for MLX).
pub fn longest_common_prefix<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lcp_empty_slices() {
        let a: [i32; 0] = [];
        let b: [i32; 0] = [];
        assert_eq!(longest_common_prefix(&a, &b), 0);
    }

    #[test]
    fn lcp_one_empty() {
        assert_eq!(longest_common_prefix::<i32>(&[], &[1, 2, 3]), 0);
        assert_eq!(longest_common_prefix::<i32>(&[1, 2, 3], &[]), 0);
    }

    #[test]
    fn lcp_identical() {
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
    }

    #[test]
    fn lcp_strict_extension() {
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 3, 4, 5]), 3);
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4, 5], &[1, 2, 3]), 3);
    }

    #[test]
    fn lcp_divergence_midway() {
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4], &[1, 2, 9, 4]), 2);
    }

    #[test]
    fn lcp_no_common_prefix() {
        assert_eq!(longest_common_prefix(&[7, 2, 3], &[1, 2, 3]), 0);
    }
}
