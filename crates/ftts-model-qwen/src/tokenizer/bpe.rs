//! Rank-ordered byte-pair merging over stable indices into the input.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

#[derive(Debug)]
pub(super) struct BytePairEncoder {
    bytes: [usize; 256],
    merges: HashMap<(usize, usize), Merge>,
    vocabulary_ids: Vec<Option<u32>>,
    missing: HashMap<usize, String>,
}

#[derive(Clone, Copy, Debug)]
struct Merge {
    rank: usize,
    result: usize,
}

struct Piece {
    symbol: usize,
    previous: usize,
    next: usize,
}

const END: usize = usize::MAX;

impl BytePairEncoder {
    pub(super) fn new(
        vocabulary: &HashMap<String, u32>,
        rules: &str,
        byte_encoder: [char; 256],
    ) -> Result<Self, String> {
        // Internal symbols identify spellings independently of output vocabulary
        // IDs. An intermediate merge need not occur in the output vocabulary.
        let mut symbols = HashMap::new();
        let mut intern = |piece: &str| {
            if let Some(&id) = symbols.get(piece) {
                return id;
            }
            let id = symbols.len();
            symbols.insert(piece.to_owned(), id);
            id
        };
        let bytes = byte_encoder.map(|c| intern(&c.to_string()));
        let mut merges = HashMap::new();
        for (rank, line) in rules.lines().filter(|line| !line.is_empty()).enumerate() {
            // Preserve hash-prefixed metadata and comments that cannot be a
            // pair. A valid pair such as "# #" is a real byte-level merge.
            let pair = line.split_once(' ').filter(|(_, right)| !right.is_empty());
            if line.starts_with('#')
                && (line.starts_with("#version: ")
                    || pair.is_none_or(|(_, right)| right.contains(' ')))
            {
                continue;
            }
            let (left, right) = pair.ok_or_else(|| line.to_owned())?;
            let pair = (intern(left), intern(right));
            let result = intern(&format!("{left}{right}"));
            merges.insert(pair, Merge { rank, result });
        }

        let mut vocabulary_ids = vec![None; symbols.len()];
        let mut missing = HashMap::new();
        for (piece, symbol) in symbols {
            if let Some(&id) = vocabulary.get(&piece) {
                vocabulary_ids[symbol] = Some(id);
            } else {
                missing.insert(symbol, piece);
            }
        }
        Ok(Self {
            bytes,
            merges,
            vocabulary_ids,
            missing,
        })
    }

    fn emit(&self, symbol: usize, output: &mut Vec<u32>) -> Result<(), String> {
        let id = self.vocabulary_ids[symbol].ok_or_else(|| self.missing[&symbol].clone())?;
        output.push(id);
        Ok(())
    }

    pub(super) fn encode(&self, text: &str, output: &mut Vec<u32>) -> Result<(), String> {
        let symbol = |byte: u8| self.bytes[usize::from(byte)];
        match text.as_bytes() {
            [] => return Ok(()),
            [one] => return self.emit(symbol(*one), output),
            [one, two] => {
                let pair = (symbol(*one), symbol(*two));
                if let Some(rule) = self.merges.get(&pair) {
                    return self.emit(rule.result, output);
                }
                self.emit(pair.0, output)?;
                return self.emit(pair.1, output);
            }
            _ => {}
        }

        let mut pieces: Vec<_> = text
            .bytes()
            .enumerate()
            .map(|(i, byte)| Piece {
                symbol: symbol(byte),
                previous: i.checked_sub(1).unwrap_or(END),
                next: if i + 1 == text.len() { END } else { i + 1 },
            })
            .collect();
        // Equal-ranked occurrences of the same pair merge leftmost first.
        // Left indices never move, even when a neighboring piece disappears.
        let mut candidates = BinaryHeap::new();
        let enqueue = |pieces: &[Piece], left: usize, candidates: &mut BinaryHeap<_>| {
            if left != END && pieces[left].next != END {
                let right = pieces[left].next;
                if let Some(rule) = self
                    .merges
                    .get(&(pieces[left].symbol, pieces[right].symbol))
                {
                    candidates.push(Reverse((rule.rank, left)));
                }
            }
        };
        for i in 0..pieces.len() - 1 {
            enqueue(&pieces, i, &mut candidates);
        }
        while let Some(Reverse((rank, left))) = candidates.pop() {
            let right = pieces[left].next;
            if right == END {
                continue;
            }
            // Each rank identifies one rule. Rechecking the live pair discards
            // queued candidates invalidated by a merge at either endpoint.
            let Some(rule) = self
                .merges
                .get(&(pieces[left].symbol, pieces[right].symbol))
            else {
                continue;
            };
            if rule.rank != rank {
                continue;
            }
            let next = pieces[right].next;
            pieces[left].symbol = rule.result;
            pieces[left].next = next;
            pieces[right].next = END;
            if next != END {
                pieces[next].previous = left;
            }
            enqueue(&pieces, pieces[left].previous, &mut candidates);
            enqueue(&pieces, left, &mut candidates);
        }
        let mut i = 0;
        while i != END {
            self.emit(pieces[i].symbol, output)?;
            i = pieces[i].next;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_encoder() -> [char; 256] {
        std::array::from_fn(|i| char::from(u8::try_from(i).unwrap()))
    }

    // Independent oracle: repeatedly search the entire string-piece list for
    // the minimum (rank, position). This intentionally shares no heap logic.
    fn reference(text: &str, rules: &[(&str, &str)], vocab: &HashMap<String, u32>) -> Vec<u32> {
        let mut pieces: Vec<_> = text.bytes().map(|b| char::from(b).to_string()).collect();
        while let Some((_, index)) = pieces
            .windows(2)
            .enumerate()
            .filter_map(|(i, p)| {
                rules
                    .iter()
                    .rposition(|&(a, b)| a == p[0] && b == p[1])
                    .map(|rank| (rank, i))
            })
            .min()
        {
            let right = pieces.remove(index + 1);
            pieces[index].push_str(&right);
        }
        pieces.iter().map(|p| vocab[p]).collect()
    }

    #[test]
    fn competing_overlapping_and_reordered_rules_match_exhaustive_reference() {
        let mut rules = [
            ("aa", "b"),
            ("a", "a"),
            ("b", "a"),
            ("a", "b"),
            ("aa", "aa"),
            ("aa", "a"),
            ("a", "ba"),
            ("ab", "b"),
            ("b", "b"),
            ("a", "b"),
        ];
        for _ in 0..rules.len() {
            rules.rotate_left(1);
            let mut vocab: HashMap<_, _> = [("a".into(), 0), ("b".into(), 1)].into();
            let mut merges = String::new();
            for &(left, right) in &rules {
                let id = u32::try_from(vocab.len()).unwrap();
                vocab.entry(format!("{left}{right}")).or_insert(id);
                merges.push_str(&format!("{left} {right}\n"));
            }
            let encoder = BytePairEncoder::new(&vocab, &merges, byte_encoder()).unwrap();
            for pattern in 1..1024_u32 {
                // Omit the top bit, yielding every binary string of length 0..9.
                let text: String = (0..pattern.ilog2())
                    .map(|bit| if (pattern >> bit) & 1 == 0 { 'a' } else { 'b' })
                    .collect();
                let mut actual = Vec::new();
                encoder.encode(&text, &mut actual).unwrap();
                assert_eq!(actual, reference(&text, &rules, &vocab), "{text}");
            }
        }
    }

    #[test]
    fn hash_prefixes_multibyte_input_and_missing_intermediate_vocab_are_supported() {
        let vocab = [
            ("####".to_owned(), 1),
            ("Ã©".to_owned(), 2),
            ("#ab".to_owned(), 3),
        ]
        .into();
        let rules =
            "#comment\n#version: 0.2\n# explanatory comment here\n# #\n## ##\nÃ ©\n# a\n#a b";
        let encoder = BytePairEncoder::new(&vocab, rules, byte_encoder()).unwrap();
        let mut ids = Vec::new();
        encoder.encode("####é#ab", &mut ids).unwrap();
        assert_eq!(ids, [1, 2, 3]);
        assert_eq!(encoder.encode("##", &mut ids), Err("##".to_owned()));
    }

    #[test]
    fn long_merge_dense_input_emits_exact_ids() {
        let vocab = [("aaaa".to_owned(), 7)].into();
        let encoder = BytePairEncoder::new(&vocab, "a a\naa aa", byte_encoder()).unwrap();
        let mut ids = Vec::new();
        encoder.encode(&"a".repeat(65_536), &mut ids).unwrap();
        assert_eq!(ids, vec![7; 16_384]);
    }
}
