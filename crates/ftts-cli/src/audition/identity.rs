//! Objective comparison of a rendered audition with its own conditioning voice.

/// Compare two embeddings from the same speaker encoder, accumulating in f64 so
/// even unnormalized finite f32 inputs cannot overflow or underflow their norms.
pub(super) fn speaker_cosine(rendered: &[f32], reference: &[f32]) -> Result<f64, &'static str> {
    if rendered.is_empty() || rendered.len() != reference.len() {
        return Err("speaker embeddings have empty or incompatible dimensions");
    }
    let mut dot = 0.0;
    let mut rendered_power = 0.0;
    let mut reference_power = 0.0;
    for (&a, &b) in rendered.iter().zip(reference) {
        if !a.is_finite() || !b.is_finite() {
            return Err("speaker embedding contains a non-finite component");
        }
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        rendered_power += a * a;
        reference_power += b * b;
    }
    if rendered_power == 0.0 || reference_power == 0.0 {
        return Err("speaker embedding has zero norm");
    }
    Ok((dot / (rendered_power.sqrt() * reference_power.sqrt())).clamp(-1.0, 1.0))
}

/// Higher similarity first. Candidate IDs resolve equal scores reproducibly.
pub(super) fn rank_scores(scores: &mut [(usize, f64)]) {
    scores.sort_by(|(id_a, a), (id_b, b)| b.total_cmp(a).then_with(|| id_a.cmp(id_b)));
}

/// Qwen conditions directly on raw ECAPA output, with no L2 normalization.
/// Accumulate in f64 so finite inputs near f32::MAX retain their scale.
pub(super) fn mean_embedding(vectors: &[&[f32]], width: usize) -> Result<Vec<f32>, &'static str> {
    if !(2..=3).contains(&vectors.len()) {
        return Err("expected one selected embedding from each of two or three sources");
    }
    let mut sums = vec![0.0_f64; width];
    for &vector in vectors {
        if vector.len() != width
            || vector.iter().any(|v| !v.is_finite())
            || vector.iter().all(|&v| v == 0.0)
        {
            return Err("invalid source embedding for mean comparison");
        }
        for (sum, &value) in sums.iter_mut().zip(vector) {
            *sum += f64::from(value);
        }
    }
    let mean: Vec<_> = sums
        .into_iter()
        .map(|sum| (sum / vectors.len() as f64) as f32)
        .collect();
    if mean.iter().all(|&v| v == 0.0) {
        return Err("mean speaker embedding has zero norm");
    }
    Ok(mean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_orthogonal_and_opposite_embeddings_retain_signed_geometry() {
        assert_eq!(speaker_cosine(&[f32::MAX, 0.0], &[1e-40, 0.0]), Ok(1.0));
        assert_eq!(speaker_cosine(&[-0.25, 0.0], &[2.0, 0.0]), Ok(-1.0));
        assert_eq!(speaker_cosine(&[0.25, 0.0], &[0.0, 2.0]), Ok(0.0));
        assert!((speaker_cosine(&[0.0, 2.0], &[3.0, 4.0]).unwrap() - 0.8).abs() < 1e-12);
    }

    #[test]
    fn undefined_embeddings_cannot_enter_a_ranking() {
        for (rendered, reference) in [
            (&[][..], &[][..]),
            (&[1.0][..], &[1.0, 2.0][..]),
            (&[0.0][..], &[1.0][..]),
            (&[1.0][..], &[0.0][..]),
            (&[1.0][..], &[f32::NAN][..]),
            (&[f32::INFINITY][..], &[1.0][..]),
        ] {
            assert!(speaker_cosine(rendered, reference).is_err());
        }
    }

    #[test]
    fn scores_rank_by_signed_cosine_with_candidate_id_breaking_ties() {
        let mut scores = [(3, 0.7), (2, -0.2), (1, 0.7)];
        rank_scores(&mut scores);
        assert_eq!(scores, [(1, 0.7), (3, 0.7), (2, -0.2)]);
    }

    #[test]
    fn mean_preserves_raw_scale_for_two_and_three_inputs() {
        let a = [f32::MAX, -6.0, 1.0];
        let b = [f32::MAX, 0.0, 5.0];
        let c = [f32::MAX, -3.0, 6.0];
        assert_eq!(mean_embedding(&[&a, &b], 3).unwrap(), [f32::MAX, -3.0, 3.0]);
        assert_eq!(
            mean_embedding(&[&a, &b, &c], 3).unwrap(),
            [f32::MAX, -3.0, 4.0]
        );
    }

    #[test]
    fn unusable_sources_and_degenerate_mean_are_refused() {
        for inputs in [
            vec![&[1.0][..]],
            vec![&[1.0], &[]],
            vec![&[1.0], &[0.0]],
            vec![&[1.0], &[f32::NAN]],
            vec![&[1.0], &[-1.0]],
        ] {
            assert!(mean_embedding(&inputs, 1).is_err());
        }
    }
}
