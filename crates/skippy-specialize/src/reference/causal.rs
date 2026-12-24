//! Independent high-precision CPU reference for causal grouped-query attention.

use anyhow::{Context, Result, ensure};

use crate::reference::embedding_norm::{bf16_to_f32, round_bf16};

const MAX_ELEMENTS: usize = 67_108_864;

#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub rows: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub past: usize,
    pub capacity: usize,
    pub scale: f32,
}

#[derive(Debug, PartialEq)]
pub struct Attention {
    /// BF16 output in `[rows, query_heads, width]` order.
    pub output: Vec<u16>,
    /// FP32 attention output before BF16 rounding.
    pub unrounded: Vec<f32>,
}

struct Lengths {
    output: usize,
    query: usize,
    cache: usize,
    initialized_cache: usize,
    append: usize,
    prefix: usize,
    kv_row: usize,
    ratio: usize,
}

/// Run causal grouped-query attention over a cache containing the current chunk.
///
/// Q is compact `[rows, query_heads, width]`. K/V are full-capacity,
/// time-major caches `[capacity, kv_heads, width]`. Query row `r` attends only
/// to keys `0..=past + r`, even though later chunk rows are already present.
/// Logits, probabilities, and weighted values use FP64 arithmetic; only the
/// final output is converted to FP32 and rounded to BF16.
pub fn run(q: &[u16], cache_k: &[u16], cache_v: &[u16], shape: &Shape) -> Result<Attention> {
    let lengths = validate_shape(shape)?;
    ensure!(q.len() == lengths.query, "attention Q extent mismatch");
    ensure!(
        cache_k.len() == lengths.cache,
        "attention K cache extent mismatch"
    );
    ensure!(
        cache_v.len() == lengths.cache,
        "attention V cache extent mismatch"
    );
    ensure!(
        q.iter().all(|&bits| bf16_to_f32(bits).is_finite()),
        "attention Q values must be finite BF16 values"
    );
    validate_finite_prefix(cache_k, lengths.initialized_cache, "K")?;
    validate_finite_prefix(cache_v, lengths.initialized_cache, "V")?;

    let mut result = Attention {
        output: Vec::with_capacity(lengths.output),
        unrounded: Vec::with_capacity(lengths.output),
    };
    for row in 0..shape.rows {
        for query_head in 0..shape.query_heads {
            attend_head(
                q,
                cache_k,
                cache_v,
                shape,
                &lengths,
                [row, query_head],
                &mut result,
            )?;
        }
    }
    debug_assert_eq!(result.output.len(), lengths.output);
    debug_assert_eq!(result.unrounded.len(), lengths.output);
    Ok(result)
}

/// Append a chunk of K/V rows at `past`, preserving earlier rows and cache tail.
///
/// The incoming tensors are `[rows, kv_heads, width]`; only cache rows
/// `[past, past + rows)` are written. The initialized prefix is checked for
/// finite BF16 values. Uninitialized cache-tail words are neither read nor
/// changed, so callers may use poison values there during validation.
pub fn append(
    k: &[u16],
    v: &[u16],
    cache_k: &mut [u16],
    cache_v: &mut [u16],
    shape: &Shape,
) -> Result<()> {
    let lengths = validate_shape(shape)?;
    ensure!(
        k.len() == lengths.append,
        "attention appended K extent mismatch"
    );
    ensure!(
        v.len() == lengths.append,
        "attention appended V extent mismatch"
    );
    ensure!(
        cache_k.len() == lengths.cache,
        "attention K cache extent mismatch"
    );
    ensure!(
        cache_v.len() == lengths.cache,
        "attention V cache extent mismatch"
    );
    ensure!(
        k.iter().chain(v).all(|&bits| bf16_to_f32(bits).is_finite()),
        "appended attention K/V values must be finite BF16 values"
    );
    validate_finite_prefix(cache_k, lengths.prefix, "K")?;
    validate_finite_prefix(cache_v, lengths.prefix, "V")?;

    let append_start = lengths.prefix;
    let append_end = append_start
        .checked_add(lengths.append)
        .context("attention append end overflows usize")?;
    cache_k[append_start..append_end].copy_from_slice(k);
    cache_v[append_start..append_end].copy_from_slice(v);
    Ok(())
}

fn validate_shape(shape: &Shape) -> Result<Lengths> {
    ensure!(
        (1..=2048).contains(&shape.rows),
        "invalid attention row count"
    );
    ensure!(
        (1..=128).contains(&shape.query_heads),
        "invalid attention query head count"
    );
    ensure!(
        (1..=128).contains(&shape.kv_heads),
        "invalid attention KV head count"
    );
    ensure!(
        shape.query_heads.is_multiple_of(shape.kv_heads),
        "query heads must be divisible by KV heads"
    );
    ensure!(
        (2..=256).contains(&shape.width),
        "invalid attention head width"
    );
    ensure!(
        (1..=262_144).contains(&shape.capacity),
        "invalid attention cache capacity"
    );
    ensure!(
        shape.scale.is_finite() && shape.scale > 0.0,
        "invalid attention scale"
    );
    let available_end = shape
        .past
        .checked_add(shape.rows)
        .context("attention past plus rows overflows usize")?;
    ensure!(
        available_end <= shape.capacity,
        "attention chunk exceeds cache capacity"
    );

    let kv_row = checked_product(&[shape.kv_heads, shape.width], "attention KV row")?;
    let output = checked_product(
        &[shape.rows, shape.query_heads, shape.width],
        "attention output",
    )?;
    let query = checked_product(&[shape.rows, shape.query_heads, shape.width], "attention Q")?;
    let cache = checked_product(
        &[shape.capacity, shape.kv_heads, shape.width],
        "attention cache",
    )?;
    let initialized_cache =
        checked_product(&[available_end, kv_row], "initialized attention cache")?;
    let append = checked_product(&[shape.rows, kv_row], "attention appended rows")?;
    let prefix = checked_product(&[shape.past, kv_row], "attention cache prefix")?;
    ensure!(
        output <= MAX_ELEMENTS,
        "attention output exceeds element limit"
    );
    ensure!(query <= MAX_ELEMENTS, "attention Q exceeds element limit");
    ensure!(
        cache <= MAX_ELEMENTS,
        "attention cache exceeds element limit"
    );
    Ok(Lengths {
        output,
        query,
        cache,
        initialized_cache,
        append,
        prefix,
        kv_row,
        ratio: shape.query_heads / shape.kv_heads,
    })
}

fn attend_head(
    q: &[u16],
    cache_k: &[u16],
    cache_v: &[u16],
    shape: &Shape,
    lengths: &Lengths,
    coordinates: [usize; 2],
    result: &mut Attention,
) -> Result<()> {
    let [row, query_head] = coordinates;
    let kv_head = query_head / lengths.ratio;
    let q_start = (row * shape.query_heads + query_head) * shape.width;
    let query = &q[q_start..q_start + shape.width];
    let key_count = shape.past + row + 1;
    let mut scores = Vec::with_capacity(key_count);
    for key_position in 0..key_count {
        scores.push(score(
            query,
            cache_k,
            shape,
            lengths,
            kv_head,
            key_position,
        )?);
    }
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ensure!(maximum.is_finite(), "attention maximum logit is nonfinite");
    let exponentials: Vec<f64> = scores.iter().map(|score| (score - maximum).exp()).collect();
    let denominator: f64 = exponentials.iter().sum();
    ensure!(
        denominator.is_finite() && denominator > 0.0,
        "attention softmax denominator is invalid"
    );
    let probabilities: Vec<f64> = exponentials
        .iter()
        .map(|value| value / denominator)
        .collect();
    for column in 0..shape.width {
        append_weighted_value(
            cache_v,
            lengths,
            kv_head,
            column,
            &probabilities,
            shape,
            result,
        )?;
    }
    Ok(())
}

fn score(
    query: &[u16],
    cache_k: &[u16],
    shape: &Shape,
    lengths: &Lengths,
    kv_head: usize,
    key_position: usize,
) -> Result<f64> {
    let key_start = key_position * lengths.kv_row + kv_head * shape.width;
    let mut dot = 0.0_f64;
    for (query_bits, key_bits) in query
        .iter()
        .zip(&cache_k[key_start..key_start + shape.width])
    {
        let product = f64::from(bf16_to_f32(*query_bits)) * f64::from(bf16_to_f32(*key_bits));
        dot += product;
    }
    let scaled = dot * f64::from(shape.scale);
    ensure!(scaled.is_finite(), "attention logit is nonfinite");
    Ok(scaled)
}

fn append_weighted_value(
    cache_v: &[u16],
    lengths: &Lengths,
    kv_head: usize,
    column: usize,
    probabilities: &[f64],
    shape: &Shape,
    result: &mut Attention,
) -> Result<()> {
    let mut weighted_sum = 0.0_f64;
    for (key_position, &probability) in probabilities.iter().enumerate() {
        let index = key_position * lengths.kv_row + kv_head * shape.width + column;
        let value = bf16_to_f32(cache_v[index]);
        weighted_sum += probability * f64::from(value);
    }
    ensure!(
        weighted_sum.is_finite(),
        "attention weighted value is nonfinite"
    );
    let unrounded = weighted_sum as f32;
    ensure!(unrounded.is_finite(), "attention output overflows FP32");
    let rounded = round_bf16(unrounded);
    ensure!(
        bf16_to_f32(rounded).is_finite(),
        "attention output overflows BF16"
    );
    result.unrounded.push(unrounded);
    result.output.push(rounded);
    Ok(())
}

fn validate_finite_prefix(values: &[u16], prefix_len: usize, label: &str) -> Result<()> {
    ensure!(
        values[..prefix_len]
            .iter()
            .all(|&bits| bf16_to_f32(bits).is_finite()),
        "initialized attention {label} cache prefix must be finite BF16"
    );
    Ok(())
}

fn checked_product(values: &[usize], label: &str) -> Result<usize> {
    values.iter().try_fold(1_usize, |product, value| {
        product
            .checked_mul(*value)
            .with_context(|| format!("{label} extent overflows usize"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_heads_mask_future_rows_already_written_by_the_second_append() {
        let mut shape = Shape {
            rows: 1,
            query_heads: 4,
            kv_heads: 2,
            width: 2,
            past: 0,
            capacity: 4,
            scale: 1.0,
        };
        let mut k = [0x7fc0; 16];
        let mut v = k;
        let first = [2.0, 2.0, 10.0, 10.0].map(round_bf16);
        append(&[0; 4], &first, &mut k, &mut v, &shape).unwrap();
        shape.past = 1;
        shape.rows = 2;
        let next = [4.0, 4.0, 14.0, 14.0, 12.0, 12.0, 18.0, 18.0].map(round_bf16);
        append(&[0; 8], &next, &mut k, &mut v, &shape).unwrap();
        assert_eq!(&v[..4], &first);
        assert_eq!(&v[4..12], &next);
        assert_eq!(&v[12..], &[0x7fc0; 4]);
        assert_eq!(&k[12..], &[0x7fc0; 4]);
        let actual = run(&[0; 16], &k, &v, &shape).unwrap();
        let want = [
            3.0, 3.0, 3.0, 3.0, 12.0, 12.0, 12.0, 12.0, 6.0, 6.0, 6.0, 6.0, 14.0, 14.0, 14.0, 14.0,
        ];
        assert_eq!(actual.output, want.map(round_bf16));
        assert_eq!(actual.unrounded, want);
        shape.rows = 4;
        assert!(run(&[0; 32], &k, &v, &shape).is_err());
    }
}
