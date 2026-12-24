//! Structural checks applied to control JSON before typed parsing.
//!
//! Typed serde parsing accepts some inputs the contract forbids: duplicate
//! keys, structs written as positional arrays, and unit enums written as
//! externally tagged objects such as `{"cpu":null}`. A [`Shape`] names the
//! positions that must be objects or strings; every object at any depth,
//! including opaque request bodies, must have unique keys.

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::fmt;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

/// Deepest array or object nesting accepted, below `serde_json`'s own
/// recursion limit.
const MAX_DEPTH: usize = 64;

/// The JSON kind required at one position of a control message.
pub(crate) enum Shape {
    /// Any JSON value.
    Any,
    Str,
    /// An object whose listed fields have the given shapes; other fields are
    /// left to typed parsing.
    Object(&'static [(&'static str, Shape)]),
    Nullable(&'static Shape),
    ArrayOf(&'static Shape),
}

/// Checks that `bytes` is exactly one JSON value matching `shape`.
pub(crate) fn check(bytes: &[u8], shape: &'static Shape) -> Result<(), serde_json::Error> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    Node { shape, depth: 0 }.deserialize(&mut deserializer)?;
    deserializer.end()
}

#[derive(Clone, Copy)]
struct Node {
    shape: &'static Shape,
    depth: usize,
}

impl Node {
    /// The shape a non-null value must satisfy.
    fn present(self) -> &'static Shape {
        match self.shape {
            Shape::Nullable(inner) => inner,
            shape => shape,
        }
    }

    fn child(self, shape: &'static Shape) -> Self {
        Self {
            shape,
            depth: self.depth + 1,
        }
    }

    fn scalar<E: de::Error>(self, unexpected: de::Unexpected<'_>) -> Result<(), E> {
        match self.present() {
            Shape::Any => Ok(()),
            _ => Err(E::invalid_type(unexpected, &self)),
        }
    }

    fn nested<E: de::Error>(self) -> Result<(), E> {
        if self.depth >= MAX_DEPTH {
            return Err(E::custom("nesting exceeds the depth limit"));
        }
        Ok(())
    }
}

impl<'de> DeserializeSeed<'de> for Node {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Node {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.present() {
            Shape::Any => "any JSON value",
            Shape::Str => "a string",
            Shape::Object(_) | Shape::Nullable(_) => "a JSON object",
            Shape::ArrayOf(_) => "a JSON array",
        };
        f.write_str(kind)?;
        if matches!(self.shape, Shape::Nullable(_)) {
            f.write_str(" or null")?;
        }
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<(), E> {
        self.scalar(de::Unexpected::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<(), E> {
        self.scalar(de::Unexpected::Signed(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<(), E> {
        self.scalar(de::Unexpected::Unsigned(value))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<(), E> {
        self.scalar(de::Unexpected::Float(value))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<(), E> {
        match self.present() {
            Shape::Any | Shape::Str => Ok(()),
            _ => Err(E::invalid_type(de::Unexpected::Str(value), &self)),
        }
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        match self.shape {
            Shape::Any | Shape::Nullable(_) => Ok(()),
            _ => Err(E::invalid_type(de::Unexpected::Unit, &self)),
        }
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let element = match self.present() {
            Shape::Any => &Shape::Any,
            Shape::ArrayOf(element) => element,
            _ => return Err(de::Error::invalid_type(de::Unexpected::Seq, &self)),
        };
        self.nested()?;
        while seq.next_element_seed(self.child(element))?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let fields: &'static [(&'static str, Shape)] = match self.present() {
            Shape::Any => &[],
            Shape::Object(fields) => fields,
            _ => return Err(de::Error::invalid_type(de::Unexpected::Map, &self)),
        };
        self.nested()?;
        let mut seen = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            let shape = fields
                .iter()
                .find_map(|(name, shape)| (*name == key).then_some(shape))
                .unwrap_or(&Shape::Any);
            if !seen.insert(key) {
                return Err(de::Error::custom("duplicate key in JSON object"));
            }
            map.next_value_seed(self.child(shape))?;
        }
        Ok(())
    }
}
