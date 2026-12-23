//! The structured-output field of a request, with its schema in client order.

use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{Error as _, MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;
use std::{
    collections::{HashMap, hash_map::Entry},
    fmt,
    ops::Deref,
};

/// `response_format` as a client sent it.
///
/// `Value` sorts object members, while a constrained reply writes its members
/// in the order of the schema it is decoded with. This type reads as a `Value`
/// and also keeps `json_schema.schema` in the order it arrived in.
///
/// It serializes as the sorted `Value`: plugins digest those bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseFormat {
    value: Value,
    schema_json: Option<String>,
}

impl ResponseFormat {
    /// Compact JSON of `json_schema.schema` with its members in client order,
    /// or `None` when the format carries no schema.
    #[must_use]
    pub fn schema_json(&self) -> Option<&str> {
        self.schema_json.as_deref()
    }
}

impl Deref for ResponseFormat {
    type Target = Value;

    fn deref(&self) -> &Value {
        &self.value
    }
}

impl From<Value> for ResponseFormat {
    /// Keeps the order the `Value` holds, which is sorted.
    fn from(value: Value) -> Self {
        let schema_json = value
            .get("json_schema")
            .and_then(|format| format.get("schema"))
            .map(Value::to_string);
        Self { value, schema_json }
    }
}

impl Serialize for ResponseFormat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.value.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ResponseFormat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let format = OrderedJson::deserialize(deserializer)?;
        let schema_json = format
            .get("json_schema")
            .and_then(|format| format.get("schema"))
            .map(serde_json::to_string)
            .transpose()
            .map_err(D::Error::custom)?;
        Ok(Self {
            value: format.into(),
            schema_json,
        })
    }
}

/// JSON whose object members stay in document order. A repeated member keeps
/// its first position and its last value, so the names are unique and the
/// values are the ones `Value` holds for the same document.
enum OrderedJson {
    Scalar(Value),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

impl OrderedJson {
    fn get(&self, name: &str) -> Option<&Self> {
        let Self::Object(members) = self else {
            return None;
        };
        members
            .iter()
            .find_map(|(member, value)| (member == name).then_some(value))
    }
}

impl From<OrderedJson> for Value {
    fn from(json: OrderedJson) -> Self {
        match json {
            OrderedJson::Scalar(value) => value,
            OrderedJson::Array(items) => items.into_iter().map(Self::from).collect(),
            OrderedJson::Object(members) => members.into_iter().collect(),
        }
    }
}

impl Serialize for OrderedJson {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Scalar(value) => value.serialize(serializer),
            Self::Array(items) => serializer.collect_seq(items),
            Self::Object(members) => {
                serializer.collect_map(members.iter().map(|(name, value)| (name, value)))
            }
        }
    }
}

impl<'de> Deserialize<'de> for OrderedJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(OrderedJsonVisitor)
    }
}

struct OrderedJsonVisitor;

impl<'de> Visitor<'de> for OrderedJsonVisitor {
    type Value = OrderedJson;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_unit<E>(self) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Scalar(Value::Null))
    }

    fn visit_bool<E>(self, value: bool) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Scalar(value.into()))
    }

    fn visit_i64<E>(self, value: i64) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Scalar(value.into()))
    }

    fn visit_u64<E>(self, value: u64) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Scalar(value.into()))
    }

    fn visit_f64<E>(self, value: f64) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Scalar(value.into()))
    }

    fn visit_str<E>(self, value: &str) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Scalar(value.into()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<OrderedJson, A::Error> {
        let mut array = Vec::new();
        while let Some(item) = items.next_element()? {
            array.push(item);
        }
        Ok(OrderedJson::Array(array))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<OrderedJson, A::Error> {
        let mut members: Vec<(String, OrderedJson)> = Vec::new();
        let mut positions = HashMap::new();
        while let Some((name, value)) = entries.next_entry::<String, OrderedJson>()? {
            match positions.entry(name) {
                Entry::Occupied(entry) => {
                    let position: usize = *entry.get();
                    members[position].1 = value;
                }
                Entry::Vacant(entry) => {
                    members.push((entry.key().clone(), value));
                    entry.insert(members.len() - 1);
                }
            }
        }
        Ok(OrderedJson::Object(members))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(body: &str) -> ResponseFormat {
        serde_json::from_str(body).unwrap()
    }

    #[test]
    fn schema_keeps_client_order_at_every_level() {
        let schema = r#"{"type":"object","properties":{"steps":{"type":"array","items":{"type":"object","properties":{"why":{"type":"string"},"at":{"type":"integer","const":7}}}},"final_answer":{"enum":["yes",null,1.5,true]}},"required":["steps","final_answer"]}"#;
        let format = parse(&format!(
            r#"{{"type":"json_schema","json_schema":{{"strict":true,"name":"r","schema":{schema}}}}}"#
        ));
        assert_eq!(format.schema_json(), Some(schema));
        assert_eq!(
            format["json_schema"]["schema"],
            serde_json::from_str::<Value>(schema).unwrap()
        );
    }

    #[test]
    fn serialization_does_not_depend_on_client_order() {
        let sent = r#"{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object","properties":{"b":{},"a":{}}}}}"#;
        let sorted = serde_json::from_str::<Value>(sent).unwrap().to_string();
        assert_eq!(serde_json::to_string(&parse(sent)).unwrap(), sorted);
        assert_ne!(sent, sorted);
    }

    #[test]
    fn repeated_members_agree_with_the_sorted_value() {
        let format = parse(
            r#"{"type":"json_schema","json_schema":{"schema":{"additionalProperties":false,"type":"object","additionalProperties":true}}}"#,
        );
        assert_eq!(
            format.schema_json(),
            Some(r#"{"additionalProperties":true,"type":"object"}"#)
        );
        assert_eq!(
            format["json_schema"]["schema"]["additionalProperties"],
            true
        );
    }

    #[test]
    fn formats_without_a_schema_have_no_schema_text() {
        assert_eq!(parse(r#"{"type":"json_object"}"#).schema_json(), None);
        assert_eq!(parse("[1]").schema_json(), None);
        let built = ResponseFormat::from(json!({"json_schema":{"schema":{"b":1,"a":2}}}));
        assert_eq!(built.schema_json(), Some(r#"{"a":2,"b":1}"#));
    }
}
