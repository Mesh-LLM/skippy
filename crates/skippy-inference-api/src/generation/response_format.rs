//! The structured-output field of a request, with its schema in client order.

use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{MapAccess, SeqAccess, Visitor},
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
/// and also keeps `json_schema.schema` in the order it arrived in, with
/// OpenAPI's `nullable` spelled in JSON Schema.
///
/// It serializes as the sorted `Value`: plugins digest those bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseFormat {
    value: Value,
    schema_json: Option<String>,
}

impl ResponseFormat {
    /// Compact JSON of `json_schema.schema` with its members in client order,
    /// or `None` when the format carries no schema. A type marked
    /// `"nullable": true` reads as the list of that type and `"null"`.
    #[must_use]
    pub fn schema_json(&self) -> Option<&str> {
        self.schema_json.as_deref()
    }

    /// Order the schema as `client`, if that is this schema in client order.
    /// Responses and Messages requests reach this type through a `Value`.
    /// Returns whether it is this schema.
    pub(crate) fn order_schema_as(&mut self, client: &OrderedJson) -> bool {
        let same = self.schema_json.is_some()
            && self.value["json_schema"]["schema"] == Value::from(client.clone());
        if same {
            self.schema_json = Some(client.schema_json());
        }
        same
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
            .map(|schema| OrderedJson::from(schema.clone()).schema_json());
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
            .map(OrderedJson::schema_json);
        Ok(Self {
            value: format.into(),
            schema_json,
        })
    }
}

/// JSON whose object members stay in document order. A repeated member keeps
/// its first position and its last value, so the names are unique and the
/// values are the ones `Value` holds for the same document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OrderedJson {
    Scalar(Value),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

impl OrderedJson {
    pub(crate) fn get(&self, name: &str) -> Option<&Self> {
        let Self::Object(members) = self else {
            return None;
        };
        members
            .iter()
            .find_map(|(member, value)| (member == name).then_some(value))
    }

    /// Compact JSON of this schema with `nullable` spelled in JSON Schema.
    fn schema_json(&self) -> String {
        let mut schema = self.clone();
        schema.spell_nullable();
        serde_json::to_string(&schema).expect("JSON with string keys serializes")
    }

    /// Replaces `"type": T, "nullable": true` by `"type": [T, "null"]` in this
    /// schema and the ones inside it. An `enum` still has to list `null`, as in
    /// OpenAPI.
    fn spell_nullable(&mut self) {
        let Self::Object(members) = self else {
            return;
        };
        for (name, value) in members.iter_mut() {
            match (name.as_str(), value) {
                ("items" | "additionalProperties", schema) => schema.spell_nullable(),
                ("anyOf", Self::Array(schemas)) => {
                    schemas.iter_mut().for_each(Self::spell_nullable);
                }
                ("properties" | "$defs" | "definitions", Self::Object(schemas)) => {
                    schemas
                        .iter_mut()
                        .for_each(|(_, schema)| schema.spell_nullable());
                }
                _ => {}
            }
        }
        let is_nullable = |(name, value): &(String, Self)| {
            name == "nullable" && matches!(value, Self::Scalar(Value::Bool(true)))
        };
        if let Some(nullable) = members.iter().position(is_nullable)
            && let Some((_, kind)) = members.iter_mut().find(|(name, _)| name == "type")
            && let Self::Scalar(Value::String(name)) = kind
        {
            *kind = Self::Array(vec![
                Self::Scalar(std::mem::take(name).into()),
                Self::Scalar("null".into()),
            ]);
            members.remove(nullable);
        }
    }
}

impl From<Value> for OrderedJson {
    fn from(value: Value) -> Self {
        match value {
            Value::Array(items) => Self::Array(items.into_iter().map(Self::from).collect()),
            Value::Object(members) => Self::Object(
                members
                    .into_iter()
                    .map(|(name, value)| (name, value.into()))
                    .collect(),
            ),
            scalar => Self::Scalar(scalar),
        }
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
    fn a_nullable_type_reads_as_a_list_of_types() {
        let text = r#"{"type":"string","nullable":true}"#;
        let list = r#"{"type":["string","null"]}"#;
        for (sent, read) in [
            (text, list),
            (
                r#"{"nullable":true,"minimum":0,"type":"integer","title":"t"}"#,
                r#"{"minimum":0,"type":["integer","null"],"title":"t"}"#,
            ),
            (r#"{"items":T}"#, r#"{"items":L}"#),
            (
                r#"{"additionalProperties":T}"#,
                r#"{"additionalProperties":L}"#,
            ),
            (r#"{"anyOf":[{},T]}"#, r#"{"anyOf":[{},L]}"#),
            (
                r#"{"properties":{"z":T,"nullable":T}}"#,
                r#"{"properties":{"z":L,"nullable":L}}"#,
            ),
            (r#"{"$defs":{"A":T}}"#, r#"{"$defs":{"A":L}}"#),
            (r#"{"definitions":{"A":T}}"#, r#"{"definitions":{"A":L}}"#),
            // Values and types without a single name stay as sent.
            (r#"{"default":T,"enum":[T]}"#, r#"{"default":T,"enum":[T]}"#),
            (
                r#"{"type":"string","nullable":false}"#,
                r#"{"type":"string","nullable":false}"#,
            ),
            (
                r#"{"anyOf":[T],"nullable":true}"#,
                r#"{"anyOf":[L],"nullable":true}"#,
            ),
        ] {
            let sent = sent.replace('T', text);
            let read = read.replace('T', text).replace('L', list);
            let body = format!(r#"{{"type":"json_schema","json_schema":{{"schema":{sent}}}}}"#);
            let format = parse(&body);
            assert_eq!(format.schema_json(), Some(read.as_str()));
            let value: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(*format, value);
            let read: Value = serde_json::from_str(&read).unwrap();
            assert_eq!(
                ResponseFormat::from(value).schema_json(),
                Some(read.to_string().as_str())
            );
        }
    }

    #[test]
    fn only_the_same_schema_gives_its_order() {
        let mut format = ResponseFormat::from(json!({"json_schema": {"schema": {"b": 1, "a": 2}}}));
        for (client, schema) in [
            (r#"{"b":1,"a":3}"#, r#"{"a":2,"b":1}"#),
            (r#"{"b":1,"a":2}"#, r#"{"b":1,"a":2}"#),
        ] {
            format.order_schema_as(&serde_json::from_str(client).unwrap());
            assert_eq!(format.schema_json(), Some(schema));
        }
        let mut format = ResponseFormat::from(json!({"type": "text"}));
        format.order_schema_as(&Value::Null.into());
        assert_eq!(format.schema_json(), None);
    }

    #[test]
    fn formats_without_a_schema_have_no_schema_text() {
        assert_eq!(parse(r#"{"type":"json_object"}"#).schema_json(), None);
        assert_eq!(parse("[1]").schema_json(), None);
        let built = ResponseFormat::from(json!({"json_schema":{"schema":{"b":1,"a":2}}}));
        assert_eq!(built.schema_json(), Some(r#"{"a":2,"b":1}"#));
    }
}
