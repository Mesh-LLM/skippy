//! Schema shapes whose assertions the packaged GBNF converter enforces.
use super::*;
use serde_json::Map;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

/// Levels a schema may nest, counted through its references.
const MAX_DEPTH: usize = 32;
/// Schemas and enum values one response format may hold.
const MAX_NODES: usize = 4096;
/// Digits that can number the rules of a schema with `MAX_NODES` nodes.
const MAX_RULE_NUMBER_DIGITS: usize = 5;
/// Largest bound of an integer: every client reads integers up to it exactly.
const MAX_INTEGER_BOUND: u64 = (1 << 53) - 1;
/// Types an `enum` or `const` value may have.
const SCALAR_KINDS: [&str; 5] = ["string", "number", "integer", "boolean", "null"];

/// Accepts a schema the converter enforces in full. `strict` also requires
/// every object to be closed.
pub(super) fn validate(schema: &Value, strict: bool) -> InferenceResult<()> {
    let mut check = SchemaCheck {
        root: schema,
        strict,
        nodes_left: MAX_NODES,
        references: BTreeMap::new(),
        reference_rules: HashSet::new(),
        nested_rules: HashSet::new(),
        repeated_rules: HashSet::new(),
    };
    let root = Place {
        pointer: "#".to_string(),
        rule: String::new(),
    };
    check.node(schema, &root, 0)?;
    let mut followed = HashMap::new();
    for reference in check.references.keys() {
        check.follow(reference, 0, &mut followed)?;
    }
    // The converter takes any rule that has a reference's name for its target.
    match check
        .reference_rules
        .iter()
        .find(|rule| check.is_nested_rule(rule))
    {
        Some(rule) => Err(root.invalid(&format!(
            "a definition and a nested schema share the grammar rule {rule:?}; rename one"
        ))),
        None => Ok(()),
    }
}

/// Whether a checked root schema constrains nothing.
pub(super) fn accepts_any_value(schema: &Value) -> bool {
    schema
        .as_object()
        .is_some_and(|object| asserted(object, 0).is_empty())
}

/// Where a schema sits: its JSON pointer, for errors, and the name of the
/// grammar rule the converter renders it as.
struct Place {
    pointer: String,
    rule: String,
}

impl Place {
    fn child(&self, pointer: &str, rule: &str) -> Self {
        let separator = if self.rule.is_empty() { "" } else { "-" };
        Self {
            pointer: format!("{}/{pointer}", self.pointer),
            rule: format!("{}{separator}{rule}", self.rule),
        }
    }

    /// The place of one alternative of an `anyOf` or of a list of types.
    fn alternative(&self, pointer: &str, index: usize) -> Self {
        let rule = if self.rule.is_empty() {
            format!("alternative-{index}")
        } else {
            index.to_string()
        };
        self.child(pointer, &rule)
    }

    fn invalid(&self, message: &str) -> InferenceError {
        super::invalid(&format!("JSON schema at {}: {message}", self.pointer))
    }
}

struct SchemaCheck<'a> {
    root: &'a Value,
    strict: bool,
    nodes_left: usize,
    /// Levels below each reference target, or `None` while it is checked.
    references: BTreeMap<&'a str, Option<usize>>,
    reference_rules: HashSet<String>,
    /// Fingerprints, since a rule name repeats every name on its path.
    nested_rules: HashSet<u64>,
    /// The nested rules that share a name.
    repeated_rules: HashSet<u64>,
}

impl<'a> SchemaCheck<'a> {
    /// Checks one schema and returns the levels nested below it.
    fn node(&mut self, schema: &'a Value, place: &Place, depth: usize) -> InferenceResult<usize> {
        within_depth(depth, place)?;
        self.spend(1, place)?;
        let object = schema
            .as_object()
            .ok_or_else(|| place.invalid("expected a schema object"))?;
        let asserted = asserted(object, depth);
        if asserted.is_empty() {
            return Ok(0);
        }
        // `ResponseFormat` has already spelled the ones beside a single type.
        if object.get("nullable") == Some(&Value::Bool(true)) {
            return Err(place.invalid("nullable is only supported beside a single type"));
        }
        if let Some(reference) = object.get("$ref") {
            only(&asserted, &["$ref"], place)?;
            return self.reference(reference, place, depth);
        }
        if let Some(branches) = object.get("anyOf") {
            only(&asserted, &["anyOf"], place)?;
            return self.any_of(branches, place, depth);
        }
        if let Some(kinds) = object.get("type") {
            let kinds = kinds_of(kinds, place)?;
            only(&asserted, &assertions_of(&kinds), place)?;
            self.literals(object, &kinds, place)?;
            integer_range(object, &kinds, place)?;
            return self.structure(object, &kinds, place, depth);
        }
        if object.contains_key("enum") || object.contains_key("const") {
            only(&asserted, &["enum", "const"], place)?;
            self.literals(object, &SCALAR_KINDS, place)?;
            return Ok(0);
        }
        Err(place.invalid("a type, enum, const, $ref or anyOf is required"))
    }

    /// Checks the members and items of every listed type that has some.
    fn structure(
        &mut self,
        object: &'a Map<String, Value>,
        kinds: &[&str],
        place: &Place,
        depth: usize,
    ) -> InferenceResult<usize> {
        if let Some(Value::String(kind)) = object.get("type") {
            return self.structure_of(object, kind, place, depth);
        }
        // The converter numbers the types of a list, also when it lists one.
        self.spend(kinds.len(), place)?;
        let mut height = 0;
        for (index, kind) in kinds.iter().enumerate() {
            let alternative = place.alternative("type", index);
            height = height.max(self.structure_of(object, kind, &alternative, depth)?);
            self.claim(&alternative);
        }
        Ok(height)
    }

    fn structure_of(
        &mut self,
        object: &'a Map<String, Value>,
        kind: &str,
        place: &Place,
        depth: usize,
    ) -> InferenceResult<usize> {
        match kind {
            "object" => self.object(object, place, depth),
            "array" => {
                let items = object
                    .get("items")
                    .ok_or_else(|| place.invalid("items is required"))?;
                self.nested(items, place.child("items", "item"), depth)
            }
            _ => Ok(0),
        }
    }

    /// Checks a schema inside another one and returns the levels it adds.
    fn nested(&mut self, schema: &'a Value, place: Place, depth: usize) -> InferenceResult<usize> {
        let height = self.node(schema, &place, depth + 1)?;
        self.claim(&place);
        Ok(height + 1)
    }

    fn claim(&mut self, place: &Place) {
        self.claim_rule(&rule_name(&place.rule));
    }

    /// Claims the rules the converter writes for the property at `place`
    /// beside the one of its value.
    fn claim_members(&mut self, place: &Place) {
        let rule = rule_name(&place.rule);
        for suffix in ["kv", "rest"] {
            self.claim_rule(&format!("{rule}-{suffix}"));
        }
    }

    fn claim_rule(&mut self, rule: &str) {
        let rule = fingerprint(rule);
        if !self.nested_rules.insert(rule) {
            self.repeated_rules.insert(rule);
        }
    }

    /// Whether the converter may write a nested schema as `rule`. It ends the
    /// second rule of one name with a number.
    fn is_nested_rule(&self, rule: &str) -> bool {
        self.nested_rules.contains(&fingerprint(rule))
            || (1..=MAX_RULE_NUMBER_DIGITS)
                .map_while(|digits| {
                    let (name, number) = rule.split_at_checked(rule.len().checked_sub(digits)?)?;
                    number
                        .bytes()
                        .all(|byte| byte.is_ascii_digit())
                        .then_some(name)
                })
                .any(|name| self.repeated_rules.contains(&fingerprint(name)))
    }

    /// Checks the target of a local reference once, however often it is named.
    fn reference(
        &mut self,
        reference: &'a Value,
        place: &Place,
        depth: usize,
    ) -> InferenceResult<usize> {
        let reference = reference
            .as_str()
            .filter(|reference| reference.starts_with("#/"))
            .ok_or_else(|| place.invalid("$ref must point inside this schema (#/...)"))?;
        if has_escape(reference) {
            return Err(place.invalid(&format!(
                "cannot follow the escape in $ref {reference:?}; rename its target"
            )));
        }
        match self.references.get(reference) {
            // The target contains this reference. The generated value ends the
            // recursion, not the schema.
            Some(None) => return Ok(0),
            Some(Some(height)) => {
                within_depth(depth + 1 + height, place)?;
                return Ok(height + 1);
            }
            None => {}
        }
        let target = self
            .resolve(reference)
            .ok_or_else(|| place.invalid(&format!("cannot resolve $ref {reference:?}")))?;
        let target_place = Place {
            pointer: reference.to_string(),
            rule: format!("ref{}", &reference[1..]),
        };
        if !self.reference_rules.insert(rule_name(&target_place.rule)) {
            return Err(place.invalid(&format!(
                "$ref {reference:?} must differ from the other references by an ASCII letter or digit"
            )));
        }
        self.references.insert(reference, None);
        let height = self.node(target, &target_place, depth + 1)?;
        self.references.insert(reference, Some(height));
        Ok(height + 1)
    }

    /// Refuses a reference that leads back to itself with no object or array
    /// on the way: its grammar rule would start with itself, which llama.cpp
    /// refuses. `followed` holds `false` for the references on the way.
    fn follow(
        &self,
        reference: &'a str,
        depth: usize,
        followed: &mut HashMap<&'a str, bool>,
    ) -> InferenceResult<()> {
        let place = Place {
            pointer: reference.to_string(),
            rule: String::new(),
        };
        within_depth(depth, &place)?;
        match followed.get(reference) {
            Some(true) => return Ok(()),
            Some(false) => return Err(place.invalid("the definition only refers to itself")),
            None => {}
        }
        followed.insert(reference, false);
        let mut starts: Vec<&Value> = self.resolve(reference).into_iter().collect();
        while let Some(schema) = starts.pop() {
            if let Some(next) = schema.get("$ref").and_then(Value::as_str) {
                self.follow(next, depth + 1, followed)?;
            } else if let Some(Value::Array(branches)) = schema.get("anyOf") {
                starts.extend(branches);
            }
        }
        followed.insert(reference, true);
        Ok(())
    }

    /// Follows a pointer as the converter does, name by name as written.
    fn resolve(&self, reference: &str) -> Option<&'a Value> {
        reference
            .split('/')
            .skip(1)
            .try_fold(self.root, |node, segment| match node {
                Value::Object(members) => members.get(segment),
                Value::Array(items) => items.get(segment.parse::<usize>().ok()?),
                _ => None,
            })
    }

    fn any_of(
        &mut self,
        branches: &'a Value,
        place: &Place,
        depth: usize,
    ) -> InferenceResult<usize> {
        let branches = branches
            .as_array()
            .filter(|branches| !branches.is_empty())
            .ok_or_else(|| place.invalid("anyOf must be a nonempty array"))?;
        let mut height = 0;
        for (index, branch) in branches.iter().enumerate() {
            let branch_place = place.alternative(&format!("anyOf/{index}"), index);
            height = height.max(self.nested(branch, branch_place, depth)?);
        }
        Ok(height)
    }

    fn object(
        &mut self,
        object: &'a Map<String, Value>,
        place: &Place,
        depth: usize,
    ) -> InferenceResult<usize> {
        let additional = object.get("additionalProperties");
        if self.strict && additional != Some(&Value::Bool(false)) {
            return Err(place.invalid("strict requires additionalProperties:false"));
        }
        let properties = object
            .get("properties")
            .map(|properties| {
                properties
                    .as_object()
                    .ok_or_else(|| place.invalid("properties must be an object"))
            })
            .transpose()?;
        // Without the keyword the converter writes the declared properties
        // only, which the open object admits too.
        let open = !matches!(additional, None | Some(Value::Bool(false)));
        if open && properties.is_some_and(|properties| !properties.is_empty()) {
            // The converter does not fully enforce an object that declares
            // properties and also allows others.
            return Err(
                place.invalid("additionalProperties beside properties must be false or left out")
            );
        }
        required_names(object.get("required"), properties, place)?;
        let mut height = 0;
        if let Some(schema) = additional.filter(|schema| !schema.is_boolean()) {
            let values = place.child("additionalProperties", "additional-value");
            height = self.nested(schema, values, depth)?;
            self.claim(&place.child("additionalProperties", "additional-kv"));
        }
        for (name, child) in properties.into_iter().flatten() {
            let escaped = name.replace('~', "~0").replace('/', "~1");
            let property = place.child(&format!("properties/{escaped}"), name);
            self.claim_members(&property);
            height = height.max(self.nested(child, property, depth)?);
        }
        Ok(height)
    }

    fn literals(
        &mut self,
        object: &Map<String, Value>,
        kinds: &[&str],
        place: &Place,
    ) -> InferenceResult<()> {
        if object.contains_key("const") && object.contains_key("enum") {
            return Err(place.invalid("const and enum cannot be combined"));
        }
        if let Some(value) = object.get("const") {
            literal(value, kinds, place)?;
        }
        if let Some(values) = object.get("enum") {
            let values = values
                .as_array()
                .filter(|values| !values.is_empty())
                .ok_or_else(|| place.invalid("enum must be a nonempty array"))?;
            self.spend(values.len(), place)?;
            for value in values {
                literal(value, kinds, place)?;
            }
        }
        Ok(())
    }

    fn spend(&mut self, nodes: usize, place: &Place) -> InferenceResult<()> {
        self.nodes_left = self
            .nodes_left
            .checked_sub(nodes)
            .ok_or_else(|| place.invalid("schema exceeds depth or node limit"))?;
        Ok(())
    }
}

fn within_depth(depth: usize, place: &Place) -> InferenceResult<()> {
    if depth > MAX_DEPTH {
        return Err(place.invalid("schema exceeds depth or node limit"));
    }
    Ok(())
}

/// Keywords that describe a value without changing which ones are valid.
fn is_annotation(key: &str, value: &Value) -> bool {
    match key {
        "nullable" => value == false,
        "title" | "description" => value.is_string(),
        "default" | "examples" => true,
        _ => false,
    }
}

/// Root keywords that belong to the document. A definition is checked where it
/// is referenced.
fn is_document_keyword(key: &str, value: &Value) -> bool {
    match key {
        "$schema" => value.is_string(),
        "$defs" | "definitions" => value.is_object(),
        _ => false,
    }
}

/// The keywords of a schema that constrain its value.
fn asserted(object: &Map<String, Value>, depth: usize) -> Vec<&str> {
    object
        .iter()
        .filter(|(key, value)| {
            !(is_annotation(key, value) || depth == 0 && is_document_keyword(key, value))
        })
        .map(|(key, _)| key.as_str())
        .collect()
}

fn only(asserted: &[&str], supported: &[&str], place: &Place) -> InferenceResult<()> {
    match asserted.iter().find(|key| !supported.contains(key)) {
        Some(key) => Err(place.invalid(&format!("unsupported or malformed keyword {key:?}"))),
        None => Ok(()),
    }
}

fn kinds_of<'a>(kinds: &'a Value, place: &Place) -> InferenceResult<Vec<&'a str>> {
    let names: Option<Vec<&str>> = match kinds {
        Value::Array(kinds) => kinds.iter().map(Value::as_str).collect(),
        kind => kind.as_str().map(|kind| vec![kind]),
    };
    names
        .filter(|names| {
            let distinct: HashSet<_> = names.iter().collect();
            let known =
                |name: &&str| matches!(*name, "object" | "array") || SCALAR_KINDS.contains(name);
            !names.is_empty() && distinct.len() == names.len() && names.iter().all(known)
        })
        .ok_or_else(|| place.invalid("unsupported schema type"))
}

/// The keywords that at least one of the listed types enforces.
fn assertions_of(kinds: &[&str]) -> Vec<&'static str> {
    let mut supported = vec!["type"];
    for kind in kinds {
        supported.extend(match *kind {
            "object" => &["properties", "required", "additionalProperties"][..],
            "array" => &["items"],
            "integer" => &[
                "const",
                "enum",
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
            ],
            _ => &["const", "enum"],
        });
    }
    supported
}

fn required_names(
    required: Option<&Value>,
    properties: Option<&Map<String, Value>>,
    place: &Place,
) -> InferenceResult<()> {
    let Some(required) = required else {
        return Ok(());
    };
    let required = required
        .as_array()
        .ok_or_else(|| place.invalid("required must be an array"))?;
    let mut names = HashSet::new();
    for name in required {
        let name = name
            .as_str()
            .ok_or_else(|| place.invalid("required entries must be strings"))?;
        let declared = properties.is_some_and(|properties| properties.contains_key(name));
        if !declared || !names.insert(name) {
            return Err(place.invalid("required names must be unique declared properties"));
        }
    }
    Ok(())
}

fn literal(value: &Value, kinds: &[&str], place: &Place) -> InferenceResult<()> {
    let matches = kinds.iter().any(|kind| match *kind {
        "string" => value.as_str().is_some_and(|s| s.len() <= 8192),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => false,
    });
    if !matches {
        return Err(place.invalid("literal must match its declared type and size limit"));
    }
    Ok(())
}

/// Checks the bounds of an integer. The converter writes a range with two ends
/// exactly. With one end, it lets numbers below a minimum such as 100 through,
/// and gets a negative maximum wrong too.
fn integer_range(
    object: &Map<String, Value>,
    kinds: &[&str],
    place: &Place,
) -> InferenceResult<()> {
    let low = integer_bound(object, "minimum", "exclusiveMinimum", 1, place)?;
    let high = integer_bound(object, "maximum", "exclusiveMaximum", -1, place)?;
    if low.is_none() && high.is_none() {
        return Ok(());
    }
    // The converter bounds neither a number nor a literal.
    if kinds.contains(&"number") || object.contains_key("enum") || object.contains_key("const") {
        return Err(place.invalid("bounds need an integer without number, enum or const"));
    }
    match (low, high) {
        (Some(low), Some(high)) if low > high => {
            Err(place.invalid("no integer fits between the bounds"))
        }
        (Some(low), None) if low > 99 => {
            Err(place.invalid("an integer minimum above 99 needs a maximum"))
        }
        (None, Some(high)) if high < 0 => {
            Err(place.invalid("a negative integer maximum needs a minimum"))
        }
        _ => Ok(()),
    }
}

/// One end of an integer's range, `step` inside an exclusive bound. The
/// converter reads the exclusive bound only when there is no inclusive one.
fn integer_bound(
    object: &Map<String, Value>,
    inclusive: &str,
    exclusive: &str,
    step: i64,
    place: &Place,
) -> InferenceResult<Option<i64>> {
    let (bound, step) = match (object.get(inclusive), object.get(exclusive)) {
        (None, None) => return Ok(None),
        (Some(bound), None) => (bound, 0),
        (None, Some(bound)) => (bound, step),
        (Some(_), Some(_)) => {
            return Err(place.invalid(&format!("{inclusive} and {exclusive} cannot be combined")));
        }
    };
    bound
        .as_i64()
        .filter(|bound| bound.unsigned_abs() <= MAX_INTEGER_BOUND)
        .map(|bound| Some(bound + step))
        .ok_or_else(|| {
            place.invalid(&format!(
                "integer bounds must be integers from -{MAX_INTEGER_BOUND} to {MAX_INTEGER_BOUND}"
            ))
        })
}

/// The converter's spelling of a rule name: each run of characters other than
/// ASCII letters, digits and `-` becomes one `-`.
fn rule_name(name: &str) -> String {
    let mut rule = String::with_capacity(name.len());
    let mut in_run = false;
    for c in name.chars() {
        let kept = c.is_ascii_alphanumeric() || c == '-';
        if kept {
            rule.push(c);
        } else if !in_run {
            rule.push('-');
        }
        in_run = !kept;
    }
    rule
}

/// Whether a reference spells a character as `~0` or `~1`, as a JSON pointer
/// does, or as `%` and two hex digits, as a URI does. The converter would look
/// for a member with that spelling as its name.
fn has_escape(reference: &str) -> bool {
    let bytes = reference.as_bytes();
    bytes.windows(2).any(|pair| matches!(pair, b"~0" | b"~1"))
        || bytes.windows(3).any(|part| {
            part[0] == b'%' && part[1].is_ascii_hexdigit() && part[2].is_ascii_hexdigit()
        })
}

fn fingerprint(rule: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    rule.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn strict(schema: &Value) -> InferenceResult<()> {
        validate(schema, true)
    }

    fn message(result: InferenceResult<()>) -> String {
        result.unwrap_err().body().error.message
    }

    /// An object with one property per definition, each a reference to it.
    fn referencing(definitions: &Value) -> Value {
        let properties: Map<String, Value> = definitions
            .as_object()
            .unwrap()
            .keys()
            .enumerate()
            .map(|(index, name)| {
                (
                    format!("p{index}"),
                    json!({"$ref": format!("#/$defs/{name}")}),
                )
            })
            .collect();
        json!({"type":"object","properties":properties,"additionalProperties":false,
            "$defs":definitions})
    }

    #[test]
    fn admits_closed_objects_arrays_and_typed_scalar_literals() {
        strict(&json!({"type":"object","additionalProperties":false,
            "required":["answer"], "properties":{"answer":{"type":"integer","const":7},
                "tags":{"type":"array","items":{"type":"string","enum":["a","b"]}}}}))
        .unwrap();
    }

    #[test]
    fn admits_nested_unconstrained_and_annotated_schemas() {
        for child in [
            json!({}),
            json!({"title":"Any JSON","description":"Any value","default":{},"examples":[1]}),
        ] {
            strict(&json!({"type":"array","items":child})).unwrap();
            strict(&json!({"type":"object","additionalProperties":false,
                "properties":{"value":child},"required":["value"]}))
            .unwrap();
        }
    }

    #[test]
    fn admits_the_schemas_client_libraries_send() {
        let clients: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/client-response-schemas.json"
        ))
        .unwrap();
        assert_eq!(clients.len(), 16);
        for client in &clients {
            let format = ResponseFormat::from(json!({"type":"json_schema",
                "json_schema":{"name":"r","strict":true,"schema":client["schema"]}}));
            response_schema(&format)
                .unwrap_or_else(|error| panic!("{}: {error}", client["source"]));
        }
    }

    #[test]
    fn admits_unions_and_lists_of_types() {
        for schema in [
            json!({"type":["string","null"]}),
            json!({"type":["string","null"],"enum":["a",null]}),
            json!({"type":["object","null"],"properties":{"a":{"type":"string"}},
                "additionalProperties":false}),
            json!({"type":["array","null"],"items":{"type":"integer"}}),
            json!({"enum":["a",1,null]}),
            json!({"anyOf":[{"type":"integer"},{"type":"null"}],"title":"Count","default":null}),
        ] {
            strict(&schema).unwrap_or_else(|error| panic!("{schema}: {error}"));
        }
        for schema in [
            json!({"type":[]}),
            json!({"type":["string","string"]}),
            json!({"type":["string","date"]}),
            json!({"type":["string","null"],"enum":["a",1]}),
            json!({"type":["string","null"],"properties":{}}),
            json!({"enum":[{"a":1}]}),
            json!({"anyOf":[]}),
            json!({"anyOf":{"type":"string"}}),
            json!({"anyOf":[{"type":"string"},{"type":"string","pattern":"^a$"}]}),
            json!({"type":"string","anyOf":[{"type":"string"}]}),
        ] {
            assert!(strict(&schema).is_err(), "{schema}");
        }
    }

    #[test]
    fn admits_the_integer_bounds_the_converter_writes_exactly() {
        let bounded = |bounds: Value| {
            let mut schema = json!({"type":"integer"});
            schema
                .as_object_mut()
                .unwrap()
                .extend(bounds.as_object().unwrap().clone());
            schema
        };
        for bounds in [
            json!({"minimum":-9007199254740991_i64,"maximum":9007199254740991_i64}),
            json!({"exclusiveMinimum":0,"maximum":9007199254740991_i64}),
            json!({"minimum":100,"maximum":100}),
            json!({"exclusiveMinimum":99,"exclusiveMaximum":101}),
            json!({"minimum":-9,"maximum":-1}),
            json!({"minimum":99}),
            json!({"exclusiveMinimum":98}),
            json!({"minimum":-1000}),
            json!({"maximum":0}),
            json!({"exclusiveMaximum":1}),
        ] {
            strict(&bounded(bounds.clone())).unwrap_or_else(|error| panic!("{bounds}: {error}"));
        }
        strict(&json!({"type":["integer","null"],"minimum":0,"maximum":9})).unwrap();
        for (bounds, reason) in [
            (json!({"minimum":100}), "needs a maximum"),
            (json!({"exclusiveMinimum":99}), "needs a maximum"),
            (json!({"maximum":-1}), "needs a minimum"),
            (json!({"exclusiveMaximum":0}), "needs a minimum"),
            (json!({"minimum":2,"maximum":1}), "no integer fits"),
            (
                json!({"exclusiveMinimum":1,"exclusiveMaximum":2}),
                "no integer fits",
            ),
            (
                json!({"minimum":1,"exclusiveMinimum":5}),
                "cannot be combined",
            ),
            (
                json!({"minimum":0,"exclusiveMinimum":true}),
                "cannot be combined",
            ),
            (json!({"minimum":0.5}), "must be integers"),
            (
                json!({"minimum":0,"maximum":9007199254740992_i64}),
                "must be integers",
            ),
            (
                json!({"minimum":0,"maximum":18446744073709551615_u64}),
                "must be integers",
            ),
            (json!({"minimum":1,"enum":[1,2]}), "without number, enum"),
            (json!({"maximum":1,"const":1}), "without number, enum"),
            (json!({"multipleOf":2}), "multipleOf"),
        ] {
            let message = message(strict(&bounded(bounds.clone())));
            assert!(message.contains(reason), "{bounds}: {message}");
        }
        for schema in [
            json!({"type":["integer","number"],"minimum":0}),
            json!({"type":"string","minimum":0}),
        ] {
            assert!(strict(&schema).is_err(), "{schema}");
        }
    }

    #[test]
    fn open_objects_require_a_format_that_is_not_strict() {
        for schema in [
            json!({"type":"object"}),
            json!({"type":"object","additionalProperties":true}),
            json!({"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}),
            json!({"type":"object","additionalProperties":{"type":"integer"}}),
        ] {
            validate(&schema, false).unwrap_or_else(|error| panic!("{schema}: {error}"));
            assert!(message(strict(&schema)).contains("additionalProperties:false"));
        }
        for schema in [
            json!({"type":"object","required":["undeclared"]}),
            json!({"type":"object","additionalProperties":{"type":"string","pattern":"^a$"}}),
            json!({"type":"object","additionalProperties":1}),
        ] {
            assert!(validate(&schema, false).is_err(), "{schema}");
        }
        for name in ["a\"b", "a\\b", "a]b", "^a"] {
            strict(
                &json!({"type":"object","properties":{name:{"type":"string"}},
                "additionalProperties":false}),
            )
            .unwrap();
        }
    }

    #[test]
    fn refuses_an_open_object_that_declares_properties() {
        let object = |additional: Value| {
            json!({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],
                "additionalProperties":additional})
        };
        for additional in [json!(true), json!({}), json!({"type":"string"})] {
            let open = object(additional);
            let mut nullable = open.clone();
            nullable["type"] = json!(["object", "null"]);
            for (schema, place) in [
                (open.clone(), "#:"),
                (nullable, "#/type:"),
                (json!({"type":"array","items":open}), "#/items:"),
                (json!({"anyOf":[{"type":"null"},open]}), "#/anyOf/1:"),
                (
                    json!({"type":"object","additionalProperties":open}),
                    "#/additionalProperties:",
                ),
                (referencing(&json!({"A":open})), "#/$defs/A:"),
            ] {
                let refused = message(validate(&schema, false));
                assert!(
                    refused.contains(&format!("{place} additionalProperties beside properties")),
                    "{schema}: {refused}"
                );
            }
        }
        // An object without the keyword or without properties stays accepted.
        let mut closed = object(json!(false));
        validate(&closed, false).unwrap();
        closed
            .as_object_mut()
            .unwrap()
            .remove("additionalProperties");
        validate(&closed, false).unwrap();
        for schema in [
            json!({"type":"object","properties":{},"additionalProperties":true}),
            json!({"type":"object","additionalProperties":closed}),
        ] {
            validate(&schema, false).unwrap_or_else(|error| panic!("{schema}: {error}"));
        }
    }

    #[test]
    fn resolves_local_references_only() {
        strict(&json!({"type":"object","additionalProperties":false,
            "properties":{"a":{"type":"string"},"b":{"$ref":"#/properties/a","title":"B"},
                "c":{"anyOf":[{"type":"null"},{"$ref":"#/properties/c/anyOf/0"}]}}}))
        .unwrap();
        for reference in [
            json!("#"),
            json!("#/$defs/Missing"),
            json!("#/properties/a/type/x"),
            json!("other.json#/$defs/A"),
            json!("https://example.com/schema"),
            json!(1),
        ] {
            let schema = json!({"type":"object","additionalProperties":false,
                "properties":{"a":{"type":"string"},"b":{"$ref":reference}}});
            assert!(message(strict(&schema)).contains("$ref"), "{schema}");
        }
        let constrained = json!({"type":"array","items":{"$ref":"#/$defs/A","pattern":"^a$"},
            "$defs":{"A":{"type":"string"}}});
        assert!(message(strict(&constrained)).contains("pattern"));
    }

    #[test]
    fn refuses_a_reference_with_an_escape() {
        let text = json!({"type":"string"});
        let number = json!({"type":"integer"});
        for (written, name) in [
            ("a~1b", "a/b"),
            ("a~0b", "a~b"),
            ("a%20b", "a b"),
            ("%C3%84", "Ä"),
        ] {
            for definitions in [
                json!({name:text,written:number}),
                json!({written:number}),
                json!({name:text}),
            ] {
                let schema = json!({"$ref":format!("#/$defs/{written}"),"$defs":definitions});
                let refused = message(strict(&schema));
                assert!(refused.contains("escape in $ref"), "{schema}: {refused}");
            }
        }
        for name in ["a~b", "a~", "50%", "5%x", "Ä"] {
            strict(&referencing(&json!({name:text}))).unwrap();
        }
    }

    #[test]
    fn tells_an_unconstrained_root_from_a_reference_or_a_union() {
        for schema in [
            json!({}),
            json!({"$schema":"http://json-schema.org/draft-07/schema#","title":"Any","$defs":{}}),
        ] {
            strict(&schema).unwrap();
            assert!(accepts_any_value(&schema), "{schema}");
        }
        for schema in [
            json!({"$ref":"#/$defs/A","$defs":{"A":{"type":"string"}}}),
            json!({"anyOf":[{"type":"string"}]}),
            json!({"enum":["a"]}),
            json!({"type":"string"}),
        ] {
            strict(&schema).unwrap();
            assert!(!accepts_any_value(&schema), "{schema}");
        }
    }

    #[test]
    fn checks_a_definition_where_it_is_referenced() {
        let unsupported = json!({"A":{"type":"string","pattern":"^a$"}});
        assert!(message(strict(&referencing(&unsupported))).contains("#/$defs/A"));
        strict(&json!({"type":"null","$defs":unsupported})).unwrap();
        assert!(strict(&json!({"type":"array","items":{"type":"null","$defs":{}}})).is_err());
    }

    #[test]
    fn bounds_recursion_and_depth_through_references() {
        let tree = json!({"Tree":{"type":"object","additionalProperties":false,
            "properties":{"value":{"type":"integer"},
                "children":{"type":"array","items":{"$ref":"#/$defs/Tree"}}}}});
        strict(&referencing(&tree)).unwrap();

        // Each link adds two levels: the reference and the array around it.
        let chain = |links: usize| {
            let mut definitions = json!({"D0":{"type":"null"}});
            for link in 1..links {
                definitions[format!("D{link}")] = json!({"type":"array",
                    "items":{"$ref":format!("#/$defs/D{}", link - 1)}});
            }
            json!({"$ref":format!("#/$defs/D{}", links - 1),"$defs":definitions})
        };
        strict(&chain(16)).unwrap();
        assert!(message(strict(&chain(17))).contains("depth"));
        // The bound holds when shallow definitions were checked first.
        let mut warm = chain(17);
        let entry = warm.as_object_mut().unwrap().remove("$ref").unwrap();
        warm["anyOf"] = json!([{"$ref":"#/$defs/D8"},{"$ref":entry}]);
        assert!(message(strict(&warm)).contains("depth"));
    }

    #[test]
    fn refuses_a_definition_that_only_refers_to_itself() {
        let list = |name: &str| json!({"type":"array","items":{"$ref":format!("#/$defs/{name}")}});
        for definitions in [
            json!({"A":{"$ref":"#/$defs/A"}}),
            json!({"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}}),
            json!({"A":{"anyOf":[{"type":"null"},{"$ref":"#/$defs/A"}]}}),
            // The list reaches B first, through a value that ends the recursion.
            json!({"A":{"anyOf":[list("B"),{"$ref":"#/$defs/B"}]},"B":{"$ref":"#/$defs/A"}}),
        ] {
            let message = message(strict(&referencing(&definitions)));
            assert!(
                message.contains("only refers to itself"),
                "{definitions}: {message}"
            );
        }
        let ends = json!({"A":{"anyOf":[{"type":"null"},list("B")]},"B":{"$ref":"#/$defs/A"}});
        strict(&referencing(&ends)).unwrap();
    }

    #[test]
    fn refuses_definitions_the_converter_would_confuse() {
        let text = json!({"type":"string"});
        strict(&referencing(&json!({"Order":text,"OrderItem":text}))).unwrap();
        for definitions in [
            json!({"a.b":text,"a-b":text}),
            json!({"订单":text,"客户":text}),
            json!({"Order":{"type":"object","additionalProperties":false,
                "properties":{"item":text}},"Order_item":text}),
            json!({"Order":{"type":["null","object"],"additionalProperties":false,
                "properties":{"item":text}},"Order_1_item":text}),
        ] {
            assert!(strict(&referencing(&definitions)).is_err(), "{definitions}");
        }
    }

    #[test]
    fn numbers_the_rule_of_a_type_in_a_list_of_one() {
        let text = json!({"type":"string"});
        let order =
            json!({"type":["object"],"additionalProperties":false,"properties":{"item":text}});
        let list = json!({"type":["array"],"items":text});
        for (schema, name) in [
            (&order, "Order_0"),
            (&order, "Order_0_item"),
            (&order, "Order_0_item_kv"),
            (&list, "Order_0_item"),
        ] {
            let definitions = json!({"Order":schema,name:text});
            let refused = message(strict(&referencing(&definitions)));
            assert!(
                refused.contains("share the grammar rule"),
                "{name}: {refused}"
            );
        }
        for schema in [&order, &list] {
            strict(&referencing(&json!({"Order":schema,"Order_item":text}))).unwrap();
        }
    }

    #[test]
    fn refuses_definitions_named_like_the_rules_of_an_object() {
        let text = json!({"type":"string"});
        let order = |members: Value| json!({"type":"object","additionalProperties":false,"properties":members});
        let open = json!({"type":"object","additionalProperties":text});
        let item = order(json!({"item":text}));
        // The converter numbers the second of two rules with one name.
        let twins = order(json!({"a-b":{"enum":[1]},"a_b":{"enum":[2]}}));
        for (object, name) in [
            (&item, "Order_item_kv"),
            (&item, "Order_item_rest"),
            (&open, "Order_additional_kv"),
            (&twins, "Order_a_b0"),
            (&twins, "Order_a_b_kv0"),
        ] {
            let definitions = json!({"Order":object,name:text});
            let refused = message(validate(&referencing(&definitions), false));
            assert!(
                refused.contains("share the grammar rule"),
                "{name}: {refused}"
            );
        }
        for (object, name) in [
            (&item, "Order_item_key"),
            (&item, "Order_item0"),
            (&open, "Order_additional_k"),
            (&twins, "Order_a_b_0"),
        ] {
            let definitions = json!({"Order":object,name:text});
            validate(&referencing(&definitions), false).unwrap();
        }
    }

    #[test]
    fn bounds_depth_nodes_enums_and_literals() {
        let mut schema = json!({"type":"null"});
        for _ in 0..32 {
            schema = json!({"type":"array","items":schema});
        }
        strict(&schema).unwrap();
        assert!(strict(&json!({"type":"array","items":schema})).is_err());
        strict(&json!({"type":"string","const":"x".repeat(8192)})).unwrap();
        assert!(strict(&json!({"type":"string","const":"x".repeat(8193)})).is_err());
        strict(&json!({"type":"integer","enum":vec![0;4095]})).unwrap();
        assert!(strict(&json!({"type":"integer","enum":vec![0;4096]})).is_err());
        assert!(
            strict(&json!({"type":"array","items":{
                "type":"integer","enum":vec![0;4095]
            }}))
            .is_err()
        );
        assert!(
            strict(&json!({"type":"array","items":{
                "type":"integer","minimum":100
            }}))
            .is_err()
        );
    }

    #[test]
    fn rejects_malformed_and_unenforced_assertions() {
        for schema in [
            json!({"type":42}),
            json!({"type":"not-a-type"}),
            json!({"type":"string","nullable":"yes"}),
            json!({"type":"number","minimum":100}),
            json!({"type":"integer","const":"wrong"}),
            json!({"type":"string","pattern":"^a$"}),
            json!({"type":"integer","enum":[]}),
            json!({"type":"integer","const":1,"enum":[2]}),
            json!({"type":"array","items":[{"type":"integer"}]}),
            json!({"type":"object","properties":[],"additionalProperties":false}),
            json!({"type":"object","properties":{},"required":["x"],"additionalProperties":false}),
            json!({"type":"object","properties":{},"additionalProperties":true}),
            json!({"oneOf":[{"type":"integer"},{"type":"number"}]}),
        ] {
            assert!(strict(&schema).is_err(), "{schema}");
        }
    }
}
