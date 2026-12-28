#![cfg(test)]

use std::collections::{BTreeMap, HashMap};

use ailoop::{Tool, ToolJsonType, ailoop_tool};
use serde::Deserialize;
use serde_json::{Value, json};

#[ailoop_tool]
async fn maybe_greet(name: String, greeting: Option<String>) -> i32 {
    let _ = (name, greeting);
    0
}

#[ailoop_tool]
async fn lookup(values: HashMap<String, i64>) -> i32 {
    let _ = values;
    0
}

#[ailoop_tool]
async fn lookup_btree(values: BTreeMap<String, String>) -> i32 {
    let _ = values;
    0
}

#[ailoop_tool]
async fn pair(point: (i32, String)) -> i32 {
    let _ = point;
    0
}

#[derive(Debug, Deserialize, ToolJsonType)]
enum Color {
    Red,
    Green,
    Blue,
}

#[ailoop_tool]
async fn paint(color: Color) -> i32 {
    let _ = color;
    0
}

#[ailoop_tool(required(name))]
async fn explicit_required(name: String, greeting: Option<String>) -> i32 {
    let _ = (name, greeting);
    0
}

#[ailoop_tool(required(name, greeting))]
async fn explicit_required_overrides_inference(name: String, greeting: Option<String>) -> i32 {
    let _ = (name, greeting);
    0
}

#[ailoop_tool(required())]
async fn explicit_empty_required(name: String) -> i32 {
    let _ = name;
    0
}

#[test]
fn option_param_is_not_required_but_other_params_are() {
    let def = MaybeGreet.definition();
    let required = def.input_schema["required"].as_array().unwrap();
    let names: Vec<&str> = required.iter().filter_map(|v| v.as_str()).collect();
    assert_eq!(names, vec!["name"]);
}

#[test]
fn option_param_schema_uses_inner_type() {
    let def = MaybeGreet.definition();
    assert_eq!(
        def.input_schema["properties"]["greeting"]["type"], "string",
        "Option<String> should describe the inner type, not 'object'"
    );
}

#[test]
fn hashmap_string_v_renders_as_object_with_additional_properties() {
    let def = Lookup.definition();
    let schema = &def.input_schema["properties"]["values"];
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], json!({"type": "integer"}));
}

#[test]
fn btreemap_string_v_renders_as_object_with_additional_properties() {
    let def = LookupBtree.definition();
    let schema = &def.input_schema["properties"]["values"];
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], json!({"type": "string"}));
}

#[test]
fn tuple_param_renders_as_array_with_prefix_items() {
    let def = Pair.definition();
    let schema = &def.input_schema["properties"]["point"];
    assert_eq!(schema["type"], "array");
    assert_eq!(
        schema["prefixItems"],
        json!([{"type": "integer"}, {"type": "string"}])
    );
}

#[test]
fn c_style_enum_renders_as_string_enum_via_derive() {
    let def = Paint.definition();
    let schema = &def.input_schema["properties"]["color"];
    assert_eq!(schema["type"], "string");
    assert_eq!(schema["enum"], json!(["Red", "Green", "Blue"]));
}

#[test]
fn explicit_required_subset_wins_over_inference() {
    // Inference would mark `name` required; the explicit list does the
    // same here, so the override should match.
    let def = ExplicitRequired.definition();
    let required = def.input_schema["required"].as_array().unwrap();
    let names: Vec<&str> = required.iter().filter_map(|v| v.as_str()).collect();
    assert_eq!(names, vec!["name"]);
}

#[test]
fn explicit_required_can_force_optional_to_required() {
    // The user can override inference to require an `Option<T>` parameter.
    let def = ExplicitRequiredOverridesInference.definition();
    let required = def.input_schema["required"].as_array().unwrap();
    let names: Vec<&str> = required.iter().filter_map(|v| v.as_str()).collect();
    assert_eq!(names, vec!["name", "greeting"]);
}

#[test]
fn explicit_empty_required_overrides_inference() {
    // Even when inference would mark `name` as required, an explicit empty
    // `required()` wins and the array stays empty.
    let def = ExplicitEmptyRequired.definition();
    assert!(def.input_schema["required"].as_array().unwrap().is_empty());
}

#[test]
fn tojsontype_blanket_impls_compose() {
    // The trait impls in ailoop-tools should compose for nested generic
    // shapes, which is what a manual `impl ToolJsonType` would lean on.
    assert_eq!(
        <Vec<Color>>::json_type(),
        json!({
            "type": "array",
            "items": {"type": "string", "enum": ["Red", "Green", "Blue"]}
        })
    );
    assert_eq!(
        <Option<HashMap<String, i64>>>::json_type(),
        json!({"type": "object", "additionalProperties": {"type": "integer"}})
    );
}

#[ailoop_tool]
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per shape under test"
)]
async fn numbers(
    a_i8: i8,
    a_i16: i16,
    a_i32: i32,
    a_i64: i64,
    a_i128: i128,
    a_isize: isize,
    a_u8: u8,
    a_u16: u16,
    a_u32: u32,
    a_u64: u64,
    a_u128: u128,
    a_usize: usize,
    a_f32: f32,
    a_f64: f64,
) {
    let _ = (a_i8, a_i16, a_i32, a_i64, a_i128, a_isize);
    let _ = (a_u8, a_u16, a_u32, a_u64, a_u128, a_usize);
    let _ = (a_f32, a_f64);
}

#[ailoop_tool]
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per shape under test"
)]
async fn nested_numbers(
    option_signed: Option<i32>,
    option_unsigned: Option<u32>,
    option_float: Option<f32>,
    vec_signed: Vec<i16>,
    vec_unsigned: Vec<u16>,
    vec_float: Vec<f64>,
    hash_signed: HashMap<String, i64>,
    hash_unsigned: HashMap<String, u64>,
    hash_float: HashMap<String, f32>,
    btree_signed: BTreeMap<String, i8>,
    btree_unsigned: BTreeMap<String, u8>,
    btree_float: BTreeMap<String, f64>,
    tuple: (isize, usize, f32),
    boxed: Box<u32>,
) {
    let _ = (option_signed, option_unsigned, option_float);
    let _ = (vec_signed, vec_unsigned, vec_float);
    let _ = (hash_signed, hash_unsigned, hash_float);
    let _ = (btree_signed, btree_unsigned, btree_float);
    let _ = (tuple, boxed);
}

fn signed() -> Value {
    json!({"type": "integer"})
}

fn unsigned() -> Value {
    json!({"type": "integer", "minimum": 0})
}

fn float() -> Value {
    json!({"type": "number"})
}

fn assert_params(schema: &Value, expected: Vec<(&str, Value)>) {
    let properties = schema["properties"].as_object().unwrap();
    assert_eq!(properties.len(), expected.len());
    for (name, mut fragment) in expected {
        fragment["description"] = json!("");
        assert_eq!(properties[name], fragment, "parameter {name}");
    }
}

#[test]
fn number_params_tell_integers_from_floats() {
    let schema = Numbers.definition().input_schema;
    assert_params(
        &schema,
        vec![
            ("a_i8", signed()),
            ("a_i16", signed()),
            ("a_i32", signed()),
            ("a_i64", signed()),
            ("a_i128", signed()),
            ("a_isize", signed()),
            ("a_u8", unsigned()),
            ("a_u16", unsigned()),
            ("a_u32", unsigned()),
            ("a_u64", unsigned()),
            ("a_u128", unsigned()),
            ("a_usize", unsigned()),
            ("a_f32", float()),
            ("a_f64", float()),
        ],
    );
    assert!(schema["properties"]["a_u8"]["minimum"].is_u64());
}

#[test]
fn nested_number_params_tell_integers_from_floats() {
    let array = |items: Value| json!({"type": "array", "items": items});
    let map = |values: Value| json!({"type": "object", "additionalProperties": values});

    let schema = NestedNumbers.definition().input_schema;
    assert_params(
        &schema,
        vec![
            ("option_signed", signed()),
            ("option_unsigned", unsigned()),
            ("option_float", float()),
            ("vec_signed", array(signed())),
            ("vec_unsigned", array(unsigned())),
            ("vec_float", array(float())),
            ("hash_signed", map(signed())),
            ("hash_unsigned", map(unsigned())),
            ("hash_float", map(float())),
            ("btree_signed", map(signed())),
            ("btree_unsigned", map(unsigned())),
            ("btree_float", map(float())),
            (
                "tuple",
                json!({"type": "array", "prefixItems": [signed(), unsigned(), float()]}),
            ),
            ("boxed", unsigned()),
        ],
    );
    assert!(schema["properties"]["boxed"]["minimum"].is_u64());
}

#[test]
fn tojsontype_number_impls_match_the_macro() {
    for schema in [
        i8::json_type(),
        i16::json_type(),
        i32::json_type(),
        i64::json_type(),
        i128::json_type(),
        isize::json_type(),
    ] {
        assert_eq!(schema, signed());
    }
    for schema in [
        u8::json_type(),
        u16::json_type(),
        u32::json_type(),
        u64::json_type(),
        u128::json_type(),
        usize::json_type(),
    ] {
        assert_eq!(schema, unsigned());
        assert!(schema["minimum"].is_u64());
    }
    for schema in [f32::json_type(), f64::json_type()] {
        assert_eq!(schema, float());
    }
}
