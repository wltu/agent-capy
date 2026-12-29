//! Ergonomic Rust guest SDK for authoring `capy:tools@0.1.0` WASM components.
//!
//! # Example
//!
//! ```rust,ignore
//! use capy_wasm_sdk::{CapyTool, export_tool, log};
//! use schemars::JsonSchema;
//! use serde::Deserialize;
//!
//! #[derive(Deserialize, JsonSchema)]
//! struct EchoInput {
//!     /// Message to echo back.
//!     message: String,
//! }
//!
//! #[derive(Default)]
//! struct EchoTool;
//!
//! impl CapyTool for EchoTool {
//!     type Input = EchoInput;
//!
//!     fn name(&self) -> &'static str { "echo" }
//!     fn description(&self) -> &'static str { "Echo a message back." }
//!     fn is_read_only(&self) -> bool { true }
//!
//!     fn run(&self, input: Self::Input) -> Result<String, String> {
//!         log("info", "echoing message");
//!         Ok(input.message)
//!     }
//! }
//!
//! export_tool!(EchoTool);
//! ```

extern crate self as capy_wasm_sdk;

pub use schemars;
pub use serde;
pub use serde_json;

#[doc(hidden)]
pub use wit_bindgen as __wit_bindgen;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;

#[doc(hidden)]
pub mod __bindings {
    wit_bindgen::generate!({
        path: "../capy-wasm/wit/capy-tools.wit",
        world: "tool",
        pub_export_macro: true,
        export_macro_name: "__export_tool_component",
        default_bindings_module: "::capy_wasm_sdk::__bindings",
        runtime_path: "::capy_wasm_sdk::__wit_bindgen::rt",
    });
}

/// Trait implemented by Rust guest tools targeting `capy:tools@0.1.0`.
pub trait CapyTool {
    /// Typed JSON arguments struct. Doc comments on fields become property descriptions.
    type Input: DeserializeOwned + JsonSchema;

    /// Tool name (sanitized and namespaced as `wasm__<name>` by the host).
    fn name(&self) -> &'static str;

    /// Concise description exposed to the model.
    fn description(&self) -> &'static str;

    /// Whether the tool claims to be strictly read-only.
    ///
    /// Note that the host also independently checks the capability manifest
    /// (zero `write_paths` and `allow_network = false`) before treating a tool
    /// as read-only.
    fn is_read_only(&self) -> bool {
        false
    }

    /// Execute the tool with deserialized input, returning output text or an error message.
    fn run(&self, input: Self::Input) -> Result<String, String>;
}

/// Generates a clean, flat object JSON Schema string for `T`, matching
/// `capy_core::tool::flat_schema`.
pub fn schema_json<T: JsonSchema>() -> String {
    let mut schema = serde_json::to_value(schemars::schema_for!(T)).expect("schema is valid JSON");
    flatten_object_schema(&mut schema);
    serde_json::to_string(&schema).expect("flattened schema serializes to JSON")
}

fn flatten_object_schema(schema: &mut Value) {
    if !schema.is_object() {
        *schema = serde_json::json!({ "type": "object", "properties": {} });
        return;
    }
    let obj = schema.as_object_mut().expect("checked is_object");
    obj.remove("$schema");
    obj.remove("title");
    if obj.get("type").and_then(Value::as_str) != Some("object") {
        obj.insert("type".into(), Value::String("object".into()));
    }
    if !obj.get("properties").is_some_and(Value::is_object) {
        obj.insert("properties".into(), Value::Object(serde_json::Map::new()));
    }
    if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
        for prop in props.values_mut().filter_map(Value::as_object_mut) {
            prop.remove("format");
            if let Some(Value::Array(types)) = prop.get("type")
                && let Some(t) = types.iter().find(|t| *t != "null").cloned()
            {
                prop.insert("type".into(), t);
            }
        }
    }
}

/// Emits a structured log message to the capy host via `capy:tools/host.log`.
///
/// On non-`wasm32` native targets (e.g. host unit tests), this is a no-op.
pub fn log(level: &str, msg: &str) {
    #[cfg(target_arch = "wasm32")]
    {
        crate::__bindings::capy::tools::host::log(level, msg);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (level, msg);
    }
}

#[doc(hidden)]
pub fn __dispatch_run<T: CapyTool>(tool: &T, args_json: &str) -> Result<String, String> {
    let trimmed = args_json.trim();
    let raw = if trimmed.is_empty() { "{}" } else { trimmed };
    let input: T::Input = serde_json::from_str(raw)
        .map_err(|err| format!("invalid JSON arguments for tool `{}`: {err}", tool.name()))?;
    tool.run(input)
}

/// Exports a [`CapyTool`] implementation as a `capy:tools@0.1.0` WASM component.
///
/// - `export_tool!(MyTool);` constructs `MyTool` via `Default::default()`.
/// - `export_tool!(MyTool, MyTool::new());` constructs `MyTool` using the given expression.
#[macro_export]
macro_rules! export_tool {
    ($tool_ty:ty) => {
        $crate::export_tool!($tool_ty, <$tool_ty as ::core::default::Default>::default());
    };
    ($tool_ty:ty, $ctor:expr) => {
        const _: () = {
            struct __CapyToolGuest;

            impl $crate::__bindings::Guest for __CapyToolGuest {
                fn name() -> ::std::string::String {
                    let tool: $tool_ty = $ctor;
                    <$tool_ty as $crate::CapyTool>::name(&tool).to_owned()
                }

                fn description() -> ::std::string::String {
                    let tool: $tool_ty = $ctor;
                    <$tool_ty as $crate::CapyTool>::description(&tool).to_owned()
                }

                fn schema() -> ::std::string::String {
                    $crate::schema_json::<<$tool_ty as $crate::CapyTool>::Input>()
                }

                fn is_read_only() -> bool {
                    let tool: $tool_ty = $ctor;
                    <$tool_ty as $crate::CapyTool>::is_read_only(&tool)
                }

                fn run(
                    args_json: ::std::string::String,
                ) -> ::core::result::Result<::std::string::String, ::std::string::String> {
                    let tool: $tool_ty = $ctor;
                    $crate::__dispatch_run(&tool, &args_json)
                }
            }

            $crate::__bindings::__export_tool_component!(
                __CapyToolGuest with_types_in $crate::__bindings
            );
        };
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize, JsonSchema)]
    struct SampleInput {
        /// File path to inspect.
        path: Option<String>,
        /// Optional count limit.
        limit: Option<u64>,
    }

    #[derive(Default)]
    struct SampleTool;

    impl CapyTool for SampleTool {
        type Input = SampleInput;

        fn name(&self) -> &'static str {
            "sample"
        }

        fn description(&self) -> &'static str {
            "Sample tool for SDK tests."
        }

        fn is_read_only(&self) -> bool {
            true
        }

        fn run(&self, input: Self::Input) -> Result<String, String> {
            log("info", "sample running");
            Ok(format!("path={:?},limit={:?}", input.path, input.limit))
        }
    }

    #[test]
    fn schema_json_is_flat_object_without_meta_fields() {
        let raw = schema_json::<SampleInput>();
        let val: Value = serde_json::from_str(&raw).expect("valid JSON");
        assert_eq!(val["type"], "object");
        assert!(val.get("$schema").is_none());
        assert!(val.get("title").is_none());
        assert_eq!(val["properties"]["path"]["type"], "string");
        assert_eq!(val["properties"]["limit"]["type"], "integer");
        assert!(val["properties"]["limit"].get("format").is_none());
    }

    #[test]
    fn dispatch_run_parses_valid_and_reports_invalid_json() {
        let tool = SampleTool;
        let ok = __dispatch_run(&tool, r#"{"path":"src/lib.rs","limit":5}"#).unwrap();
        assert_eq!(ok, "path=Some(\"src/lib.rs\"),limit=Some(5)");

        let empty = __dispatch_run(&tool, "").unwrap();
        assert_eq!(empty, "path=None,limit=None");

        let err = __dispatch_run(&tool, "{not valid json").unwrap_err();
        assert!(err.contains("invalid JSON arguments for tool `sample`"));
    }
}
