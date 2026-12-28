//! [`ToolRegistry`] container plus the [`Tool`] / [`ToolDyn`] trait
//! pair. The blanket `impl<T: Tool> ToolDyn for T` lets every typed
//! tool slot directly into the dynamic dispatch path used by the
//! engine.

use std::sync::{Arc, Mutex};

use ailoop_core::{EngineStop, ToolDefinition, ToolResultContent, ToolTag};
use indexmap::{IndexMap, IndexSet};
use serde::Serialize;

use crate::context::ToolContext;
use crate::errors::ToolRegistryError;

/// Owns every tool a [`Conversation`] can dispatch to and tracks which
/// of them are currently active.
///
/// Registration order matters: [`active_tools`](Self::active_tools)
/// iterates in insertion order (backed by [`IndexMap`]), and that
/// order is what the engine forwards in [`ChatRequest::tools`]. The
/// model sees tools in the same order the builder registered them.
///
/// `register` auto-activates the new tool. Capability filters
/// ([`activate_by_tags`](Self::activate_by_tags) /
/// [`deactivate_by_tags`](Self::deactivate_by_tags)) and the
/// [`deactivate_all`](Self::deactivate_all) reset operate on the
/// active set without touching registration.
///
/// [`Conversation`]: https://docs.rs/ailoop
/// [`ChatRequest::tools`]: ailoop_core::ChatRequest::tools
#[derive(Default)]
pub struct ToolRegistry {
    tools: IndexMap<String, Arc<dyn ToolDyn>>,
    active_tools: IndexSet<String>,
}

/// Typed tool entry point. Implement (or derive via
/// [`#[ailoop_tool]`](https://docs.rs/ailoop)) to expose a function
/// to the model with deserialized [`Args`](Self::Args) in and a
/// serializable [`Output`](Self::Output) out.
///
/// Every `Tool` is automatically a [`ToolDyn`] via the blanket impl,
/// so the same value can be registered with either
/// [`ConversationBuilder::tool`](https://docs.rs/ailoop) (typed,
/// preferred) or
/// [`ConversationBuilder::tool_dyn`](https://docs.rs/ailoop) (dynamic,
/// for plugin loaders / MCP).
pub trait Tool: Send + Sync + Sized {
    /// Wire-visible name of the tool. Must match
    /// `^[a-zA-Z0-9_-]{1,64}$` for Anthropic compatibility (Azure
    /// OpenAI is more permissive).
    const NAME: &'static str;

    /// See [`ToolDyn::concurrency_safe`]. `#[ailoop_tool(concurrency_safe)]`
    /// sets it to `true`.
    const CONCURRENCY_SAFE: bool = false;

    /// See [`ToolDyn::backgroundable`]. `#[ailoop_tool(backgroundable)]`
    /// sets it to `true`.
    const BACKGROUNDABLE: bool = false;

    /// See [`ToolDyn::cancel_policy`]. `#[ailoop_tool(cancel_await)]`
    /// sets it to [`CancelPolicy::Await`].
    const CANCEL_POLICY: CancelPolicy = CancelPolicy::Race;

    /// Argument struct deserialized from the model's JSON `input`.
    type Args: for<'a> serde::Deserialize<'a> + Send;
    /// Successful return value. Serialized back as the tool result;
    /// strings round-trip as a single
    /// [`ToolResultBlock::Text`](ailoop_core::ToolResultBlock::Text)
    /// inside [`ToolResultContent`], anything else is JSON-encoded
    /// into the same shape.
    type Output: Serialize + Send;
    /// Failure type. Surfaced to the model as a [`ToolResultContent`]
    /// with `is_error: true`, whose text comes from
    /// [`render_error`](Self::render_error) (by default, the error's
    /// `Display`); never reaches [`EngineError`](https://docs.rs/ailoop).
    type Error: std::error::Error + Send + Sync + 'static;

    /// JSON-Schema description of this tool that the model sees in
    /// every [`ChatRequest::tools`] entry. Typically derived by the
    /// [`#[ailoop_tool]`](https://docs.rs/ailoop) macro from the
    /// function signature plus optional doc-comments.
    ///
    /// [`ChatRequest::tools`]: ailoop_core::ChatRequest::tools
    fn definition(&self) -> ToolDefinition;
    /// Invoke the tool. The blanket [`ToolDyn::call`] impl
    /// deserializes the model's JSON into [`Args`](Self::Args),
    /// dispatches here, then serializes the result.
    ///
    /// `ctx` carries the [`RunId`](ailoop_core::RunId) /
    /// [`StepId`](ailoop_core::StepId) of the current dispatch and a
    /// [`ToolActivation`](crate::ToolActivation) handle into the per-run
    /// active set. Most handlers ignore it; meta-tools that load other
    /// tools on demand (`search_tools`, MCP discovery) call
    /// `ctx.tools().activate(name)` to expose tools on the next turn.
    fn call(
        &self,
        args: Self::Args,
        ctx: &ToolContext,
    ) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send;

    /// See [`ToolDyn::stopped_result`]. Defaults to `None`.
    fn stopped_result(&self, _why: &EngineStop) -> Option<ToolResultContent> {
        None
    }

    /// What the model reads when the arguments of a call don't
    /// deserialize into [`Args`](Self::Args). The blanket
    /// [`ToolDyn::call`] impl calls this instead of
    /// [`call`](Self::call), which does not run.
    ///
    /// Defaults to the text `Invalid args: {err}`.
    ///
    /// The result always has `is_error: true`, whatever the returned
    /// content says; its blocks are kept as they are.
    fn invalid_args(&self, err: serde_json::Error) -> ToolResultContent {
        ToolResultContent::error(format!("Invalid args: {err}"))
    }

    /// What the model reads when [`call`](Self::call) returns `Err`.
    /// The blanket [`ToolDyn::call`] impl calls this with that error.
    ///
    /// Defaults to the error's `Display` text.
    ///
    /// The result always has `is_error: true`, whatever the returned
    /// content says; its blocks are kept as they are.
    fn render_error(&self, err: &Self::Error) -> ToolResultContent {
        ToolResultContent::error(err.to_string())
    }
}

/// Object-safe sibling of [`Tool`] used wherever the registry needs
/// `Arc<dyn ToolDyn>` — runtime tool discovery (MCP, plugin loaders,
/// config-driven catalogs). The blanket `impl<T: Tool> ToolDyn for T`
/// promotes every static tool to a dynamic one for free.
///
/// Implementing `ToolDyn` directly is the right move for tools whose
/// names or schemas come from a server. For everything else, prefer
/// [`Tool`] + the blanket impl: typed args, no manual JSON parsing.
#[async_trait::async_trait]
pub trait ToolDyn: Send + Sync {
    /// Wire-visible name. The blanket impl returns `T::NAME`; manual
    /// impls (MCP) return the engine-facing composed name (e.g.
    /// `mcp__time__get_current_time`), usually a field of the tool.
    fn name(&self) -> &str;
    /// Tool definition the engine forwards to the provider.
    fn tool_definition(&self) -> ToolDefinition;
    /// Dispatch a tool call. Errors that originate inside the tool
    /// (bad args, exception during execution) come back as a
    /// [`ToolResultContent`] with `is_error: true` so the model sees
    /// them as a tool reply — never as `Err`. The `Result`-shaped
    /// surface for transport-level failures lives on
    /// [`ToolRegistry::tool_call`].
    ///
    /// For a typed [`Tool`], what the model reads for bad args or an `Err`
    /// comes from [`Tool::invalid_args`] and [`Tool::render_error`].
    ///
    /// `ctx` carries per-dispatch identifiers and a
    /// [`ToolActivation`](crate::ToolActivation) handle for tools
    /// that need to mutate the active set (deferred / dynamic
    /// tool loading). Handlers that don't need it simply ignore
    /// the parameter.
    async fn call(&self, args: serde_json::Value, ctx: &ToolContext) -> ToolResultContent;

    /// Whether calls to this tool may run at the same time as other
    /// calls of the same step to tools that also say so. Only takes
    /// effect when the run allows it (`RunConfig::tool_concurrency`,
    /// `ConversationBuilder::tool_concurrency`). Defaults to `false`:
    /// return `true` only when concurrent calls cannot interfere, e.g.
    /// reads with no shared mutable state.
    fn concurrency_safe(&self) -> bool {
        false
    }

    /// Whether a running call to this tool may be moved to the
    /// background with `RunControl::background_tool`: answered at once
    /// with a provisional result while the tool keeps running in a task
    /// of its own, outside the run, its real result delivered later.
    /// Defaults to `false`. Return `true` only when the tool can finish
    /// on its own after the run moves on or ends, holds no state tied
    /// to the run, and its result still makes sense to the model a
    /// few turns later (a long build, a slow external job).
    ///
    /// With a `RunControl` on the run, every call to such a tool runs
    /// in a `tokio` task from the start (so it can be moved without
    /// being restarted), with a cancellation token the engine fires
    /// on the run's behalf until the call is moved.
    fn backgroundable(&self) -> bool {
        false
    }

    /// What the engine does with a running call to this tool when the
    /// call is cancelled. Defaults to [`CancelPolicy::Race`]; see
    /// [`CancelPolicy`] for which cancellations it covers.
    fn cancel_policy(&self) -> CancelPolicy {
        CancelPolicy::Race
    }

    /// What the model reads as the result of a call to this tool that
    /// the engine cut off or did not run, `why` saying which. `None`,
    /// the default, falls back to the conversation's text or, without
    /// one, to the engine's.
    ///
    /// The engine records the returned content with `is_error: true`.
    ///
    /// With [`CancelPolicy::Await`], when the engine waits for the call
    /// and records what it returns, this is not called.
    ///
    /// It may run inside a `Drop`, so it must not block or panic.
    fn stopped_result(&self, _why: &EngineStop) -> Option<ToolResultContent> {
        None
    }
}

/// What the engine does with a running tool call when that call is
/// cancelled, as reported by [`ToolDyn::cancel_policy`].
///
/// The policy applies to
/// [`RunControl::cancel_tool`](ailoop_core::RunControl::cancel_tool),
/// [`RunControl::cancel_background_tool`](ailoop_core::RunControl::cancel_background_tool)
/// and cancellation of the whole run through
/// [`RunConfig::cancellation`](ailoop_core::RunConfig::cancellation).
/// It does not apply to the run timeout
/// ([`RunConfig::timeout`](ailoop_core::RunConfig::timeout)): when the
/// run times out the engine never waits and drops the call as with
/// [`Race`](Self::Race), even one it was already waiting for after a
/// cancellation.
///
/// A dropped run stream cannot wait for anything either: dropping it
/// drops every call still running. A tool that must never be left half
/// done has to spawn its own task for the work that must finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CancelPolicy {
    /// On cancellation the engine drops the call without waiting for it.
    #[default]
    Race,
    /// On cancellation the engine fires the call's cancellation token
    /// ([`ToolContext::cancellation`]), waits for the call to return,
    /// and records whatever it returns as the call's result.
    Await,
}

#[async_trait::async_trait]
impl<T: Tool> ToolDyn for T {
    fn name(&self) -> &str {
        T::NAME
    }

    fn concurrency_safe(&self) -> bool {
        T::CONCURRENCY_SAFE
    }

    fn backgroundable(&self) -> bool {
        T::BACKGROUNDABLE
    }

    fn cancel_policy(&self) -> CancelPolicy {
        T::CANCEL_POLICY
    }

    fn stopped_result(&self, why: &EngineStop) -> Option<ToolResultContent> {
        T::stopped_result(self, why)
    }

    fn tool_definition(&self) -> ToolDefinition {
        T::definition(self)
    }

    async fn call(&self, args: serde_json::Value, ctx: &ToolContext) -> ToolResultContent {
        let typed: T::Args = match serde_json::from_value(args) {
            Ok(a) => a,
            Err(e) => return self.invalid_args(e).with_is_error(true),
        };

        match T::call(self, typed, ctx).await {
            Ok(out) => match serde_json::to_value(&out) {
                Ok(serde_json::Value::String(s)) => ToolResultContent::text(s),
                Ok(v) => ToolResultContent::text(v.to_string()),
                Err(e) => ToolResultContent::error(format!("Failed to serialize tool output: {e}")),
            },
            Err(e) => self.render_error(&e).with_is_error(true),
        }
    }
}

impl ToolRegistry {
    /// Build an empty registry with no tools and no active set. Same
    /// as [`ToolRegistry::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Look up `name` and dispatch the call with a freshly built
    /// detached [`ToolContext`]. Convenience entry point for
    /// standalone callers (tests, scripts) that don't carry an
    /// engine-issued context. Returns [`ToolRegistryError::NotFound`]
    /// when no tool with that name was registered (the engine handles
    /// this in-band by feeding an `Error` tool result back to the
    /// model rather than aborting the run). Tool-internal failures
    /// come back inside the [`ToolResultContent`] payload — they do
    /// not surface as `Err` here.
    pub async fn tool_call(
        &self,
        name: &str,
        args: serde_json::Value,
    ) -> Result<ToolResultContent, ToolRegistryError> {
        self.tool_call_with_ctx(name, args, &ToolContext::detached())
            .await
    }

    /// Look up `name` and dispatch the call, threading the supplied
    /// [`ToolContext`] through to the handler. The engine uses this
    /// path with a per-dispatch context so handlers can mutate the
    /// per-run active set; standalone callers prefer
    /// [`Self::tool_call`].
    pub async fn tool_call_with_ctx(
        &self,
        name: &str,
        args: serde_json::Value,
        ctx: &ToolContext,
    ) -> Result<ToolResultContent, ToolRegistryError> {
        let tool = self
            .tools
            .get(name)
            .ok_or_else(|| ToolRegistryError::NotFound(name.into()))?;

        Ok(tool.call(args, ctx).await)
    }

    /// Return a shared snapshot of the catalog (every registered
    /// tool, by name, in registration order). The engine takes one
    /// at the start of each run and hands it to every per-dispatch
    /// [`ToolActivation`](crate::ToolActivation) so that `list_*` reads are cheap and don't
    /// reach back into the registry.
    ///
    /// Engine plumbing, hidden from the docs and not covered by semver:
    /// its signature may change in any release.
    #[doc(hidden)]
    pub fn catalog_arc(&self) -> Arc<IndexMap<String, Arc<dyn ToolDyn>>> {
        Arc::new(self.tools.clone())
    }

    /// Build a fresh per-run active-set handle initialised from the
    /// current active set. Returns the `Arc<Mutex<...>>` the engine
    /// hands to every [`ToolActivation`](crate::ToolActivation) for this run; mutations
    /// inside a tool handler are visible to the engine on the next
    /// turn without touching the underlying registry.
    ///
    /// Engine plumbing, hidden from the docs and not covered by semver:
    /// its signature may change in any release.
    #[doc(hidden)]
    pub fn snapshot_active(&self) -> Arc<Mutex<IndexSet<String>>> {
        Arc::new(Mutex::new(self.active_tools.clone()))
    }

    /// Iterate over the currently active tools in registration
    /// (insertion) order. The engine uses this to assemble
    /// [`ChatRequest::tools`] before each turn, so the model sees
    /// tools in the order the builder registered them.
    ///
    /// [`ChatRequest::tools`]: ailoop_core::ChatRequest::tools
    pub fn active_tools(&self) -> impl Iterator<Item = &Arc<dyn ToolDyn>> {
        self.tools
            .iter()
            .filter(|(name, _)| self.active_tools.contains(*name))
            .map(|(_, tool)| tool)
    }

    /// Iterate over registered-but-inactive tools, in registration
    /// order. The complement of [`active_tools`](Self::active_tools).
    pub fn inactive_tools(&self) -> impl Iterator<Item = &Arc<dyn ToolDyn>> {
        self.tools
            .iter()
            .filter(|(name, _)| !self.active_tools.contains(*name))
            .map(|(_, tool)| tool)
    }

    /// Iterate over every registered tool (active + inactive), in
    /// registration order. This is the full catalog a handler can
    /// reach through [`ToolActivation::activate`](crate::ToolActivation::activate),
    /// so anything that must hold for every tool the run could
    /// dispatch (approval gating, auditing) should be computed over it
    /// rather than over [`active_tools`](Self::active_tools).
    pub fn all_tools(&self) -> impl Iterator<Item = &Arc<dyn ToolDyn>> {
        self.tools.values()
    }

    /// Register `tool` and mark it active. Returns
    /// [`ToolRegistryError::AlreadyRegistered`] when a tool with the
    /// same wire name is already present — names are unique across
    /// the registry. Auto-activation matches the convention that a
    /// freshly registered tool should be reachable without a separate
    /// activation step; capability filters can subtract from the
    /// active set after the fact.
    pub fn register(&mut self, tool: Arc<dyn ToolDyn>) -> Result<(), ToolRegistryError> {
        let name = tool.tool_definition().name;
        if self.tools.contains_key(&name) {
            return Err(ToolRegistryError::AlreadyRegistered(name));
        }

        self.active_tools.insert(name.clone());
        self.tools.insert(name, tool);
        Ok(())
    }

    /// Add `tool_name` to the active set. Returns
    /// [`ToolRegistryError::NotFound`] when the tool was never
    /// registered. No-op when the tool is already active.
    pub fn activate(&mut self, tool_name: &str) -> Result<(), ToolRegistryError> {
        if !self.tools.contains_key(tool_name) {
            return Err(ToolRegistryError::NotFound(tool_name.to_string()));
        }
        self.active_tools.insert(tool_name.into());
        Ok(())
    }

    /// Remove `tool_name` from the active set. Silent no-op for an
    /// unknown name (asymmetric with
    /// [`activate`](Self::activate), which errors): the
    /// "tool is no longer active" state is the same whether the tool
    /// exists or not, so the call is idempotent.
    pub fn deactivate(&mut self, tool_name: &str) -> Result<(), ToolRegistryError> {
        self.active_tools.shift_remove(tool_name);
        Ok(())
    }

    /// Activate every registered tool whose declared tags overlap with `tags`.
    ///
    /// Additive: tools already active stay active. Tools with no declared
    /// tags are never matched.
    pub fn activate_by_tags(&mut self, tags: &[ToolTag]) {
        let to_activate: Vec<String> = self
            .tools
            .iter()
            .filter_map(|(name, tool)| {
                let def = tool.tool_definition();
                def.tags
                    .iter()
                    .any(|t| tags.contains(t))
                    .then(|| name.clone())
            })
            .collect();

        for name in to_activate {
            self.active_tools.insert(name);
        }
    }

    /// Deactivate every registered tool whose declared tags overlap with `tags`.
    ///
    /// Subtractive: tools with no declared tags are never matched and stay
    /// in whichever state they were.
    pub fn deactivate_by_tags(&mut self, tags: &[ToolTag]) {
        let to_deactivate: Vec<String> = self
            .tools
            .iter()
            .filter_map(|(name, tool)| {
                let def = tool.tool_definition();
                def.tags
                    .iter()
                    .any(|t| tags.contains(t))
                    .then(|| name.clone())
            })
            .collect();

        for name in to_deactivate {
            self.active_tools.shift_remove(&name);
        }
    }

    /// Unregister every tool whose declared tags do **not** overlap with
    /// `tags`, keeping only the matching ones in the catalog.
    ///
    /// Unlike [`deactivate_by_tags`](Self::deactivate_by_tags) this
    /// removes the tools: they can no longer be dispatched or activated
    /// at runtime. Tools with no declared tags are always removed; an
    /// empty `tags` slice empties the registry. Kept tools keep their
    /// active / inactive state.
    pub fn retain_by_tags(&mut self, tags: &[ToolTag]) {
        self.tools
            .retain(|_, tool| tool.tool_definition().tags.iter().any(|t| tags.contains(t)));
        let tools = &self.tools;
        self.active_tools.retain(|name| tools.contains_key(name));
    }

    /// Clear the active set. Every registered tool becomes inactive.
    pub fn deactivate_all(&mut self) {
        self.active_tools.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ailoop_core::{ToolDefinition, ToolResultBlock, ToolTag};
    use serde::Deserialize;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::NamedTempFile;

    fn temp_with_content(content: &str) -> NamedTempFile {
        let mut tmp = NamedTempFile::new().unwrap();
        write!(tmp, "{content}").unwrap();
        tmp
    }

    #[derive(Deserialize)]
    struct ReadFileArgs {
        path: String,
    }

    struct ReadFile;

    impl Tool for ReadFile {
        const NAME: &'static str = "read_file";

        type Args = ReadFileArgs;
        type Error = std::io::Error;
        type Output = String;

        async fn call(
            &self,
            args: Self::Args,
            _ctx: &ToolContext,
        ) -> Result<Self::Output, Self::Error> {
            std::fs::read_to_string(&args.path)
        }

        fn definition(&self) -> ToolDefinition {
            let parameters = serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "path to read file" },
                },
                "required": []
            });

            ToolDefinition::new(Self::NAME, "read file from path", parameters, vec![])
        }
    }

    struct Explains;

    impl Tool for Explains {
        const NAME: &'static str = "explains";

        type Args = ReadFileArgs;
        type Error = std::io::Error;
        type Output = String;

        async fn call(
            &self,
            args: Self::Args,
            _ctx: &ToolContext,
        ) -> Result<Self::Output, Self::Error> {
            Ok(args.path)
        }

        fn definition(&self) -> ToolDefinition {
            ToolDefinition::new(Self::NAME, "explains", serde_json::json!({}), vec![])
        }

        fn stopped_result(&self, why: &EngineStop) -> Option<ToolResultContent> {
            Some(ToolResultContent::text(format!("{why:?}")))
        }
    }

    /// A typed tool's stopped-call text reaches the engine through the
    /// `dyn ToolDyn` it dispatches to; a tool that defines none gives
    /// `None`.
    #[test]
    fn typed_tool_stopped_result_through_dyn() {
        let why = EngineStop::CancelledBeforeRun;
        let explains: Arc<dyn ToolDyn> = Arc::new(Explains);
        assert_eq!(
            explains.stopped_result(&why),
            Some(ToolResultContent::text(format!("{why:?}")))
        );
        let silent: Arc<dyn ToolDyn> = Arc::new(ReadFile);
        assert_eq!(silent.stopped_result(&why), None);
    }

    #[derive(Deserialize)]
    struct OwnTextsArgs {
        fail: bool,
    }

    #[derive(Default)]
    struct OwnTexts {
        runs: AtomicUsize,
        renders: AtomicUsize,
    }

    impl Tool for OwnTexts {
        const NAME: &'static str = "own_texts";

        type Args = OwnTextsArgs;
        type Error = std::io::Error;
        type Output = String;

        async fn call(
            &self,
            args: Self::Args,
            _ctx: &ToolContext,
        ) -> Result<Self::Output, Self::Error> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            if args.fail {
                Err(std::io::Error::other("boom"))
            } else {
                Ok("done".into())
            }
        }

        fn definition(&self) -> ToolDefinition {
            ToolDefinition::new(Self::NAME, "own texts", serde_json::json!({}), vec![])
        }

        fn invalid_args(&self, err: serde_json::Error) -> ToolResultContent {
            self.renders.fetch_add(1, Ordering::SeqCst);
            ToolResultContent::text(format!("bad arguments: {err}"))
        }

        fn render_error(&self, err: &Self::Error) -> ToolResultContent {
            self.renders.fetch_add(1, Ordering::SeqCst);
            ToolResultContent::from_blocks(vec![
                ToolResultBlock::text(format!("failed: {err}")),
                ToolResultBlock::text("try again"),
            ])
        }
    }

    #[tokio::test]
    async fn default_error_texts() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(ReadFile)).unwrap();

        let bad_args = serde_json::json!({ "path": 7 });
        let Err(args_error) = serde_json::from_value::<ReadFileArgs>(bad_args.clone()) else {
            panic!("arguments must not deserialize");
        };
        let result = registry.tool_call("read_file", bad_args).await.unwrap();
        assert_eq!(
            result,
            ToolResultContent::error(format!("Invalid args: {args_error}"))
        );

        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing");
        let io_error = std::fs::read_to_string(&missing).unwrap_err();
        let result = registry
            .tool_call("read_file", serde_json::json!({ "path": missing }))
            .await
            .unwrap();
        assert_eq!(result, ToolResultContent::error(io_error.to_string()));
    }

    #[tokio::test]
    async fn own_error_texts_are_always_errors() {
        let tool = Arc::new(OwnTexts::default());
        let mut registry = ToolRegistry::new();
        registry.register(tool.clone()).unwrap();

        let bad_args = serde_json::json!({ "fail": "yes" });
        let Err(args_error) = serde_json::from_value::<OwnTextsArgs>(bad_args.clone()) else {
            panic!("arguments must not deserialize");
        };
        let result = registry.tool_call("own_texts", bad_args).await.unwrap();
        assert_eq!(
            result,
            ToolResultContent::error(format!("bad arguments: {args_error}"))
        );
        assert_eq!(tool.runs.load(Ordering::SeqCst), 0);

        let result = registry
            .tool_call("own_texts", serde_json::json!({ "fail": true }))
            .await
            .unwrap();
        assert_eq!(
            result,
            ToolResultContent::from_blocks(vec![
                ToolResultBlock::text("failed: boom"),
                ToolResultBlock::text("try again"),
            ])
            .with_is_error(true)
        );
    }

    #[tokio::test]
    async fn successful_call_renders_no_error_text() {
        let tool = Arc::new(OwnTexts::default());
        let mut registry = ToolRegistry::new();
        registry.register(tool.clone()).unwrap();

        let result = registry
            .tool_call("own_texts", serde_json::json!({ "fail": false }))
            .await
            .unwrap();

        assert_eq!(result, ToolResultContent::text("done"));
        assert_eq!(tool.renders.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn register_tools() {
        let mut registry = ToolRegistry::new();

        registry
            .register(Arc::new(ReadFile))
            .expect("Failed in registry tool");
    }

    #[tokio::test]
    async fn call_tool() {
        let mut registry = ToolRegistry::new();

        registry
            .register(Arc::new(ReadFile))
            .expect("Failed in registry tool");

        let path = temp_with_content("content");

        let result = registry
            .tool_call(
                "read_file",
                serde_json::json!({
                    "path": path.path()
                }),
            )
            .await
            .expect("Failed in read file");

        assert_eq!(result.as_text(), Some("content"));
        assert!(!result.is_error);
    }

    struct TaggedTool {
        name: &'static str,
        tags: Vec<ToolTag>,
    }

    #[async_trait::async_trait]
    impl ToolDyn for TaggedTool {
        fn name(&self) -> &str {
            self.name
        }

        fn tool_definition(&self) -> ToolDefinition {
            ToolDefinition::new(
                self.name,
                "tagged",
                serde_json::json!({"type":"object","properties":{},"required":[]}),
                self.tags.clone(),
            )
        }

        async fn call(&self, _args: serde_json::Value, _ctx: &ToolContext) -> ToolResultContent {
            ToolResultContent::text("")
        }
    }

    fn names<'a>(iter: impl Iterator<Item = &'a Arc<dyn ToolDyn>>) -> Vec<String> {
        iter.map(|t| t.tool_definition().name).collect()
    }

    #[test]
    fn register_auto_activates() {
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(TaggedTool {
                name: "fetch",
                tags: vec![ToolTag::ReadOnly, ToolTag::Network],
            }))
            .unwrap();

        assert_eq!(names(registry.active_tools()), vec!["fetch"]);
    }

    #[test]
    fn deactivate_tool_removes_from_active() {
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(TaggedTool {
                name: "fetch",
                tags: vec![ToolTag::ReadOnly],
            }))
            .unwrap();

        registry.deactivate("fetch").unwrap();
        assert!(names(registry.active_tools()).is_empty());
        assert_eq!(names(registry.inactive_tools()), vec!["fetch"]);
    }

    #[test]
    fn activate_by_tags_only_matches_overlapping() {
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(TaggedTool {
                name: "fetch",
                tags: vec![ToolTag::ReadOnly, ToolTag::Network],
            }))
            .unwrap();
        registry
            .register(Arc::new(TaggedTool {
                name: "rm",
                tags: vec![ToolTag::Destructive, ToolTag::WritesFiles],
            }))
            .unwrap();
        registry
            .register(Arc::new(TaggedTool {
                name: "noop",
                tags: vec![],
            }))
            .unwrap();

        registry.deactivate_all();
        registry.activate_by_tags(&[ToolTag::ReadOnly]);

        assert_eq!(names(registry.active_tools()), vec!["fetch"]);
    }

    #[test]
    fn deactivate_by_tags_removes_matching() {
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(TaggedTool {
                name: "fetch",
                tags: vec![ToolTag::ReadOnly],
            }))
            .unwrap();
        registry
            .register(Arc::new(TaggedTool {
                name: "rm",
                tags: vec![ToolTag::Destructive],
            }))
            .unwrap();

        registry.deactivate_by_tags(&[ToolTag::Destructive]);

        assert_eq!(names(registry.active_tools()), vec!["fetch"]);
    }

    #[test]
    fn untagged_tool_never_matches_capability_filter() {
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(TaggedTool {
                name: "noop",
                tags: vec![],
            }))
            .unwrap();

        registry.deactivate_all();
        registry.activate_by_tags(&[ToolTag::ReadOnly, ToolTag::Network]);

        assert!(names(registry.active_tools()).is_empty());
    }

    #[test]
    fn retain_by_tags_unregisters_non_matching() {
        let mut registry = ToolRegistry::new();
        for (name, tags) in [
            ("fetch", vec![ToolTag::ReadOnly]),
            ("rm", vec![ToolTag::Destructive]),
            ("noop", vec![]),
            ("lookup", vec![ToolTag::ReadOnly]),
        ] {
            registry
                .register(Arc::new(TaggedTool { name, tags }))
                .unwrap();
        }
        registry.deactivate("lookup").unwrap();

        registry.retain_by_tags(&[ToolTag::ReadOnly]);

        assert_eq!(names(registry.all_tools()), vec!["fetch", "lookup"]);
        assert_eq!(names(registry.active_tools()), vec!["fetch"]);
        assert!(matches!(
            registry.activate("rm"),
            Err(ToolRegistryError::NotFound(_))
        ));
    }
}
