#![cfg(test)]
#![forbid(unused_variables)]
#![deny(warnings, unfulfilled_lint_expectations)]

use ailoop::{Tool, ToolContext, ailoop_tool};

#[ailoop_tool(description = "async, with args, reads ctx")]
async fn async_args_ctx(text: String, ctx: &ToolContext) -> String {
    format!("{text}:{}", ctx.call_id())
}

#[ailoop_tool(description = "async, with args, no ctx")]
async fn async_args(text: String) -> String {
    text
}

#[ailoop_tool(description = "async, no args, reads ctx")]
async fn async_ctx(ctx: &ToolContext) -> String {
    ctx.call_id().to_owned()
}

#[ailoop_tool(description = "async, no args, no ctx")]
async fn async_bare() -> String {
    String::from("bare")
}

#[ailoop_tool(description = "sync, with args, reads ctx")]
fn sync_args_ctx(n: i64, ctx: &ToolContext) -> String {
    format!("{n}:{}", ctx.call_id())
}

#[ailoop_tool(description = "sync, no args, no ctx")]
fn sync_bare() -> i64 {
    7
}

#[ailoop_tool(description = "fallible, no args, reads ctx")]
async fn fallible_ctx(ctx: &ToolContext) -> Result<String, std::io::Error> {
    Ok(ctx.call_id().to_owned())
}

#[ailoop_tool(description = "fallible, with args, no ctx")]
fn fallible_args(n: i64) -> Result<i64, std::io::Error> {
    Ok(n)
}

#[tokio::test]
async fn tools_with_and_without_ctx_compile_warning_free_and_run() {
    let ctx = ToolContext::detached();
    let call_id = ctx.call_id().to_owned();

    let args = AsyncArgsCtxParameters {
        text: String::from("hi"),
    };
    assert_eq!(
        AsyncArgsCtx.call(args, &ctx).await.unwrap(),
        format!("hi:{call_id}")
    );

    let args = AsyncArgsParameters {
        text: String::from("hi"),
    };
    assert_eq!(AsyncArgs.call(args, &ctx).await.unwrap(), "hi");

    assert_eq!(
        AsyncCtx.call(AsyncCtxParameters {}, &ctx).await.unwrap(),
        call_id
    );
    assert_eq!(
        AsyncBare.call(AsyncBareParameters {}, &ctx).await.unwrap(),
        "bare"
    );

    let args = SyncArgsCtxParameters { n: 3 };
    assert_eq!(
        SyncArgsCtx.call(args, &ctx).await.unwrap(),
        format!("3:{call_id}")
    );
    assert_eq!(SyncBare.call(SyncBareParameters {}, &ctx).await.unwrap(), 7);

    assert_eq!(
        FallibleCtx
            .call(FallibleCtxParameters {}, &ctx)
            .await
            .unwrap(),
        call_id
    );
    let args = FallibleArgsParameters { n: 5 };
    assert_eq!(FallibleArgs.call(args, &ctx).await.unwrap(), 5);
}

#[ailoop_tool(description = "ctx under another name")]
async fn renamed_ctx(text: String, context: &ToolContext) -> String {
    format!("{text}:{}", context.call_id())
}

#[ailoop_tool(description = "ctx with full path")]
fn full_path_ctx(n: i64, ctx: &ailoop::ToolContext) -> String {
    format!("{n}:{}", ctx.call_id())
}

#[ailoop_tool(description = "ctx declared but ignored by the user")]
async fn ignored_ctx(n: i64, _ctx: &ToolContext) -> i64 {
    n
}

#[ailoop_tool(description = "model arg named ctx, no tool context")]
fn arg_named_ctx(ctx: String) -> String {
    ctx
}

#[ailoop_tool(description = "model arg named args, with tool context")]
async fn arg_named_args(args: String, ctx: &ToolContext) -> String {
    format!("{args}:{}", ctx.call_id())
}

#[ailoop_tool(description = "model arg named _ctx, no tool context")]
fn arg_named_underscore_ctx(_ctx: i64) -> i64 {
    _ctx
}

#[ailoop_tool(description = "sync, fallible, ctx, no args")]
fn sync_fallible_ctx(ctx: &ToolContext) -> Result<String, std::io::Error> {
    Ok(ctx.call_id().to_owned())
}

#[ailoop_tool(description = "async, fallible, no args, no ctx")]
async fn async_fallible_bare() -> Result<i64, std::io::Error> {
    Ok(1)
}

#[tokio::test]
async fn edge_shapes_compile_warning_free_and_route_ctx() {
    let ctx = ToolContext::detached();
    let id = ctx.call_id().to_owned();

    let a = RenamedCtxParameters { text: "t".into() };
    assert_eq!(RenamedCtx.call(a, &ctx).await.unwrap(), format!("t:{id}"));

    let a = FullPathCtxParameters { n: 2 };
    assert_eq!(FullPathCtx.call(a, &ctx).await.unwrap(), format!("2:{id}"));

    let a = IgnoredCtxParameters { n: 4 };
    assert_eq!(IgnoredCtx.call(a, &ctx).await.unwrap(), 4);

    let a = ArgNamedCtxParameters { ctx: "c".into() };
    assert_eq!(ArgNamedCtx.call(a, &ctx).await.unwrap(), "c");

    let a = ArgNamedArgsParameters { args: "a".into() };
    assert_eq!(ArgNamedArgs.call(a, &ctx).await.unwrap(), format!("a:{id}"));

    let a = ArgNamedUnderscoreCtxParameters { _ctx: 9 };
    assert_eq!(ArgNamedUnderscoreCtx.call(a, &ctx).await.unwrap(), 9);

    let a = SyncFallibleCtxParameters {};
    assert_eq!(SyncFallibleCtx.call(a, &ctx).await.unwrap(), id);

    let a = AsyncFallibleBareParameters {};
    assert_eq!(AsyncFallibleBare.call(a, &ctx).await.unwrap(), 1);

    let props = RenamedCtx.definition();
    let schema = serde_json::to_value(&props).unwrap();
    assert!(!schema.to_string().contains("context"), "{schema}");
}
