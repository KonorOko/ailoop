#![cfg(test)]
#![deny(warnings, unused_variables, unfulfilled_lint_expectations)]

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
