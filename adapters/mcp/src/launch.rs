//! Spawning the MCP server child process.

use rmcp::transport::TokioChildProcess;
use tokio::process::Command;

/// Spawn `command` as the server process behind a stdio transport.
pub(crate) fn spawn(command: Command) -> std::io::Result<TokioChildProcess> {
    let (transport, _stderr) = TokioChildProcess::builder(command)
        .process_tree_cleanup(false)
        .spawn()?;
    Ok(transport)
}
