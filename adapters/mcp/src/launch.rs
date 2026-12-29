//! Spawning the MCP server child process.

use rmcp::transport::TokioChildProcess;
use rmcp::transport::child_process::process_wrap::tokio::CommandWrap;
use tokio::process::Command;

/// Spawn `command` as the server process behind a stdio transport.
///
/// On Windows, the server and whatever it starts run in a job object, which
/// no process can leave: starting one with `CREATE_BREAKAWAY_FROM_JOB`
/// fails with "access denied". The whole job is terminated when this
/// process ends, also when it is killed; when the transport is dropped
/// without being closed; and when it is closed and the job is not empty 3
/// seconds after the server's stdin closed. An empty job is what closing
/// waits for, so a server that exits in time does not save the processes it
/// leaves behind.
///
/// Also on Windows, a process without a console starts the server without a
/// console window; a process with one shares it, so the server's stderr and
/// `Ctrl+C` behave as in any child process.
///
/// Elsewhere the server stays in this process's group, so it receives the
/// terminal's `Ctrl+C`: that is why the process tree cleanup of `rmcp`,
/// which moves the child to its own group, is off.
///
/// # Errors
///
/// Returns the operating system's error when the process cannot be started.
pub(crate) fn spawn(command: Command) -> std::io::Result<TokioChildProcess> {
    let mut command = CommandWrap::from(command);
    add_windows_wrappers(&mut command);
    let (transport, _stderr) = TokioChildProcess::builder(command)
        .process_tree_cleanup(false)
        .spawn()?;
    Ok(transport)
}

/// `JobObject` ties the life of the server to this process only along with
/// `KillOnDrop`.
#[cfg(windows)]
fn add_windows_wrappers(command: &mut CommandWrap) {
    use rmcp::transport::child_process::process_wrap::tokio::{
        CreationFlags, JobObject, KillOnDrop,
    };

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    command.wrap(KillOnDrop);
    if !has_console() {
        command.wrap(CreationFlags(CREATE_NO_WINDOW));
    }
    command.wrap(JobObject);
}

#[cfg(not(windows))]
fn add_windows_wrappers(_command: &mut CommandWrap) {}

/// Whether this process is attached to a console. `CREATE_NO_WINDOW` gives a
/// child a hidden console of its own, which would take its output away from
/// the console of a process that has one.
#[cfg(windows)]
fn has_console() -> bool {
    std::fs::OpenOptions::new()
        .write(true)
        .open("CONOUT$")
        .is_ok()
}
