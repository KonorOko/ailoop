#![cfg(test)]

//! How long the server process of a stdio connection lives, and whether it
//! opens a console window.
//!
//! The server, the launcher and the app are this test executable, run again on
//! one of the ignored `helper_*` tests. The server and the app each open a TCP
//! connection to the test, say who they are on it and keep it open, so the test
//! knows a process ended when its connection closes. A helper does nothing when
//! the variable with the test's address is missing.

use std::io::ErrorKind;
use std::time::Duration;

use ailoop_mcp::{McpConnection, McpConnectionBuilder};
use ailoop_tools::ToolContext;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleServer, ServerHandler, ServiceExt};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

const TEST_ADDRESS: &str = "AILOOP_MCP_TEST_ADDRESS";
const LAUNCHED_HELPER: &str = "AILOOP_MCP_TEST_LAUNCHED_HELPER";
const APP_USES_LAUNCHER: &str = "AILOOP_MCP_TEST_APP_USES_LAUNCHER";

const ANSWERING_SERVER: &str = "helper_server";
const SILENT_SERVER: &str = "helper_silent_server";

const ANNOUNCE_WITHIN: Duration = Duration::from_secs(30);
const OUTLIVES_ITS_STDIN_BY: Duration = Duration::from_secs(30);

const APP: &str = "app";
const SERVER_WITH_WINDOW: &str = "server with a console window";
const SERVER_WITHOUT_WINDOW: &str = "server without a console window";

#[derive(Clone, Copy)]
enum Launch {
    Direct,
    /// Through a process that starts the server as its own child and waits for
    /// it, as `uvx` and `npx` do.
    ThroughLauncher,
}

/// The arguments that run `helper` and nothing else. libtest needs a second
/// thread: with one, it leaves its `test ... ` line open and the first reply of
/// a server is glued to it.
fn helper_args(helper: &str) -> [&str; 5] {
    [
        helper,
        "--exact",
        "--ignored",
        "--nocapture",
        "--test-threads=2",
    ]
}

fn this_executable() -> String {
    std::env::current_exe()
        .expect("path of the test executable")
        .into_os_string()
        .into_string()
        .expect("path of the test executable as UTF-8")
}

fn connection_to(server: &str, launch: Launch, test_address: &str) -> McpConnectionBuilder {
    let helper = match launch {
        Launch::Direct => server,
        Launch::ThroughLauncher => "helper_launcher",
    };
    McpConnection::builder("test")
        .command(this_executable())
        .args(helper_args(helper))
        .env(TEST_ADDRESS, test_address)
        .env(LAUNCHED_HELPER, server)
}

/// Where the processes of one test call in.
struct Home {
    listener: TcpListener,
    address: String,
}

impl Home {
    /// The listener comes from `std` so that no process the test starts
    /// inherits it or what it accepts, which would keep a connection open after
    /// the test drops its end.
    fn open() -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.set_nonblocking(true).expect("nonblocking");
        let address = listener.local_addr().expect("local address").to_string();
        Self {
            listener: TcpListener::from_std(listener).expect("tokio listener"),
            address,
        }
    }

    /// The next process to call in. Dropping it tells that process to exit, so
    /// nothing outlives a test that fails.
    async fn next_caller(&self) -> Caller {
        timeout(ANNOUNCE_WITHIN, async {
            let (stream, _) = self.listener.accept().await.expect("accept");
            let mut link = BufReader::new(stream);
            let mut name = String::new();
            link.read_line(&mut name).await.expect("read the name");
            Caller {
                name: name.trim_end().to_owned(),
                link,
            }
        })
        .await
        .expect("a process of the test should call in")
    }
}

struct Caller {
    name: String,
    link: BufReader<TcpStream>,
}

impl Caller {
    async fn assert_ends_within(&mut self, limit: Duration) {
        let name = &self.name;
        match timeout(limit, self.link.read_to_end(&mut Vec::new())).await {
            Ok(Ok(_)) => {}
            Ok(Err(error)) if error.kind() == ErrorKind::ConnectionReset => {}
            Ok(Err(error)) => panic!("lost track of the {name}: {error}"),
            Err(_) => panic!("the {name} was still running after {limit:?}"),
        }
    }
}

/// Call the test from a helper, or `None` if no test started this process.
async fn call_home(name: &str) -> Option<TcpStream> {
    let address = std::env::var(TEST_ADDRESS).ok()?;
    let mut link = TcpStream::connect(address).await.expect("call the test");
    link.write_all(format!("{name}\n").as_bytes())
        .await
        .expect("say who is calling");
    Some(link)
}

/// End this process once the test drops its end of `link`.
async fn exit_when_abandoned(mut link: TcpStream) {
    link.read_to_end(&mut Vec::new()).await.ok();
    std::process::exit(0);
}

/// Call the test as a server, which then ends if the test gives up on it.
/// Returns whether a test started this process.
async fn call_home_as_server() -> bool {
    let name = if has_console_window() {
        SERVER_WITH_WINDOW
    } else {
        SERVER_WITHOUT_WINDOW
    };
    let Some(link) = call_home(name).await else {
        return false;
    };
    tokio::spawn(exit_when_abandoned(link));
    true
}

#[cfg(windows)]
fn has_console_window() -> bool {
    // SAFETY: `GetConsoleWindow` takes no arguments and the handle is only compared with null.
    let window = unsafe { windows_sys::Win32::System::Console::GetConsoleWindow() };
    !window.is_null()
}

#[cfg(not(windows))]
fn has_console_window() -> bool {
    false
}

struct OneToolServer;

impl ServerHandler for OneToolServer {
    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(vec![Tool::new(
            "work",
            "does work",
            std::sync::Arc::new(Default::default()),
        )]))
    }

    async fn call_tool(
        &self,
        _request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        Ok(CallToolResult::success(vec![ContentBlock::text("done")]).into())
    }

    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }
}

/// A server that stays up for a while after its stdin closes, so that only
/// being killed ends it sooner.
#[tokio::test]
#[ignore = "a process of the tests in this file, not a test"]
async fn helper_server() {
    if !call_home_as_server().await {
        return;
    }
    let running = OneToolServer
        .serve(rmcp::transport::stdio())
        .await
        .expect("server handshake");
    running.waiting().await.expect("server task");
    tokio::time::sleep(OUTLIVES_ITS_STDIN_BY).await;
}

/// Like [`helper_server`], but it never answers `initialize`.
#[tokio::test]
#[ignore = "a process of the tests in this file, not a test"]
async fn helper_silent_server() {
    if !call_home_as_server().await {
        return;
    }
    tokio::io::stdin()
        .read_to_end(&mut Vec::new())
        .await
        .expect("read stdin");
    tokio::time::sleep(OUTLIVES_ITS_STDIN_BY).await;
}

/// Hands its stdin, stdout and stderr to the server it starts.
#[test]
#[ignore = "a process of the tests in this file, not a test"]
fn helper_launcher() {
    if std::env::var_os(TEST_ADDRESS).is_none() {
        return;
    }
    let server = std::env::var(LAUNCHED_HELPER).expect("the server to launch");
    std::process::Command::new(this_executable())
        .args(helper_args(&server))
        .status()
        .expect("run the server");
}

/// Connects to a server and stays connected until it is killed.
#[tokio::test]
#[ignore = "a process of the tests in this file, not a test"]
async fn helper_app() {
    let Ok(test_address) = std::env::var(TEST_ADDRESS) else {
        return;
    };
    let launch = if std::env::var_os(APP_USES_LAUNCHER).is_some() {
        Launch::ThroughLauncher
    } else {
        Launch::Direct
    };
    let _connection = connection_to(ANSWERING_SERVER, launch, &test_address)
        .connect()
        .await
        .expect("connect");
    let link = call_home(APP).await.expect("the test's address");
    exit_when_abandoned(link).await;
}

/// Runs the app without a console, as a windowed app runs.
#[cfg(windows)]
const DETACHED_PROCESS: u32 = 0x8;

/// Runs the app with a console of its own, as a terminal app has one. Its
/// window shows up while the app runs.
#[cfg(windows)]
const CREATE_NEW_CONSOLE: u32 = 0x10;

#[cfg(windows)]
struct App(std::process::Child);

#[cfg(windows)]
impl App {
    /// Start [`helper_app`] with `console`, one of the creation flags above.
    fn start(launch: Launch, console: u32, test_address: &str) -> Self {
        use std::os::windows::process::CommandExt;

        let mut command = std::process::Command::new(this_executable());
        command
            .args(helper_args("helper_app"))
            .env(TEST_ADDRESS, test_address)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .creation_flags(console);
        if matches!(launch, Launch::ThroughLauncher) {
            command.env(APP_USES_LAUNCHER, "1");
        }
        Self(command.spawn().expect("start the app"))
    }

    fn kill(&mut self) {
        self.0.kill().expect("kill the app");
        self.0.wait().expect("wait for the app");
    }
}

#[cfg(windows)]
impl Drop for App {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            self.kill();
        }
    }
}

#[cfg(windows)]
async fn assert_windowless_server_dies_with_its_app(launch: Launch) {
    let home = Home::open();
    let mut app = App::start(launch, DETACHED_PROCESS, &home.address);
    let mut server = home.next_caller().await;
    let connected = home.next_caller().await;
    assert_eq!(connected.name, APP, "the server calls in before the app");
    assert_eq!(server.name, SERVER_WITHOUT_WINDOW);

    app.kill();

    server.assert_ends_within(Duration::from_secs(5)).await;
}

#[cfg(windows)]
#[tokio::test]
async fn server_of_an_app_without_console_has_no_window_and_dies_with_the_app() {
    assert_windowless_server_dies_with_its_app(Launch::Direct).await;
}

#[cfg(windows)]
#[tokio::test]
async fn launched_server_of_an_app_without_console_has_no_window_and_dies_with_the_app() {
    assert_windowless_server_dies_with_its_app(Launch::ThroughLauncher).await;
}

#[cfg(windows)]
#[tokio::test]
async fn server_of_an_app_with_a_console_shares_it() {
    let home = Home::open();
    let _app = App::start(Launch::Direct, CREATE_NEW_CONSOLE, &home.address);

    let server = home.next_caller().await;

    assert_eq!(server.name, SERVER_WITH_WINDOW);
}

async fn assert_server_lasts_as_long_as_a_tool(launch: Launch) {
    let home = Home::open();
    let connection = connection_to(ANSWERING_SERVER, launch, &home.address)
        .connect()
        .await
        .expect("connect");
    let mut server = home.next_caller().await;
    let tool = connection
        .list_tools()
        .await
        .expect("list tools")
        .pop()
        .expect("one tool");

    drop(connection);
    let reply = timeout(
        ANNOUNCE_WITHIN,
        tool.call(serde_json::json!({}), &ToolContext::detached()),
    )
    .await
    .expect("the server should answer while a tool is alive");
    assert!(!reply.is_error, "the call failed: {reply:?}");

    drop(tool);

    server.assert_ends_within(Duration::from_secs(10)).await;
}

#[tokio::test]
async fn server_lasts_until_the_connection_and_its_tools_are_dropped() {
    assert_server_lasts_as_long_as_a_tool(Launch::Direct).await;
}

#[cfg(windows)]
#[tokio::test]
async fn launched_server_lasts_until_the_connection_and_its_tools_are_dropped() {
    assert_server_lasts_as_long_as_a_tool(Launch::ThroughLauncher).await;
}

async fn assert_cancelled_connect_ends_the_server(launch: Launch) {
    let home = Home::open();
    let mut connecting = Box::pin(connection_to(SILENT_SERVER, launch, &home.address).connect());
    let mut server = tokio::select! {
        server = home.next_caller() => server,
        result = &mut connecting => panic!("connect returned early: {:?}", result.err()),
    };

    let cut = timeout(Duration::from_secs(1), connecting).await;
    assert!(cut.is_err(), "the server should not answer `initialize`");

    server.assert_ends_within(Duration::from_secs(5)).await;
}

#[tokio::test]
async fn cancelling_connect_ends_a_server_that_never_answers() {
    assert_cancelled_connect_ends_the_server(Launch::Direct).await;
}

#[cfg(windows)]
#[tokio::test]
async fn cancelling_connect_ends_a_launched_server_that_never_answers() {
    assert_cancelled_connect_ends_the_server(Launch::ThroughLauncher).await;
}
