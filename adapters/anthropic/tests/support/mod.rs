#![cfg(test)]

//! A minimal HTTP/1.1 server for the adapter's tests. It records every
//! request and answers from a per-path queue of scripted replies. The
//! query string is recorded but does not choose the reply. One request
//! per connection.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[derive(Debug, Clone)]
pub struct Recorded {
    pub method: String,
    pub path: String,
    /// Decoded query pairs, in the order they arrived.
    pub query: Vec<(String, String)>,
    pub headers: HashMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
    /// Bytes announced in `Content-Length` but never sent.
    missing: usize,
}

impl Reply {
    pub fn json(status: u16, body: Value) -> Self {
        Self::status_with_headers(
            status,
            &[("content-type", "application/json")],
            &body.to_string(),
        )
    }

    pub fn status_with_headers(status: u16, headers: &[(&str, &str)], body: &str) -> Self {
        Reply {
            status,
            headers: headers
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            body: body.to_string(),
            missing: 0,
        }
    }

    /// A 200 whose connection closes before the whole body arrived.
    pub fn truncated(body: &str) -> Self {
        Reply {
            missing: 100,
            ..Self::status_with_headers(200, &[], body)
        }
    }
}

#[derive(Clone)]
pub struct FakeServer {
    addr: std::net::SocketAddr,
    requests: Arc<Mutex<Vec<Recorded>>>,
    routes: Arc<Mutex<HashMap<String, VecDeque<Reply>>>>,
}

impl FakeServer {
    pub async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local address");
        let server = FakeServer {
            addr,
            requests: Arc::default(),
            routes: Arc::default(),
        };
        let handle = server.clone();
        tokio::spawn(async move {
            loop {
                let (socket, _) = listener.accept().await.expect("accept");
                let handle = handle.clone();
                tokio::spawn(async move { handle.serve(socket).await });
            }
        });
        server
    }

    /// `http://host:port`, without a path.
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Queue `reply` for the next request to `path`. The last reply of a
    /// path repeats.
    pub fn push(&self, path: &str, reply: Reply) -> &Self {
        self.routes
            .lock()
            .expect("routes lock")
            .entry(path.to_string())
            .or_default()
            .push_back(reply);
        self
    }

    pub fn requests(&self) -> Vec<Recorded> {
        self.requests.lock().expect("requests lock").clone()
    }

    fn next_reply(&self, path: &str) -> Reply {
        let mut routes = self.routes.lock().expect("routes lock");
        let queued = routes.get_mut(path).and_then(|queue| {
            if queue.len() > 1 {
                queue.pop_front()
            } else {
                queue.front().cloned()
            }
        });
        queued.unwrap_or_else(|| {
            Reply::json(404, serde_json::json!({"error": {"message": "no route"}}))
        })
    }

    async fn serve(&self, mut socket: TcpStream) {
        let request = read_request(&mut socket).await;
        let reply = self.next_reply(&request.path);
        self.requests.lock().expect("requests lock").push(request);
        write_reply(&mut socket, reply).await;
    }
}

/// Reads the request head; the tests only send `GET`, which has no body.
async fn read_request(socket: &mut TcpStream) -> Recorded {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = socket.read(&mut tmp).await.expect("read request");
        assert!(n > 0, "connection closed inside the request head");
        buf.extend_from_slice(&tmp[..n]);
    }
    let head = String::from_utf8(buf).expect("request head is UTF-8");
    let mut lines = head.split("\r\n");
    let mut first = lines.next().expect("request line").split(' ');
    let method = first.next().expect("method").to_string();
    let target = first.next().expect("target");
    let url = reqwest::Url::parse(&format!("http://fake{target}")).expect("request target");
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Recorded {
        method,
        path: url.path().to_string(),
        query: url.query_pairs().into_owned().collect(),
        headers,
    }
}

async fn write_reply(socket: &mut TcpStream, reply: Reply) {
    let mut head = format!(
        "HTTP/1.1 {} Scripted\r\ncontent-length: {}\r\nconnection: close\r\n",
        reply.status,
        reply.body.len() + reply.missing
    );
    for (k, v) in reply.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    head.push_str(&reply.body);
    socket
        .write_all(head.as_bytes())
        .await
        .expect("write reply");
    socket.shutdown().await.expect("close connection");
}

/// A local address nothing listens on: bind a port, then free it.
pub async fn closed_local_url() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local address");
    drop(listener);
    format!("http://{addr}")
}
