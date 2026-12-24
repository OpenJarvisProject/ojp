//! The encrypted channel between two paired devices: Noise XX with each
//! device's own key (both sides learn and check the other's key), then
//! length-prefixed JSON messages in ChaCha20-Poly1305 frames.
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

pub const PARAMS_XX: &str = "Noise_XX_25519_ChaChaPoly_BLAKE2s";
pub const PARAMS_PAIR: &str = "Noise_NNpsk0_25519_ChaChaPoly_BLAKE2s";
/// The most one message may hold (a memory sync is the biggest thing sent).
const MAX_MESSAGE: usize = 8 << 20;
const CHUNK: usize = 60_000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Msg {
    Ping,
    /// What this device can do for the asker.
    Pong { name: String, chat: bool, ask: bool, main: bool },
    /// Answer these (role, text) messages with your model.
    Chat { messages: Vec<(String, String)> },
    /// Do what this request says, with your own assistant.
    Ask { text: String },
    /// Part of a reply.
    Tok { text: String },
    /// The other device wants this device's user to approve something before it is done:
    /// answer with `Answer`. Ends the reply like `End`.
    Question { text: String },
    /// The user's yes or no to the last `Question`.
    Answer { yes: bool },
    /// A progress note ("tool: remind(...)").
    Note { text: String },
    /// The reply is complete.
    End { text: String },
    Err { msg: String },
    Notify { title: String, text: String },
    Ok,
    /// Sent by both sides while pairing: who I am and where my service listens.
    Pair {
        name: String,
        kind: String,
        public: String,
        port: u16,
        /// Every address this device can be reached at (LAN, VPN), so a later connection can use whichever works.
        #[serde(default)]
        ips: Vec<String>,
    },
    /// Merge these memories and send yours back.
    Sync { state: crate::memory::SyncState },
    SyncReply { state: crate::memory::SyncState },
    /// One line of the ojpd client protocol (see daemon.rs), carried between a remote client and ojpd.
    Daemon { line: String },
}

pub fn write_frame(s: &mut impl Write, data: &[u8]) -> std::io::Result<()> {
    s.write_all(&(data.len() as u16).to_be_bytes())?;
    s.write_all(data)?;
    s.flush()
}

pub fn read_frame(s: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut len = [0u8; 2];
    s.read_exact(&mut len)?;
    let mut buf = vec![0u8; u16::from_be_bytes(len) as usize];
    s.read_exact(&mut buf)?;
    Ok(buf)
}

pub struct Channel {
    stream: TcpStream,
    noise: snow::TransportState,
    /// The other device's public key, proven by the handshake.
    pub remote: Vec<u8>,
}

/// Notice within about a minute when the other device is gone without closing the connection (out of
/// Wi-Fi range, switched networks, powered off): the system checks an idle connection after 30 s and gives
/// up after 3 unanswered checks 10 s apart, and gives up on data unacknowledged for 60 s. Without this a
/// vanished phone holds its connection (and one of the few places for devices) forever, and a phone
/// waits forever for a computer that is gone.
pub(crate) fn keep_alive(stream: &TcpStream) {
    use std::os::fd::AsRawFd;
    let fd = stream.as_raw_fd();
    let set = |level: libc::c_int, name: libc::c_int, value: libc::c_int| unsafe {
        // SAFETY: fd is an open socket for the life of `stream`; value is a c_int, as these options take.
        libc::setsockopt(fd, level, name, (&raw const value).cast(), std::mem::size_of::<libc::c_int>() as libc::socklen_t);
    };
    set(libc::SOL_SOCKET, libc::SO_KEEPALIVE, 1);
    set(libc::IPPROTO_TCP, libc::TCP_KEEPIDLE, 30);
    set(libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, 10);
    set(libc::IPPROTO_TCP, libc::TCP_KEEPCNT, 3);
    set(libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT, 60_000);
}

impl Channel {
    /// The connecting side.
    pub fn initiate(mut stream: TcpStream, private: &[u8]) -> Result<Channel> {
        keep_alive(&stream);
        stream.set_read_timeout(Some(Duration::from_secs(8)))?;
        stream.set_write_timeout(Some(Duration::from_secs(8)))?;
        let mut hs = snow::Builder::new(PARAMS_XX.parse()?).local_private_key(private)?.build_initiator()?;
        let mut buf = vec![0u8; 65535];
        let n = hs.write_message(&[], &mut buf)?;
        write_frame(&mut stream, &buf[..n])?;
        hs.read_message(&read_frame(&mut stream)?, &mut buf).context("the other device didn't answer correctly")?;
        let n = hs.write_message(&[], &mut buf)?;
        write_frame(&mut stream, &buf[..n])?;
        Self::finish(stream, hs)
    }

    /// The accepting side.
    pub fn respond(mut stream: TcpStream, private: &[u8]) -> Result<Channel> {
        keep_alive(&stream);
        stream.set_read_timeout(Some(Duration::from_secs(8)))?;
        stream.set_write_timeout(Some(Duration::from_secs(8)))?;
        let mut hs = snow::Builder::new(PARAMS_XX.parse()?).local_private_key(private)?.build_responder()?;
        let mut buf = vec![0u8; 65535];
        hs.read_message(&read_frame(&mut stream)?, &mut buf).context("bad handshake")?;
        let n = hs.write_message(&[], &mut buf)?;
        write_frame(&mut stream, &buf[..n])?;
        hs.read_message(&read_frame(&mut stream)?, &mut buf).context("bad handshake")?;
        Self::finish(stream, hs)
    }

    fn finish(stream: TcpStream, hs: snow::HandshakeState) -> Result<Channel> {
        let remote = hs.get_remote_static().context("no key from the other device")?.to_vec();
        let noise = hs.into_transport_mode()?;
        Ok(Channel { stream, noise, remote })
    }

    /// Wrap an already-keyed pairing session (see `pair`).
    pub(crate) fn from_transport(stream: TcpStream, noise: snow::TransportState) -> Channel {
        Channel { stream, noise, remote: Vec::new() }
    }

    pub fn set_timeout(&self, t: Option<Duration>) -> Result<()> {
        self.stream.set_read_timeout(t)?;
        Ok(())
    }

    pub fn peer_addr(&self) -> Option<std::net::SocketAddr> {
        self.stream.peer_addr().ok()
    }

    pub fn send(&mut self, msg: &Msg) -> Result<()> {
        let body = serde_json::to_vec(msg)?;
        if body.len() > MAX_MESSAGE {
            bail!("message too large");
        }
        let mut buf = vec![0u8; CHUNK + 64];
        let mut chunks = body.chunks(CHUNK).peekable();
        loop {
            let chunk = chunks.next().unwrap_or(&[]);
            let more = chunks.peek().is_some();
            let mut plain = Vec::with_capacity(chunk.len() + 1);
            plain.push(u8::from(more));
            plain.extend_from_slice(chunk);
            let n = self.noise.write_message(&plain, &mut buf)?;
            write_frame(&mut self.stream, &buf[..n])?;
            if !more {
                return Ok(());
            }
        }
    }

    /// The next message; `None` when the other side closed the connection.
    pub fn recv(&mut self) -> Result<Option<Msg>> {
        let noise = &mut self.noise;
        recv_with(&mut self.stream, &mut |frame, buf| Ok(noise.read_message(frame, buf)?))
    }

    /// Split into a receiving and a sending half that can be used from two threads at once (a session
    /// where either side may speak at any time). Each direction has its own nonce, so sharing the cipher
    /// state behind a lock is enough.
    pub fn split(self) -> Result<(ChannelReader, ChannelWriter)> {
        let noise = std::sync::Arc::new(std::sync::Mutex::new(self.noise));
        let reader = ChannelReader { stream: self.stream.try_clone()?, noise: noise.clone() };
        Ok((reader, ChannelWriter { stream: self.stream, noise }))
    }
}

type Decrypt<'a> = dyn FnMut(&[u8], &mut [u8]) -> Result<usize> + 'a;

fn recv_with(stream: &mut TcpStream, decrypt: &mut Decrypt) -> Result<Option<Msg>> {
    let mut body = Vec::new();
    let mut buf = vec![0u8; 65535];
    loop {
        let frame = match read_frame(stream) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof && body.is_empty() => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let n = decrypt(&frame, &mut buf).context("a message failed to decrypt")?;
        let (flag, chunk) = buf[..n].split_first().context("empty frame")?;
        body.extend_from_slice(chunk);
        if body.len() > MAX_MESSAGE {
            bail!("message too large");
        }
        if *flag == 0 {
            return Ok(Some(serde_json::from_slice(&body).context("unreadable message")?));
        }
    }
}

/// The receiving half of a split [`Channel`].
pub struct ChannelReader {
    stream: TcpStream,
    noise: std::sync::Arc<std::sync::Mutex<snow::TransportState>>,
}

impl ChannelReader {
    /// The next message; `None` when the other side closed the connection. Waits for a frame without
    /// holding the cipher, so the sending half is never blocked by it.
    pub fn recv(&mut self) -> Result<Option<Msg>> {
        let noise = &self.noise;
        recv_with(&mut self.stream, &mut |frame, buf| Ok(noise.lock().unwrap_or_else(|e| e.into_inner()).read_message(frame, buf)?))
    }
}

/// The sending half of a split [`Channel`].
pub struct ChannelWriter {
    stream: TcpStream,
    noise: std::sync::Arc<std::sync::Mutex<snow::TransportState>>,
}

impl ChannelWriter {
    pub fn send(&mut self, msg: &Msg) -> Result<()> {
        let body = serde_json::to_vec(msg)?;
        if body.len() > MAX_MESSAGE {
            bail!("message too large");
        }
        let mut buf = vec![0u8; CHUNK + 64];
        let mut chunks = body.chunks(CHUNK).peekable();
        loop {
            let chunk = chunks.next().unwrap_or(&[]);
            let more = chunks.peek().is_some();
            let mut plain = Vec::with_capacity(chunk.len() + 1);
            plain.push(u8::from(more));
            plain.extend_from_slice(chunk);
            let n = self.noise.lock().unwrap_or_else(|e| e.into_inner()).write_message(&plain, &mut buf)?;
            write_frame(&mut self.stream, &buf[..n])?;
            if !more {
                return Ok(());
            }
        }
    }

    /// Close the connection (both halves).
    pub fn shutdown(&self) {
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn link_connections_notice_a_vanished_device() {
        use std::os::fd::AsRawFd;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        keep_alive(&stream);
        let get = |level, name| {
            let mut v: libc::c_int = 0;
            let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
            // SAFETY: a valid socket, and a c_int-sized buffer with its length.
            unsafe { libc::getsockopt(stream.as_raw_fd(), level, name, (&raw mut v).cast(), &mut len) };
            v
        };
        assert_eq!(get(libc::SOL_SOCKET, libc::SO_KEEPALIVE), 1);
        assert_eq!(get(libc::IPPROTO_TCP, libc::TCP_KEEPIDLE), 30);
        assert_eq!(get(libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT), 60_000);
    }

    use super::*;
    use std::net::TcpListener;

    #[test]
    fn a_split_channel_sends_while_it_waits_to_receive() {
        let a = snow::Builder::new(PARAMS_XX.parse().unwrap()).generate_keypair().unwrap();
        let b = snow::Builder::new(PARAMS_XX.parse().unwrap()).generate_keypair().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            let (mut rx, mut tx) = Channel::respond(s, &b.private).unwrap().split().unwrap();
            // Speaks first, while the other side is already blocked waiting in recv.
            tx.send(&Msg::Daemon { line: "hello".into() }).unwrap();
            let got = rx.recv().unwrap();
            tx.send(&Msg::Daemon { line: "bye".into() }).unwrap();
            got
        });
        let (mut rx, mut tx) = Channel::initiate(TcpStream::connect(addr).unwrap(), &a.private).unwrap().split().unwrap();
        let reader = std::thread::spawn(move || (rx.recv().unwrap(), rx.recv().unwrap()));
        std::thread::sleep(Duration::from_millis(50));
        tx.send(&Msg::Daemon { line: "hi".into() }).unwrap();
        let (first, second) = reader.join().unwrap();
        assert_eq!(first, Some(Msg::Daemon { line: "hello".into() }));
        assert_eq!(second, Some(Msg::Daemon { line: "bye".into() }));
        assert_eq!(server.join().unwrap(), Some(Msg::Daemon { line: "hi".into() }));
    }

    #[test]
    fn two_devices_handshake_and_exchange_big_messages() {
        let a = snow::Builder::new(PARAMS_XX.parse().unwrap()).generate_keypair().unwrap();
        let b = snow::Builder::new(PARAMS_XX.parse().unwrap()).generate_keypair().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let bp = b.private.clone();
        let server = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            let mut ch = Channel::respond(s, &bp).unwrap();
            let Some(Msg::Chat { messages }) = ch.recv().unwrap() else { panic!("expected chat") };
            ch.send(&Msg::End { text: messages[0].1.chars().rev().collect() }).unwrap();
            (ch.remote.clone(), ch.recv().unwrap())
        });
        let mut ch = Channel::initiate(TcpStream::connect(addr).unwrap(), &a.private).unwrap();
        assert_eq!(ch.remote, b.public, "the connecting side learned the server's key");
        let big = "abc".repeat(100_000);
        ch.send(&Msg::Chat { messages: vec![("user".into(), big.clone())] }).unwrap();
        let Some(Msg::End { text }) = ch.recv().unwrap() else { panic!("expected end") };
        assert_eq!(text, big.chars().rev().collect::<String>());
        drop(ch);
        let (seen, last) = server.join().unwrap();
        assert_eq!(seen, a.public, "the server learned the client's key");
        assert!(last.is_none(), "closing ends the conversation cleanly");
    }
}
