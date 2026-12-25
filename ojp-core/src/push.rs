//! Notifications on paired phones while their app is closed. The phone's app registers with a UnifiedPush
//! distributor (Undertow, ntfy, …) of the user's choice, which gives it a Web Push address; the app hands
//! that address and its keys to ojpd over the paired link, and ojpd sends each notification there
//! encrypted for that phone alone (RFC 8291). The push server and the distributor only ever see
//! unreadable bytes and when they were sent; nothing of ours runs on the phone in the background.
//!
//! Subscriptions are kept in `<link dir>/push.json` (private to the user) and belong to a paired device:
//! one that is unpaired gets nothing more, and its subscription is forgotten.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};

/// Where a phone wants its notifications and the keys to encrypt them with (as the app sends them).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Subscription {
    /// The Web Push address its distributor gave it.
    pub endpoint: String,
    /// The phone's public key: an uncompressed P-256 point, base64url.
    pub p256dh: String,
    /// The shared secret that proves a notification came from someone it gave it to: 16 bytes, base64url.
    pub auth: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Device {
    /// The paired device's public key (hex), as in peers.json.
    peer: String,
    #[serde(flatten)]
    sub: Subscription,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Stored {
    #[serde(default)]
    devices: Vec<Device>,
}

/// What a notification is about; the phone shows them in the same place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A reply finished while nobody was looking.
    Reply,
    /// Something waits for the user's yes or no.
    Ask,
    /// A task left for later finished or failed.
    Task,
    /// Something the user should fix.
    Problem,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Reply => "reply",
            Kind::Ask => "ask",
            Kind::Task => "task",
            Kind::Problem => "problem",
        }
    }
}

fn path() -> PathBuf {
    crate::link::dir().join("push.json")
}

/// The most text a notification carries; the whole reply is in the chat.
const MAX_TEXT: usize = 600;

fn decode(field: &str, value: &str, len: usize) -> Result<Vec<u8>> {
    let bytes = URL_SAFE_NO_PAD.decode(value.trim_end_matches('=')).with_context(|| format!("{field} isn't base64url"))?;
    anyhow::ensure!(bytes.len() == len, "{field} should be {len} bytes, not {}", bytes.len());
    Ok(bytes)
}

impl Subscription {
    /// Is it something notifications can be sent to?
    pub fn check(&self) -> Result<()> {
        anyhow::ensure!(self.endpoint.len() <= 2048, "that push address is too long");
        anyhow::ensure!(self.endpoint.starts_with("https://") || self.endpoint.starts_with("http://"), "a push address starts with https://");
        anyhow::ensure!(!self.endpoint.chars().any(char::is_whitespace), "a push address has no spaces");
        let key = decode("p256dh", &self.p256dh, 65)?;
        p256::PublicKey::from_sec1_bytes(&key).map_err(|_| anyhow::anyhow!("p256dh isn't a P-256 public key"))?;
        decode("auth", &self.auth, 16)?;
        Ok(())
    }
}

/// Send this paired device's notifications here from now on (`None`: none any more).
pub fn subscribe(peer: &str, sub: Option<Subscription>) -> Result<()> {
    if let Some(sub) = &sub {
        sub.check()?;
    }
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut stored: Stored = crate::storage::load_json(&path());
    let before = serde_json::to_string(&stored.devices)?;
    stored.devices.retain(|d| d.peer != peer);
    if let Some(sub) = sub {
        stored.devices.push(Device { peer: peer.to_string(), sub });
    }
    if serde_json::to_string(&stored.devices)? != before {
        crate::storage::write_atomic(&path(), &serde_json::to_vec_pretty(&stored)?)?;
    }
    Ok(())
}

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Forget subscriptions the push server says are gone, and those of devices no longer paired.
fn forget(peers: &[String]) {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut stored: Stored = crate::storage::load_json(&path());
    let n = stored.devices.len();
    stored.devices.retain(|d| !peers.contains(&d.peer));
    if stored.devices.len() != n
        && let Ok(body) = serde_json::to_vec_pretty(&stored)
    {
        let _ = crate::storage::write_atomic(&path(), &body);
    }
}

/// Tell every subscribed device except those in `attending` (someone is looking at the app there, so it
/// sees it anyway). Sent in the background; never waits.
pub fn notify(kind: Kind, title: &str, text: &str, chat: Option<&str>, attending: &[String]) {
    let stored: Stored = crate::storage::load_json(&path());
    if stored.devices.is_empty() {
        return;
    }
    let peers = crate::link::Peers::load();
    let (paired, unpaired): (Vec<_>, Vec<_>) = stored.devices.into_iter().partition(|d| peers.peers.iter().any(|p| p.public == d.peer && p.perms.daemon));
    if !unpaired.is_empty() {
        forget(&unpaired.into_iter().map(|d| d.peer).collect::<Vec<_>>());
    }
    let targets: Vec<Device> = paired.into_iter().filter(|d| !attending.contains(&d.peer)).collect();
    if targets.is_empty() {
        return;
    }
    let body = payload(kind, title, text, chat);
    // Yes-or-no questions are worth waking the phone for at once; and they're stale after a day.
    let (ttl, urgency) = match kind {
        Kind::Ask => (3600, "high"),
        _ => (24 * 3600, "normal"),
    };
    std::thread::spawn(move || {
        let mut gone = Vec::new();
        for d in targets {
            match send(&d.sub, &body, ttl, urgency) {
                Ok(()) => {}
                Err(Sent::Gone) => gone.push(d.peer),
                Err(Sent::Failed(e)) => eprintln!("ojpd: couldn't send a notification to a phone: {e:#}"),
            }
        }
        if !gone.is_empty() {
            eprintln!("ojpd: forgot {} phone notification address(es) their push server no longer knows", gone.len());
            forget(&gone);
        }
    });
}

/// What the phone's app gets, once decrypted.
fn payload(kind: Kind, title: &str, text: &str, chat: Option<&str>) -> Vec<u8> {
    let mut text = text.trim().to_string();
    if text.chars().count() > MAX_TEXT {
        text = text.chars().take(MAX_TEXT - 1).collect::<String>() + "…";
    }
    let title: String = title.chars().take(120).collect();
    serde_json::to_vec(&serde_json::json!({ "kind": kind.name(), "title": title, "text": text, "chat": chat.unwrap_or("") })).expect("plain JSON")
}

enum Sent {
    /// The push server doesn't know the address any more (the phone unregistered).
    Gone,
    Failed(anyhow::Error),
}

fn send(sub: &Subscription, plain: &[u8], ttl: u32, urgency: &str) -> Result<(), Sent> {
    let mut salt = [0u8; 16];
    let mut secret = [0u8; 32];
    getrandom::fill(&mut salt).map_err(|e| Sent::Failed(anyhow::anyhow!("no randomness: {e}")))?;
    let body = loop {
        getrandom::fill(&mut secret).map_err(|e| Sent::Failed(anyhow::anyhow!("no randomness: {e}")))?;
        // A random 32-byte string is a valid key all but about 2^-32 of the time; then pick again.
        match encrypt(sub, plain, &secret, &salt) {
            Ok(body) => break body,
            Err(e) if e.to_string().contains("not a valid key") => continue,
            Err(e) => return Err(Sent::Failed(e)),
        }
    };
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(20))).build().into();
    let sent = agent
        .post(&sub.endpoint)
        .header("Content-Encoding", "aes128gcm")
        .header("Content-Type", "application/octet-stream")
        .header("TTL", ttl.to_string())
        .header("Urgency", urgency)
        .send(&body[..]);
    match sent {
        Ok(_) => Ok(()),
        Err(ureq::Error::StatusCode(404 | 410)) => Err(Sent::Gone),
        Err(e) => Err(Sent::Failed(anyhow::anyhow!("{}: {e}", host(&sub.endpoint)))),
    }
}

/// The push server's name, for messages (the rest of the address identifies the phone).
fn host(endpoint: &str) -> &str {
    endpoint.split("://").nth(1).and_then(|r| r.split('/').next()).unwrap_or("the push server")
}

/// One Web Push message body (RFC 8291, one aes128gcm record of RFC 8188) for `sub`, made with the
/// one-time key `secret` and `salt`.
fn encrypt(sub: &Subscription, plain: &[u8], secret: &[u8; 32], salt: &[u8; 16]) -> Result<Vec<u8>> {
    use aes_gcm::aead::{Aead, KeyInit};
    use hkdf::Hkdf;
    use p256::elliptic_curve::sec1::ToEncodedPoint;
    use sha2::Sha256;

    const RECORD: u32 = 4096;
    // Header (86) + text + delimiter (1) + tag (16) must fit one record.
    anyhow::ensure!(plain.len() <= RECORD as usize - 86 - 17, "the notification is too long");
    let ua_public = decode("p256dh", &sub.p256dh, 65)?;
    let auth = decode("auth", &sub.auth, 16)?;
    let ua = p256::PublicKey::from_sec1_bytes(&ua_public).map_err(|_| anyhow::anyhow!("p256dh isn't a P-256 public key"))?;
    let mine = p256::SecretKey::from_slice(secret).map_err(|_| anyhow::anyhow!("not a valid key"))?;
    let as_public = mine.public_key().to_encoded_point(false);
    let shared = p256::ecdh::diffie_hellman(mine.to_nonzero_scalar(), ua.as_affine());

    let mut info = b"WebPush: info\0".to_vec();
    info.extend_from_slice(&ua_public);
    info.extend_from_slice(as_public.as_bytes());
    let mut ikm = [0u8; 32];
    Hkdf::<Sha256>::new(Some(&auth), shared.raw_secret_bytes()).expand(&info, &mut ikm).map_err(|_| anyhow::anyhow!("key derivation"))?;
    let hk = Hkdf::<Sha256>::new(Some(salt), &ikm);
    let (mut key, mut nonce) = ([0u8; 16], [0u8; 12]);
    hk.expand(b"Content-Encoding: aes128gcm\0", &mut key).map_err(|_| anyhow::anyhow!("key derivation"))?;
    hk.expand(b"Content-Encoding: nonce\0", &mut nonce).map_err(|_| anyhow::anyhow!("key derivation"))?;

    let mut record = plain.to_vec();
    record.push(2); // the last (only) record
    let sealed = aes_gcm::Aes128Gcm::new(&key.into()).encrypt(&nonce.into(), &record[..]).map_err(|_| anyhow::anyhow!("encryption failed"))?;
    let mut body = salt.to_vec();
    body.extend_from_slice(&RECORD.to_be_bytes());
    body.push(as_public.as_bytes().len() as u8);
    body.extend_from_slice(as_public.as_bytes());
    body.extend_from_slice(&sealed);
    Ok(body)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn b64(s: &str) -> Vec<u8> {
        URL_SAFE_NO_PAD.decode(s).unwrap()
    }

    /// The phone of RFC 8291's example, for tests that send to it.
    pub(crate) fn rfc_phone() -> Subscription {
        Subscription {
            endpoint: String::new(),
            p256dh: "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4".into(),
            auth: "BTBZMqHH6r4Tts7J_aSIgg".into(),
        }
    }

    /// What that phone reads in a message body (what the app's Java does).
    pub(crate) fn rfc_phone_reads(body: &[u8]) -> Vec<u8> {
        use aes_gcm::aead::{Aead, KeyInit};
        use hkdf::Hkdf;
        use sha2::Sha256;
        let phone = rfc_phone();
        let (ua_public, auth) = (b64(&phone.p256dh), b64(&phone.auth));
        let ua = p256::SecretKey::from_slice(&b64("q1dXpw3UpT5VOmu_cf_v6ih07Aems3njxI-JWgLcM94")).unwrap();
        let (salt, idlen) = (&body[..16], body[20] as usize);
        let as_public = &body[21..21 + idlen];
        let shared = p256::ecdh::diffie_hellman(ua.to_nonzero_scalar(), p256::PublicKey::from_sec1_bytes(as_public).unwrap().as_affine());
        let mut info = b"WebPush: info\0".to_vec();
        info.extend_from_slice(&ua_public);
        info.extend_from_slice(as_public);
        let mut ikm = [0u8; 32];
        Hkdf::<Sha256>::new(Some(&auth), shared.raw_secret_bytes()).expand(&info, &mut ikm).unwrap();
        let hk = Hkdf::<Sha256>::new(Some(salt), &ikm);
        let (mut key, mut nonce) = ([0u8; 16], [0u8; 12]);
        hk.expand(b"Content-Encoding: aes128gcm\0", &mut key).unwrap();
        hk.expand(b"Content-Encoding: nonce\0", &mut nonce).unwrap();
        let mut plain = aes_gcm::Aes128Gcm::new(&key.into()).decrypt(&nonce.into(), &body[21 + idlen..]).unwrap();
        while plain.last() == Some(&0) {
            plain.pop();
        }
        assert_eq!(plain.pop(), Some(2), "one last record");
        plain
    }

    #[test]
    fn the_phone_reads_what_was_sent() {
        let sub = rfc_phone();
        let mut secret = [7u8; 32];
        secret[0] = 1;
        let body = encrypt(&sub, b"{\"kind\":\"reply\"}", &secret, &[9; 16]).unwrap();
        assert_eq!(rfc_phone_reads(&body), b"{\"kind\":\"reply\"}");
    }

    /// The worked example of RFC 8291, appendix A.
    #[test]
    fn encrypts_like_the_rfc_example() {
        let sub = Subscription {
            endpoint: "https://push.example.net/push/JzLQ3raZJfFBR0aqvOMsLrt54w4rJUsV".into(),
            p256dh: "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4".into(),
            auth: "BTBZMqHH6r4Tts7J_aSIgg".into(),
        };
        sub.check().unwrap();
        let secret: [u8; 32] = b64("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw").try_into().unwrap();
        let salt: [u8; 16] = b64("DGv6ra1nlYgDCS1FRnbzlw").try_into().unwrap();
        let body = encrypt(&sub, b"When I grow up, I want to be a watermelon", &secret, &salt).unwrap();
        assert_eq!(
            URL_SAFE_NO_PAD.encode(body),
            "DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN"
        );
    }

    #[test]
    fn bad_subscriptions_are_refused() {
        let good = Subscription {
            endpoint: "https://push.example.net/x".into(),
            p256dh: "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4".into(),
            auth: "BTBZMqHH6r4Tts7J_aSIgg".into(),
        };
        good.check().unwrap();
        for bad in [
            Subscription { endpoint: "file:///etc/passwd".into(), ..good.clone() },
            Subscription { endpoint: "https://a b".into(), ..good.clone() },
            Subscription { p256dh: "AAAA".into(), ..good.clone() },
            // Right length, not a point on the curve.
            Subscription { p256dh: URL_SAFE_NO_PAD.encode([4u8; 65]), ..good.clone() },
            Subscription { auth: "short".into(), ..good.clone() },
        ] {
            assert!(bad.check().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn long_text_is_cut_and_the_body_fits_one_record() {
        let body = payload(Kind::Reply, "t", &"é".repeat(5000), Some("c1"));
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["text"].as_str().unwrap().chars().count(), MAX_TEXT);
        assert_eq!(v["kind"], "reply");
        assert!(body.len() < 4096 - 86 - 17);
    }

    #[test]
    fn only_paired_devices_not_looking_are_told_and_unpaired_ones_are_forgotten() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojp-push-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: every test that sets OJP_LINK_DIR holds TEST_ENV.
        unsafe { std::env::set_var("OJP_LINK_DIR", &dir) };
        let sub = |n: u8| Subscription {
            endpoint: format!("http://127.0.0.1:9/{n}"),
            p256dh: "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4".into(),
            auth: "BTBZMqHH6r4Tts7J_aSIgg".into(),
        };
        subscribe("aa", Some(sub(1))).unwrap();
        subscribe("bb", Some(sub(2))).unwrap();
        subscribe("aa", Some(sub(3))).unwrap();
        let stored: Stored = crate::storage::load_json(&path());
        assert_eq!(stored.devices.len(), 2, "one subscription per device");
        assert_eq!(stored.devices.iter().find(|d| d.peer == "aa").unwrap().sub.endpoint, "http://127.0.0.1:9/3");
        // Neither is paired: both are forgotten, nothing is sent.
        notify(Kind::Reply, "t", "x", None, &[]);
        let stored: Stored = crate::storage::load_json(&path());
        assert!(stored.devices.is_empty());
        subscribe("aa", Some(sub(1))).unwrap();
        subscribe("aa", None).unwrap();
        let stored: Stored = crate::storage::load_json(&path());
        assert!(stored.devices.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
