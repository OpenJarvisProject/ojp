//! What can be seen of a web site from outside, for "how is it hosted", "who issued its certificate",
//! "what are its social media". The model used to try `dig` and `curl` for these: the first can't reach the
//! network from check_command's locked service, and the second's output was cut off before the useful part.
//!
//! Everything here only reads: DNS questions to the computer's own resolver, RDAP (the registries' public,
//! keyless replacement for whois), one TLS handshake to see the certificate, and one page request.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream, UdpSocket};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::tools_ext::{check_public_url, http_get_within, join_url};

// --- DNS -------------------------------------------------------------------

const A: u16 = 1;
const NS: u16 = 2;
const CNAME: u16 = 5;
const PTR: u16 = 12;
const MX: u16 = 15;
const AAAA: u16 = 28;

#[derive(Debug, Clone, PartialEq)]
struct Answer {
    kind: u16,
    data: String,
}

/// The resolvers this computer uses; a public non-profit one where it says none (phones).
fn nameservers() -> Vec<IpAddr> {
    let conf = std::fs::read_to_string("/etc/resolv.conf").unwrap_or_default();
    let mut found: Vec<IpAddr> = conf.lines().filter_map(|l| l.trim().strip_prefix("nameserver")).filter_map(|a| a.trim().split('%').next()?.parse().ok()).collect();
    if found.is_empty() {
        found.push(IpAddr::V4(Ipv4Addr::new(9, 9, 9, 9)));
    }
    found
}

fn question(id: u16, name: &str, kind: u16) -> Result<Vec<u8>> {
    let mut q = Vec::with_capacity(32 + name.len());
    q.extend_from_slice(&id.to_be_bytes());
    q.extend_from_slice(&[0x01, 0x00, 0, 1, 0, 0, 0, 0, 0, 0]);
    for label in name.trim_end_matches('.').split('.') {
        if label.is_empty() || label.len() > 63 {
            bail!("{name:?} isn't a domain name");
        }
        q.push(label.len() as u8);
        q.extend_from_slice(label.as_bytes());
    }
    q.push(0);
    q.extend_from_slice(&kind.to_be_bytes());
    q.extend_from_slice(&[0, 1]);
    Ok(q)
}

/// A name in a DNS message at `at`, and where what follows it starts.
fn read_name(msg: &[u8], mut at: usize) -> Result<(String, usize)> {
    let mut labels = Vec::new();
    let mut after = None;
    for _ in 0..64 {
        let len = *msg.get(at).context("cut-off DNS answer")? as usize;
        if len == 0 {
            return Ok((labels.join("."), after.unwrap_or(at + 1)));
        }
        if len & 0xc0 == 0xc0 {
            let to = (len & 0x3f) << 8 | *msg.get(at + 1).context("cut-off DNS answer")? as usize;
            after.get_or_insert(at + 2);
            at = to;
            continue;
        }
        let label = msg.get(at + 1..at + 1 + len).context("cut-off DNS answer")?;
        labels.push(String::from_utf8_lossy(label).into_owned());
        at += 1 + len;
    }
    bail!("DNS answer with a name that loops")
}

/// The answers in a DNS message, or None for a message that isn't the answer to `id`.
fn parse_answer(msg: &[u8], id: u16) -> Result<Option<(u8, bool, Vec<Answer>)>> {
    if msg.len() < 12 || u16::from_be_bytes([msg[0], msg[1]]) != id || msg[2] & 0x80 == 0 {
        return Ok(None);
    }
    let truncated = msg[2] & 0x02 != 0;
    let rcode = msg[3] & 0x0f;
    let questions = u16::from_be_bytes([msg[4], msg[5]]);
    let answers = u16::from_be_bytes([msg[6], msg[7]]);
    let mut at = 12;
    for _ in 0..questions {
        at = read_name(msg, at)?.1 + 4;
    }
    let mut found = Vec::new();
    for _ in 0..answers {
        let (_, next) = read_name(msg, at)?;
        let head = msg.get(next..next + 10).context("cut-off DNS answer")?;
        let kind = u16::from_be_bytes([head[0], head[1]]);
        let len = u16::from_be_bytes([head[8], head[9]]) as usize;
        let start = next + 10;
        let data = msg.get(start..start + len).context("cut-off DNS answer")?;
        let text = match kind {
            A if len == 4 => Some(Ipv4Addr::new(data[0], data[1], data[2], data[3]).to_string()),
            AAAA if len == 16 => Some(std::net::Ipv6Addr::from(<[u8; 16]>::try_from(data)?).to_string()),
            NS | CNAME | PTR => Some(read_name(msg, start)?.0),
            MX if len > 2 => Some(format!("{} {}", u16::from_be_bytes([data[0], data[1]]), read_name(msg, start + 2)?.0)),
            _ => None,
        };
        if let Some(data) = text {
            found.push(Answer { kind, data });
        }
        at = start + len;
    }
    Ok(Some((rcode, truncated, found)))
}

fn ask_over_tcp(server: SocketAddr, q: &[u8], id: u16) -> Result<(u8, Vec<Answer>)> {
    use std::io::{Read, Write};
    let mut s = TcpStream::connect_timeout(&server, Duration::from_secs(3))?;
    s.set_read_timeout(Some(Duration::from_secs(3)))?;
    let mut framed = (q.len() as u16).to_be_bytes().to_vec();
    framed.extend_from_slice(q);
    s.write_all(&framed)?;
    let mut len = [0u8; 2];
    s.read_exact(&mut len)?;
    let mut msg = vec![0u8; u16::from_be_bytes(len) as usize];
    s.read_exact(&mut msg)?;
    let (rcode, _, found) = parse_answer(&msg, id)?.context("the resolver answered something else")?;
    Ok((rcode, found))
}

/// Ask the computer's resolver. An empty list means there are none of that kind.
fn lookup(name: &str, kind: u16) -> Result<Vec<Answer>> {
    let mut id = [0u8; 2];
    let _ = getrandom::fill(&mut id);
    let id = u16::from_be_bytes(id);
    let q = question(id, name, kind)?;
    let mut last = anyhow::anyhow!("no DNS resolver answered");
    for server in nameservers().into_iter().take(3) {
        let server = SocketAddr::new(server, 53);
        let tried = (|| -> Result<(u8, Vec<Answer>)> {
            let socket = UdpSocket::bind(if server.is_ipv4() { "0.0.0.0:0" } else { "[::]:0" })?;
            socket.set_read_timeout(Some(Duration::from_millis(2500)))?;
            for _ in 0..2 {
                socket.send_to(&q, server)?;
                let mut buf = [0u8; 4096];
                while let Ok((n, from)) = socket.recv_from(&mut buf) {
                    if from != server {
                        continue;
                    }
                    match parse_answer(&buf[..n], id)? {
                        Some((_, true, _)) => return ask_over_tcp(server, &q, id),
                        Some((rcode, false, found)) => return Ok((rcode, found)),
                        None => continue,
                    }
                }
            }
            bail!("the DNS resolver {} didn't answer", server.ip())
        })();
        match tried {
            // No such name: an answer, not a failure.
            Ok((0 | 3, found)) => return Ok(found),
            Ok((code, _)) => last = anyhow::anyhow!("the DNS resolver {} failed (code {code})", server.ip()),
            Err(e) => last = e,
        }
    }
    Err(last)
}

fn of_kind(answers: &[Answer], kind: u16) -> Vec<String> {
    answers.iter().filter(|a| a.kind == kind).map(|a| a.data.clone()).collect()
}

/// The domain whose name servers answer for `host` (www.example.co.uk -> example.co.uk), and them.
fn zone_of(host: &str) -> (String, Vec<String>) {
    let labels: Vec<&str> = host.split('.').collect();
    for start in 0..labels.len().saturating_sub(1) {
        let zone = labels[start..].join(".");
        if let Ok(found) = lookup(&zone, NS) {
            let servers = of_kind(&found, NS);
            if !servers.is_empty() {
                return (zone, servers);
            }
        }
    }
    (host.to_string(), Vec::new())
}

fn reverse_name(ip: IpAddr) -> String {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            format!("{}.{}.{}.{}.in-addr.arpa", o[3], o[2], o[1], o[0])
        }
        IpAddr::V6(v) => {
            let nibbles: Vec<String> = v.octets().iter().rev().flat_map(|b| [format!("{:x}", b & 0xf), format!("{:x}", b >> 4)]).collect();
            format!("{}.ip6.arpa", nibbles.join("."))
        }
    }
}

// --- RDAP ------------------------------------------------------------------

/// The name in an RDAP entity's vCard.
fn vcard_name(entity: &Value) -> Option<String> {
    entity["vcardArray"][1].as_array()?.iter().find(|f| f[0] == "fn").and_then(|f| f[3].as_str()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// The name of the first entity, nested ones too, with one of `roles`.
fn entity_with(v: &Value, roles: &[&str]) -> Option<String> {
    for e in v["entities"].as_array().into_iter().flatten() {
        let has = e["roles"].as_array().is_some_and(|r| r.iter().any(|r| r.as_str().is_some_and(|r| roles.contains(&r))));
        if has && let Some(name) = vcard_name(e) {
            return Some(name);
        }
        if let Some(name) = entity_with(e, roles) {
            return Some(name);
        }
    }
    None
}

/// IANA's lists of which registry answers for which top-level domain or address block, kept once read.
static BOOTSTRAP: Mutex<Vec<(&'static str, Value)>> = Mutex::new(Vec::new());

fn bootstrap(file: &'static str) -> Option<Value> {
    if let Some((_, v)) = BOOTSTRAP.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(f, _)| *f == file) {
        return Some(v.clone());
    }
    let v: Value = serde_json::from_str(&http_get_within(&format!("https://data.iana.org/rdap/{file}"), Duration::from_secs(8)).ok()?).ok()?;
    BOOTSTRAP.lock().unwrap_or_else(|e| e.into_inner()).push((file, v.clone()));
    Some(v)
}

/// Is `ip` in the block "a.b.c.d/n" (or an IPv6 one)?
fn in_block(ip: IpAddr, block: &str) -> bool {
    let Some((net, bits)) = block.split_once('/') else { return false };
    let (Ok(net), Ok(bits)) = (net.parse::<IpAddr>(), bits.parse::<u32>()) else { return false };
    let (a, b, width) = match (ip, net) {
        (IpAddr::V4(a), IpAddr::V4(b)) => (u128::from(u32::from(a)), u128::from(u32::from(b)), 32),
        (IpAddr::V6(a), IpAddr::V6(b)) => (u128::from(a), u128::from(b), 128),
        _ => return false,
    };
    if bits > width {
        return false;
    }
    let shift = width - bits;
    shift >= 128 || a >> shift == b >> shift
}

/// The registry server for a lookup, from IANA's lists: the most specific match, HTTPS first.
fn rdap_server(path: &str) -> Option<String> {
    let (kind, key) = path.split_once('/')?;
    let (file, matches): (&'static str, Box<dyn Fn(&str) -> Option<u32>>) = match kind {
        "domain" => {
            let tld = key.rsplit('.').next()?.to_lowercase();
            ("dns.json", Box::new(move |entry: &str| (entry.eq_ignore_ascii_case(&tld)).then_some(0)))
        }
        "ip" => {
            let ip: IpAddr = key.parse().ok()?;
            (if ip.is_ipv4() { "ipv4.json" } else { "ipv6.json" }, Box::new(move |entry: &str| in_block(ip, entry).then(|| entry.split('/').nth(1).and_then(|b| b.parse().ok()).unwrap_or(0))))
        }
        _ => return None,
    };
    let v = bootstrap(file)?;
    let best = v["services"].as_array()?.iter().filter_map(|service| {
        let score = service[0].as_array()?.iter().filter_map(|e| matches(e.as_str()?)).max()?;
        let urls: Vec<&str> = service[1].as_array()?.iter().filter_map(Value::as_str).collect();
        let url = urls.iter().find(|u| u.starts_with("https://")).or(urls.first())?.to_string();
        Some((score, url))
    });
    best.max_by_key(|(score, _)| *score).map(|(_, url)| url)
}

fn rdap(path: &str) -> Result<Value> {
    let url = match rdap_server(path) {
        Some(server) => format!("{}/{path}", server.trim_end_matches('/')),
        // rdap.org sends the question on to the right registry, when IANA's list can't be read.
        None => format!("https://rdap.org/{path}"),
    };
    let body = http_get_within(&url, Duration::from_secs(10))?;
    serde_json::from_str(&body).context("the registry's answer wasn't RDAP")
}

/// Who an address is registered to: (organisation, network name).
fn ip_owner(ip: IpAddr) -> Option<(Option<String>, Option<String>)> {
    let v = rdap(&format!("ip/{ip}")).ok()?;
    let org = entity_with(&v, &["registrant"]).or_else(|| entity_with(&v, &["administrative", "technical", "abuse"]));
    let network = v["name"].as_str().map(str::to_string);
    Some((org, network))
}

struct Registration {
    registrar: Option<String>,
    registered: Option<String>,
    expires: Option<String>,
}

fn domain_registration(domain: &str) -> Result<Registration> {
    let v = rdap(&format!("domain/{domain}"))?;
    let event = |action: &str| {
        v["events"].as_array()?.iter().find(|e| e["eventAction"] == action).and_then(|e| e["eventDate"].as_str()).map(|d| d.chars().take(10).collect())
    };
    Ok(Registration { registrar: entity_with(&v, &["registrar"]), registered: event("registration"), expires: event("expiration") })
}

// --- the certificate -------------------------------------------------------

/// Checks the certificate as a browser would, writes down what it found, and goes on either way: this only
/// looks at the certificate and sends nothing over the connection.
#[derive(Debug)]
struct Recorder {
    inner: Arc<rustls::client::WebPkiServerVerifier>,
    verdict: Mutex<Option<String>>,
}

impl rustls::client::danger::ServerCertVerifier for Recorder {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        intermediates: &[rustls::pki_types::CertificateDer<'_>],
        server_name: &rustls::pki_types::ServerName<'_>,
        ocsp: &[u8],
        now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        let checked = self.inner.verify_server_cert(end_entity, intermediates, server_name, ocsp, now);
        *self.verdict.lock().unwrap_or_else(|e| e.into_inner()) = Some(checked.err().map_or_else(String::new, |e| e.to_string()));
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(&self, message: &[u8], cert: &rustls::pki_types::CertificateDer<'_>, dss: &rustls::DigitallySignedStruct) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(&self, message: &[u8], cert: &rustls::pki_types::CertificateDer<'_>, dss: &rustls::DigitallySignedStruct) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.inner.supported_verify_schemes()
    }
}

struct Certificate {
    subject: String,
    names: Vec<String>,
    issuer: String,
    not_before: u64,
    not_after: u64,
    /// Empty when a browser would trust it, else why not.
    problem: String,
    tls: String,
}

/// "CN=R11,O=Let's Encrypt,C=US" -> the value of `key`.
fn name_part(name: &str, key: &str) -> Option<String> {
    name.split(',').find_map(|p| p.trim().strip_prefix(key)?.strip_prefix('=')).map(|v| v.replace('\\', ""))
}

fn certificate(host: &str, addr: SocketAddr) -> Result<Certificate> {
    use x509_cert::der::Decode;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let roots = Arc::new(rustls::RootCertStore { roots: webpki_roots::TLS_SERVER_ROOTS.to_vec() });
    let inner = rustls::client::WebPkiServerVerifier::builder_with_provider(roots, provider.clone()).build()?;
    let recorder = Arc::new(Recorder { inner, verdict: Mutex::new(None) });
    let config = rustls::ClientConfig::builder_with_provider(provider).with_safe_default_protocol_versions()?.dangerous().with_custom_certificate_verifier(recorder.clone()).with_no_client_auth();
    let name = rustls::pki_types::ServerName::try_from(host.to_string()).context("not a host name")?;
    let mut conn = rustls::ClientConnection::new(Arc::new(config), name)?;
    let mut sock = TcpStream::connect_timeout(&addr, Duration::from_secs(6)).context("nothing answered on the HTTPS port (443)")?;
    sock.set_read_timeout(Some(Duration::from_secs(6)))?;
    sock.set_write_timeout(Some(Duration::from_secs(6)))?;
    while conn.is_handshaking() {
        conn.complete_io(&mut sock).map_err(|e| anyhow::anyhow!("the secure connection failed: {e}"))?;
    }
    let tls = format!("{:?}", conn.protocol_version().context("no TLS version")?).replace("TLSv1_", "TLS 1.").replace("TLSv1", "TLS 1");
    let der = conn.peer_certificates().and_then(|c| c.first()).context("the site showed no certificate")?.clone();
    conn.send_close_notify();
    let _ = conn.complete_io(&mut sock);
    let cert = x509_cert::Certificate::from_der(der.as_ref()).context("its certificate couldn't be read")?;
    let tbs = &cert.tbs_certificate;
    let san = x509_cert::der::asn1::ObjectIdentifier::new_unwrap("2.5.29.17");
    let names = tbs
        .extensions
        .iter()
        .flatten()
        .filter(|e| e.extn_id == san)
        .filter_map(|e| x509_cert::ext::pkix::SubjectAltName::from_der(e.extn_value.as_bytes()).ok())
        .flat_map(|s| s.0)
        .filter_map(|n| match n {
            x509_cert::ext::pkix::name::GeneralName::DnsName(d) => Some(d.as_str().to_string()),
            _ => None,
        })
        .collect();
    let problem = recorder.verdict.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
    Ok(Certificate {
        subject: tbs.subject.to_string(),
        names,
        issuer: tbs.issuer.to_string(),
        not_before: tbs.validity.not_before.to_unix_duration().as_secs(),
        not_after: tbs.validity.not_after.to_unix_duration().as_secs(),
        problem,
        tls,
    })
}

/// 2026-12-25 for a Unix time.
fn date(secs: u64) -> String {
    let days = (secs / 86_400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let doe = days - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn describe_certificate(c: &Certificate) -> String {
    let issuer = match (name_part(&c.issuer, "O"), name_part(&c.issuer, "CN")) {
        (Some(o), Some(cn)) if o != cn => format!("{o} (its certificate {cn})"),
        (Some(o), _) => o,
        (None, Some(cn)) => cn,
        _ => c.issuer.clone(),
    };
    let subject = name_part(&c.subject, "CN").or_else(|| c.names.first().cloned()).unwrap_or_else(|| c.subject.clone());
    let others: Vec<&String> = c.names.iter().filter(|n| **n != subject).collect();
    let also = match others.len() {
        0 => String::new(),
        n if n <= 4 => format!(", also good for {}", others.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")),
        n => format!(", also good for {} and {} more names", others.iter().take(3).map(|s| s.as_str()).collect::<Vec<_>>().join(", "), n - 3),
    };
    let left = (c.not_after as i64 - now() as i64) / 86_400;
    let ends = if left >= 0 { format!("{left} days left") } else { format!("EXPIRED {} days ago", -left) };
    let trust = if c.problem.is_empty() { "Browsers trust it.".to_string() } else { format!("Browsers would NOT trust it: {}.", c.problem) };
    format!("HTTPS certificate: issued by {issuer} to {subject}{also}; valid {} to {} ({ends}). {trust} Connection: {}.", date(c.not_before), date(c.not_after), c.tls)
}

// --- the web server --------------------------------------------------------

/// Headers that say what runs a site or what it goes through.
const TELLING_HEADERS: &[&str] = &[
    "server", "x-powered-by", "via", "x-generator", "x-served-by", "x-cache", "cf-ray", "x-vercel-id", "x-nf-request-id", "x-amz-cf-pop", "x-amz-cf-id", "x-amz-server-side-encryption",
    "x-github-request-id", "x-wix-request-id", "x-shopify-stage", "x-shopid", "x-sucuri-id", "x-fastly-request-id", "x-azure-ref", "x-msedge-ref", "x-goog-generation", "x-cloud-trace-context",
    "x-litespeed-cache", "x-drupal-cache", "x-pantheon-styx-hostname", "x-kinsta-cache", "x-hacker", "platform", "x-hosted-by", "x-host", "x-squarespace-cache",
];

struct Visit {
    hops: Vec<String>,
    status: u16,
    headers: Vec<(String, String)>,
}

/// Ask for a page and note where it sends us and what its server says, without reading the page.
fn visit(url: &str) -> Result<Visit> {
    let mut url = url.to_string();
    let mut hops = vec![url.clone()];
    for _ in 0..6 {
        check_public_url(&url)?;
        let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(8))).max_redirects(0).max_redirects_will_error(false).http_status_as_error(false).build().into();
        let response = agent.get(&url).header("User-Agent", crate::tools_ext::USER_AGENT).call().map_err(|e| anyhow::anyhow!("{}", crate::tools_ext::why_unreachable(&e)))?;
        let status = response.status().as_u16();
        let headers: Vec<(String, String)> = response.headers().iter().map(|(k, v)| (k.as_str().to_lowercase(), v.to_str().unwrap_or("").to_string())).collect();
        if response.status().is_redirection() && let Some(to) = headers.iter().find(|h| h.0 == "location").map(|h| h.1.clone()) {
            url = join_url(&url, &to);
            hops.push(url.clone());
            continue;
        }
        return Ok(Visit { hops, status, headers });
    }
    bail!("it keeps redirecting")
}

// --- putting it together ---------------------------------------------------

/// Hosts, CDNs and site builders, and words that give them away in DNS names, registry names and headers.
const PROVIDERS: &[(&str, &[&str])] = &[
    ("Cloudflare", &["cloudflare", "cf-ray"]),
    ("Google", &["google", "1e100.net", "googlehosted", "googleusercontent", "x-goog", "x-cloud-trace", "gws"]),
    ("Amazon Web Services", &["amazon", "aws", "cloudfront", "x-amz"]),
    ("Microsoft Azure", &["azure", "microsoft", "x-msedge"]),
    ("Fastly", &["fastly"]),
    ("Akamai", &["akamai", "linode"]),
    ("Vercel", &["vercel"]),
    ("Netlify", &["netlify", "x-nf-request-id"]),
    ("GitHub Pages", &["github"]),
    ("Wix", &["wix", "pepyaka"]),
    ("Squarespace", &["squarespace"]),
    ("Shopify", &["shopify", "x-shopid"]),
    ("GoDaddy", &["godaddy", "secureserver.net", "domaincontrol.com", "wsimg"]),
    ("WordPress.com (Automattic)", &["automattic", "wordpress.com", "wp.com"]),
    ("Webflow", &["webflow"]),
    ("Duda", &["dudaone", "multiscreensite", "cdn-website"]),
    ("Weebly / Square", &["weebly", "squareup", "editmysite"]),
    ("Kinsta", &["kinsta"]),
    ("WP Engine", &["wpengine"]),
    ("Pantheon", &["pantheon"]),
    ("DigitalOcean", &["digitalocean"]),
    ("Hetzner", &["hetzner"]),
    ("OVHcloud", &["ovh"]),
    ("Hostinger", &["hostinger"]),
    ("Newfold (Bluehost, HostGator)", &["bluehost", "newfold", "unifiedlayer", "hostgator", "websitewelcome"]),
    ("Namecheap", &["namecheap", "registrar-servers"]),
    ("IONOS", &["ionos", "1and1", "ui-dns"]),
    ("Sucuri", &["sucuri"]),
    ("LiteSpeed", &["litespeed"]),
];

/// The providers that `evidence` names, in the order they are listed in [`PROVIDERS`].
fn providers_in(evidence: &str) -> Vec<&'static str> {
    let evidence = evidence.to_lowercase();
    PROVIDERS.iter().filter(|(_, words)| words.iter().any(|w| evidence.contains(w))).map(|(name, _)| *name).collect()
}

fn named(list: &[&str]) -> String {
    if list.is_empty() { String::new() } else { format!(" ({})", list.join(", ")) }
}

/// The host part of what the user or the model gave: an address, a domain or an IP.
pub fn host_of(address: &str) -> Result<String> {
    let a = address.trim().trim_matches(['"', '\'', '<', '>']);
    let rest = a.split_once("://").map_or(a, |(_, r)| r);
    let host_port = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = host_port.rsplit_once('@').map_or(host_port, |(_, h)| h);
    let host = if host.starts_with('[') { host.trim_start_matches('[').split(']').next().unwrap_or("") } else { host.split(':').next().unwrap_or("") };
    let host = host.trim_end_matches('.').to_lowercase();
    if host.is_empty() || host.contains(char::is_whitespace) {
        bail!("{address:?} isn't a web address or domain");
    }
    let shown = if host.contains(':') { format!("[{host}]") } else { host.clone() };
    check_public_url(&format!("https://{shown}/"))?;
    Ok(host)
}

/// Everything that can be seen of a site from outside, in words the model can pass on.
pub fn site_info(address: &str) -> Result<String> {
    crate::tools_ext::require_internet()?;
    let host = host_of(address)?;
    let ip_given = host.parse::<IpAddr>().ok();
    let mut out = vec![format!("{host}, as seen from outside:")];
    // What serves the site (its headers, what its name is an alias of), and whose network it is on.
    let (mut evidence, mut on_network) = (String::new(), String::new());

    let (records, zone, name_servers, mail) = match ip_given {
        Some(ip) => (vec![Answer { kind: if ip.is_ipv4() { A } else { AAAA }, data: ip.to_string() }], String::new(), Vec::new(), Vec::new()),
        None => {
            let (a, aaaa, (zone, ns)) = std::thread::scope(|s| {
                let a = s.spawn(|| lookup(&host, A));
                let aaaa = s.spawn(|| lookup(&host, AAAA));
                let zone = s.spawn(|| zone_of(&host));
                (a.join().unwrap_or_else(|_| Ok(Vec::new())), aaaa.join().unwrap_or_else(|_| Ok(Vec::new())), zone.join().unwrap_or_default())
            });
            let a = a.with_context(|| format!("couldn't look up {host} in DNS"))?;
            let mut records = a;
            records.extend(aaaa.unwrap_or_default().into_iter().filter(|r| r.kind == AAAA));
            let mail = lookup(&zone, MX).map(|m| of_kind(&m, MX)).unwrap_or_default();
            (records, zone, ns, mail)
        }
    };
    let cnames = of_kind(&records, CNAME);
    let mut v4 = of_kind(&records, A);
    v4.dedup();
    let v6 = of_kind(&records, AAAA);
    if v4.is_empty() && v6.is_empty() {
        bail!("{host} has no address in DNS: no such site, or the name is misspelt");
    }
    let ips: Vec<IpAddr> = v4.iter().chain(&v6).filter_map(|a| a.parse().ok()).collect();
    // Only public addresses are visited: a name may point into the user's own network.
    let first = *ips.first().context("no address")?;
    for ip in &ips {
        let shown = if ip.is_ipv6() { format!("[{ip}]") } else { ip.to_string() };
        check_public_url(&format!("https://{shown}/")).map_err(|_| anyhow::anyhow!("{host} points at {ip}, which is a private address, so I won't look further"))?;
    }
    if ip_given.is_none() {
        let mut line = format!("Addresses (DNS): {}", v4.iter().chain(&v6).take(6).cloned().collect::<Vec<_>>().join(", "));
        if !cnames.is_empty() {
            line.push_str(&format!("; {host} is an alias (CNAME) of {}", cnames.join(" -> ")));
            evidence.push_str(&cnames.join(" "));
        }
        out.push(line + ".");
        if !name_servers.is_empty() {
            out.push(format!("Name servers for {zone}: {}{}.", name_servers.join(", "), named(&providers_in(&name_servers.join(" ")))));
        }
        if !mail.is_empty() {
            let mut sorted = mail.clone();
            sorted.sort_by_key(|m| m.split_whitespace().next().and_then(|p| p.parse::<u16>().ok()).unwrap_or(u16::MAX));
            let hosts: Vec<&str> = sorted.iter().filter_map(|m| m.split_whitespace().nth(1)).filter(|h| !h.is_empty()).take(3).collect();
            let joined = hosts.join(" ").to_lowercase();
            let by = if joined.contains("google") { " (Google Workspace)" } else if joined.contains("outlook") || joined.contains("microsoft") { " (Microsoft 365)" } else { "" };
            out.push(if hosts.is_empty() { format!("Email: {zone} takes no email (its mail record says so).") } else { format!("Email for {zone} goes to: {}{by}.", hosts.join(", ")) });
        }
    }

    let https_name = if ip_given.is_some() { None } else { Some(host.clone()) };
    let (reverse, owner, cert, page, plain, registration) = std::thread::scope(|s| {
        let reverse = s.spawn(|| lookup(&reverse_name(first), PTR).map(|r| of_kind(&r, PTR)).unwrap_or_default());
        let owner = s.spawn(|| ip_owner(first));
        let cert = s.spawn(|| https_name.as_deref().map(|h| certificate(h, SocketAddr::new(first, 443))));
        let page = s.spawn(|| visit(&format!("https://{}/", if first.is_ipv6() && ip_given.is_some() { format!("[{host}]") } else { host.clone() })));
        let plain = s.spawn(|| visit(&format!("http://{}/", if first.is_ipv6() && ip_given.is_some() { format!("[{host}]") } else { host.clone() })));
        let registration = s.spawn(|| if zone.is_empty() { None } else { Some(domain_registration(&zone)) });
        (
            reverse.join().unwrap_or_default(),
            owner.join().ok().flatten(),
            cert.join().ok().flatten(),
            page.join().unwrap_or_else(|_| bail!("failed")),
            plain.join().unwrap_or_else(|_| bail!("failed")),
            registration.join().ok().flatten(),
        )
    });

    let owner_name = owner.as_ref().and_then(|(org, name)| org.clone().or_else(|| name.clone()));
    let mut network = format!("The server at {first}");
    match &owner {
        Some((org, name)) => {
            let org_text = org.clone().or_else(|| name.clone()).unwrap_or_else(|| "an unnamed holder".into());
            network.push_str(&format!(" is on a network registered to {org_text}"));
            if let Some(name) = name.as_ref().filter(|n| Some(*n) != org.as_ref()) {
                network.push_str(&format!(" (network {name})"));
            }
            on_network.push_str(&format!(" {} {}", org.clone().unwrap_or_default(), name.clone().unwrap_or_default()));
        }
        None => network.push_str(" belongs to a network whose owner couldn't be looked up (the registry didn't answer)"),
    }
    if let Some(r) = reverse.first() {
        network.push_str(&format!("; its own name (reverse DNS) is {r}"));
        on_network.push_str(&format!(" {r}"));
    }
    out.push(network + ".");

    match cert {
        Some(Ok(c)) => out.push(describe_certificate(&c)),
        Some(Err(e)) => out.push(format!("HTTPS certificate: couldn't be seen: {e:#}.")),
        None => {}
    }

    match &page {
        Ok(v) => {
            let telling: Vec<String> = v.headers.iter().filter(|(k, _)| TELLING_HEADERS.contains(&k.as_str())).map(|(k, val)| format!("{k}: {}", crate::tools_ext::clip(val, 60))).take(8).collect();
            for (k, val) in v.headers.iter().filter(|(k, _)| TELLING_HEADERS.contains(&k.as_str())) {
                evidence.push_str(&format!(" {k} {val}"));
            }
            let mut line = format!("Web server: answered {}", v.status);
            if v.hops.len() > 1 {
                line.push_str(&format!(" after sending the visitor on to {}", v.hops[1..].join(" -> ")));
            }
            if telling.is_empty() {
                line.push_str("; its headers don't say what it runs");
            } else {
                line.push_str(&format!("; it says {}", telling.join("; ")));
            }
            if v.headers.iter().any(|(k, _)| k == "strict-transport-security") {
                line.push_str("; it tells browsers to always use HTTPS (HSTS)");
            }
            out.push(line + ".");
        }
        Err(e) => out.push(format!("Web server: the page couldn't be loaded: {e:#}.")),
    }
    if let Ok(p) = &plain {
        let to_https = p.hops.iter().skip(1).any(|h| h.starts_with("https://"));
        out.push(if to_https { "Plain http:// sends visitors on to https://.".into() } else { format!("Plain http:// does NOT move visitors to https:// (it answered {}).", p.status) });
    }

    if let Some(Err(e)) = &registration {
        out.push(format!("Domain {zone}: its registration couldn't be looked up ({e:#}); try again later."));
    }
    if let Some(Ok(r)) = registration {
        let mut line = format!("Domain {zone}:");
        if let Some(reg) = &r.registrar {
            line.push_str(&format!(" registered through {reg}"));
        }
        if let Some(d) = &r.registered {
            line.push_str(&format!(", first registered {d}"));
        }
        if let Some(d) = &r.expires {
            line.push_str(&format!(", paid up until {d}"));
        }
        if line.ends_with(':') {
            line.push_str(" the registry gave no details");
        }
        out.push(line + ".");
    }

    let serving = providers_in(&evidence);
    let network: Vec<&str> = providers_in(&on_network).into_iter().filter(|p| !serving.contains(p)).collect();
    out.push(match (serving.is_empty(), network.is_empty()) {
        (true, true) => match &owner_name {
            Some(owner) => format!("Hosting: not with a well-known host or site builder; the server's network belongs to {owner}, so it is hosted there (by them, or by a company renting space from them)."),
            None => "Hosting: not with a well-known host or site builder, and the server's network owner couldn't be looked up.".into(),
        },
        (false, true) => format!("Hosting: served by {} (from its web server's headers and DNS).", serving.join(" and ")),
        (true, false) => format!("Hosting: on the network of {} (from who owns the server's address). A proxy can hide the real host.", network.join(" and ")),
        (false, false) => format!("Hosting: served by {} (from its web server's headers and DNS), running on the network of {} (who owns the server's address).", serving.join(" and "), network.join(" and ")),
    });
    Ok(out.join("\n"))
}

// --- what a page links to --------------------------------------------------

const SOCIAL: &[(&str, &[&str])] = &[
    ("Facebook", &["facebook.com", "fb.com", "fb.me"]),
    ("Instagram", &["instagram.com"]),
    ("X (Twitter)", &["twitter.com", "x.com"]),
    ("TikTok", &["tiktok.com"]),
    ("YouTube", &["youtube.com", "youtu.be"]),
    ("LinkedIn", &["linkedin.com"]),
    ("Pinterest", &["pinterest.com"]),
    ("Threads", &["threads.net", "threads.com"]),
    ("Bluesky", &["bsky.app"]),
    ("Snapchat", &["snapchat.com"]),
    ("Reddit", &["reddit.com"]),
    ("Discord", &["discord.gg", "discord.com"]),
    ("GitHub", &["github.com"]),
    ("Mastodon", &["mastodon.social"]),
    ("Yelp", &["yelp.com"]),
    ("Tripadvisor", &["tripadvisor.com"]),
    ("Untappd", &["untappd.com"]),
    ("Google Maps", &["maps.google.", "google.com/maps", "goo.gl/maps", "maps.app.goo.gl"]),
];

/// Services a page's code gives away, and what to call them.
const BUILT_WITH: &[(&str, &str)] = &[
    ("wp-content", "WordPress"),
    ("cdn.shopify.com", "Shopify"),
    ("static.wixstatic.com", "Wix"),
    ("wix.com", "Wix"),
    ("squarespace", "Squarespace"),
    ("webflow", "Webflow"),
    ("img1.wsimg.com", "GoDaddy Website Builder"),
    ("irp.cdn-website.com", "Duda"),
    ("weebly", "Weebly / Square Online"),
    ("editmysite", "Weebly / Square Online"),
    ("popmenu", "Popmenu (restaurant sites)"),
    ("getbento", "BentoBox (restaurant sites)"),
    ("spothopper", "SpotHopper (restaurant sites)"),
    ("toasttab", "Toast (restaurant ordering)"),
    ("opentable", "OpenTable (reservations)"),
    ("resy.com", "Resy (reservations)"),
    ("tock", "Tock (reservations)"),
    ("square.site", "Square Online"),
    ("/_next/", "Next.js"),
    ("gatsby", "Gatsby"),
    ("googletagmanager.com", "Google Tag Manager"),
    ("google-analytics.com", "Google Analytics"),
    ("gtag(", "Google Analytics"),
    ("connect.facebook.net", "Meta (Facebook) Pixel"),
    ("hotjar", "Hotjar"),
    ("mailchimp", "Mailchimp"),
    ("klaviyo", "Klaviyo"),
    ("recaptcha", "Google reCAPTCHA"),
    ("hcaptcha", "hCaptcha"),
    ("fonts.googleapis.com", "Google Fonts"),
    ("use.typekit.net", "Adobe Fonts"),
    ("jquery", "jQuery"),
    ("cloudflareinsights", "Cloudflare Web Analytics"),
    ("umami", "Umami (visitor statistics)"),
    ("plausible.io", "Plausible (visitor statistics)"),
    ("elfsight", "Elfsight widgets"),
    ("calendly", "Calendly"),
    ("stripe.com", "Stripe (payments)"),
    ("paypal.com", "PayPal"),
];

/// The values of `attr` in the page's tags, in order.
fn attribute_values<'a>(html: &'a str, lower: &str, attr: &str) -> Vec<&'a str> {
    let needle = format!("{attr}=");
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(at) = lower[from..].find(&needle) {
        let start = from + at + needle.len();
        from = start;
        // Only a whole attribute: " href=", not "data-href=".
        if !lower[..start - needle.len()].ends_with(|c: char| c.is_whitespace()) {
            continue;
        }
        let rest = &html[start..];
        let value = match rest.chars().next() {
            Some(q @ ('"' | '\'')) => rest[1..].split(q).next(),
            _ => rest.split(|c: char| c.is_whitespace() || c == '>').next(),
        };
        if let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) {
            found.push(v);
        }
    }
    found
}

fn without_scheme(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let rest = rest.strip_prefix("www.").or_else(|| rest.strip_prefix("m.")).unwrap_or(rest);
    rest.split(['?', '#']).next().unwrap_or(rest).trim_end_matches('/').to_string()
}

fn host_part(url: &str) -> String {
    without_scheme(url).split('/').next().unwrap_or("").to_lowercase()
}

/// What the page's schema.org data (JSON-LD) says about the business: social links, phone, address, hours.
fn structured(html: &str, lower: &str) -> (Vec<String>, Vec<String>) {
    let (mut same_as, mut facts) = (Vec::new(), Vec::new());
    let mut from = 0;
    while let Some(at) = lower[from..].find("application/ld+json") {
        let start = from + at;
        let Some(open) = lower[start..].find('>').map(|o| start + o + 1) else { break };
        let Some(close) = lower[open..].find("</script").map(|c| open + c) else { break };
        from = close;
        let Ok(v) = serde_json::from_str::<Value>(html[open..close].trim()) else { continue };
        let mut items = vec![v];
        while let Some(item) = items.pop() {
            match &item {
                Value::Array(a) => items.extend(a.iter().cloned()),
                Value::Object(o) => {
                    if let Some(graph) = o.get("@graph") {
                        items.push(graph.clone());
                    }
                    match o.get("sameAs") {
                        Some(Value::String(s)) => same_as.push(s.clone()),
                        Some(Value::Array(a)) => same_as.extend(a.iter().filter_map(|s| s.as_str().map(str::to_string))),
                        _ => {}
                    }
                    if let Some(t) = o.get("telephone").and_then(Value::as_str) {
                        facts.push(format!("phone {t}"));
                    }
                    if let Some(a) = o.get("address") {
                        let address = match a {
                            Value::String(s) => s.clone(),
                            Value::Object(p) => ["streetAddress", "addressLocality", "addressRegion", "postalCode"].iter().filter_map(|k| p.get(*k).and_then(Value::as_str)).collect::<Vec<_>>().join(", "),
                            _ => String::new(),
                        };
                        if !address.is_empty() {
                            facts.push(format!("address {address}"));
                        }
                    }
                    for (key, label) in [("openingHours", "hours"), ("priceRange", "prices"), ("servesCuisine", "food"), ("foundingDate", "founded")] {
                        match o.get(key) {
                            Some(Value::String(s)) => facts.push(format!("{label} {s}")),
                            Some(Value::Array(a)) => facts.push(format!("{label} {}", a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", "))),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
    facts.dedup();
    (same_as, facts)
}

/// The `<meta name="generator">` of a page: what made it.
fn generator<'a>(html: &'a str, lower: &str) -> Option<&'a str> {
    let at = lower.find("name=\"generator\"")?;
    let start = lower[..at].rfind('<')?;
    let end = at + lower[at..].find('>')?;
    let from = start + lower[start..end].find("content=\"")? + 9;
    html[from..end].split('"').next().map(str::trim).filter(|g| !g.is_empty())
}

/// What a page links to and is made with, from its HTML: social media, contact details, its other pages,
/// the services in its code. Menus and footers, where most of this is, don't make it into the page's text.
pub fn page_facts(html: &str, url: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let here = host_part(url);
    let site = here.trim_start_matches("www.");
    let (same_as, facts) = structured(html, &lower);
    let hrefs: Vec<String> = attribute_values(html, &lower, "href").into_iter().map(|h| h.replace("&amp;", "&")).chain(same_as).collect();

    let mut social: Vec<(String, String)> = Vec::new();
    let (mut phones, mut emails, mut pages) = (Vec::new(), Vec::new(), Vec::new());
    for href in &hrefs {
        let low = href.to_lowercase();
        if let Some(t) = low.strip_prefix("tel:") {
            let t = t.trim().to_string();
            if !phones.contains(&t) {
                phones.push(t);
            }
            continue;
        }
        if let Some(m) = low.strip_prefix("mailto:") {
            let m = m.split('?').next().unwrap_or(m).to_string();
            if !m.is_empty() && !emails.contains(&m) {
                emails.push(m);
            }
            continue;
        }
        if low.starts_with('#') || low.starts_with("javascript:") || low.starts_with("data:") {
            continue;
        }
        let full = join_url(url, href);
        let host = host_part(&full);
        if let Some((name, _)) = SOCIAL.iter().find(|(_, domains)| domains.iter().any(|d| host == *d || host.ends_with(&format!(".{d}")) || without_scheme(&full).to_lowercase().starts_with(d))) {
            let bare = without_scheme(&full);
            let sharing = ["sharer", "/share", "intent/", "plugins/", "/tr?", "/tr/", "dialog/", "embed"].iter().any(|s| bare.to_lowercase().contains(s));
            let is_home = bare.split('/').count() < 2 && !name.starts_with("Google");
            let again = social.iter().any(|(n, b)| b.eq_ignore_ascii_case(&bare) || n.starts_with("Google") && *n == *name);
            if !sharing && !is_home && !again {
                social.push((name.to_string(), bare));
            }
            continue;
        }
        let same_site = host == here || host.trim_start_matches("www.") == site;
        let asset = [".css", ".js", ".png", ".jpg", ".jpeg", ".webp", ".svg", ".ico", ".woff", ".woff2", ".xml", ".json", ".webmanifest", ".pdf"].iter().any(|e| full.to_lowercase().split(['?', '#']).next().unwrap_or("").ends_with(e));
        if same_site && !asset && !full.contains("/wp-json") && !full.contains("/feed") {
            let clean = full.split('#').next().unwrap_or(&full).trim_end_matches('/').to_string();
            if !clean.is_empty() && without_scheme(&clean) != without_scheme(url) && !pages.contains(&clean) {
                pages.push(clean);
            }
        }
    }

    let mut built: Vec<&str> = Vec::new();
    if let Some(generator) = generator(html, &lower) {
        built.push(generator);
    }
    for (needle, name) in BUILT_WITH {
        if lower.contains(needle) && !built.iter().any(|b| b.to_lowercase().contains(&name.to_lowercase()) || name.to_lowercase().contains(&b.to_lowercase())) {
            built.push(name);
        }
    }
    let mut scripts: Vec<String> = attribute_values(html, &lower, "src").into_iter().filter(|s| s.contains("://") || s.starts_with("//")).map(|s| host_part(&join_url(url, s))).filter(|h| !h.is_empty() && h.trim_start_matches("www.") != site).collect();
    scripts.sort();
    scripts.dedup();

    let mut out = Vec::new();
    if social.is_empty() {
        out.push("Social media: the page links to none.".to_string());
    } else {
        out.push(format!("Social media linked from the page: {}.", social.iter().take(12).map(|(n, b)| format!("{n} {b}")).collect::<Vec<_>>().join(", ")));
    }
    let mut contact: Vec<String> = phones.iter().take(3).map(|p| format!("phone {p}")).collect();
    contact.extend(emails.iter().take(3).map(|e| format!("email {e}")));
    if !contact.is_empty() {
        out.push(format!("Contact links on the page: {}.", contact.join(", ")));
    }
    if !facts.is_empty() {
        out.push(format!("The page's own business details (structured data): {}.", facts.iter().take(8).map(|f| crate::tools_ext::clip(f, 160)).collect::<Vec<_>>().join("; ")));
    }
    if !pages.is_empty() {
        out.push(format!("Other pages on the site ({} in all; read one with web_fetch): {}.", pages.len(), pages.iter().take(12).cloned().collect::<Vec<_>>().join(" , ")));
    }
    if !built.is_empty() {
        out.push(format!("Made with or using: {}.", built.join(", ")));
    }
    if !scripts.is_empty() {
        out.push(format!("Pictures and code loaded from: {}.", scripts.iter().take(10).cloned().collect::<Vec<_>>().join(", ")));
    }
    out.join("\n")
}

// --- commands the model reaches for ----------------------------------------

/// Does `word` look like a web address or a domain?
pub fn is_address(word: &str) -> bool {
    let w = word.trim().trim_matches(['"', '\'']);
    if w.starts_with("http://") || w.starts_with("https://") {
        return true;
    }
    if w.contains(['@', '=', '*']) || w.starts_with(['-', '+', '/', '.', '~']) {
        return false;
    }
    if w.parse::<IpAddr>().is_ok() {
        return true;
    }
    let host = w.split('/').next().unwrap_or(w).split(':').next().unwrap_or("");
    let Some((name, end)) = host.rsplit_once('.') else { return false };
    !name.is_empty() && (2..=24).contains(&end.len()) && end.chars().all(|c| c.is_ascii_alphabetic()) && host.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
        && !["txt", "md", "rs", "py", "sh", "json", "toml", "log", "conf", "html", "jpg", "png", "mp4", "mp3", "pdf"].contains(&end.to_lowercase().as_str())
}

/// The web tool that does what a network command was meant to: (tool, argument name, value). The commands'
/// locked service has no network, and `curl`'s output is cut off long before the end of a page.
pub fn instead_of_command(command: &str) -> Option<(&'static str, &'static str, String)> {
    let first = command.split(['|', ';', '&', '>']).next()?.trim();
    let words: Vec<&str> = first.split_whitespace().map(|w| w.trim_matches(['"', '\''])).collect();
    let program = words.first()?.rsplit('/').next()?;
    let target = || words.iter().skip(1).find(|w| is_address(w)).map(|w| w.to_string());
    match program {
        "curl" | "wget" | "xh" | "http" | "https" | "lynx" | "w3m" | "links" => {
            let url = target()?;
            let headers_only = words.iter().any(|w| matches!(*w, "-I" | "--head" | "-v" | "-vI" | "-Iv" | "-sI" | "-Is" | "-sIL" | "-IL" | "-LI" | "--verbose" | "--spider" | "-S" | "--server-response"));
            if headers_only {
                Some(("site_info", "address", url))
            } else {
                Some(("web_fetch", "url", if url.contains("://") { url } else { format!("https://{url}") }))
            }
        }
        "dig" | "kdig" | "drill" | "nslookup" | "host" | "whois" | "ping" | "ping6" | "traceroute" | "tracepath" | "mtr" | "sslscan" | "testssl" | "testssl.sh" => {
            Some(("site_info", "address", target()?))
        }
        "openssl" if words.contains(&"s_client") => {
            let at = words.iter().position(|w| *w == "-connect" || *w == "-servername")?;
            let host = words.get(at + 1)?.split(':').next()?.to_string();
            is_address(&host).then_some(("site_info", "address", host))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dns_questions_and_answers_round_trip() {
        let q = question(0x1234, "example.com", A).unwrap();
        assert_eq!(&q[..4], &[0x12, 0x34, 0x01, 0x00]);
        assert!(q.windows(8).any(|w| w == b"\x07example"));
        // An answer: the question, then example.com (as a pointer to it) A 93.184.215.14 and a CNAME.
        let mut msg = q.clone();
        msg[2] = 0x81;
        msg[3] = 0x80;
        msg[7] = 2;
        msg.extend_from_slice(&[0xc0, 12, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4, 93, 184, 215, 14]);
        msg.extend_from_slice(&[0xc0, 12, 0, 5, 0, 1, 0, 0, 0, 60, 0, 6, 3, b'c', b'd', b'n', 0xc0, 20]);
        let (rcode, truncated, found) = parse_answer(&msg, 0x1234).unwrap().unwrap();
        assert_eq!((rcode, truncated), (0, false));
        assert_eq!(found[0], Answer { kind: A, data: "93.184.215.14".into() });
        assert_eq!(found[1], Answer { kind: CNAME, data: "cdn.com".into() });
        assert!(parse_answer(&msg, 0x9999).unwrap().is_none(), "someone else's answer is ignored");
        assert!(question(1, "a..b", A).is_err());
        // A pointer to itself mustn't loop forever.
        let mut looped = msg.clone();
        looped.extend_from_slice(&[0xc0, (looped.len()) as u8]);
        assert!(read_name(&looped, looped.len() - 2).is_err());
    }

    #[test]
    fn address_blocks_are_matched() {
        assert!(in_block("75.2.60.5".parse().unwrap(), "75.0.0.0/8") && !in_block("76.2.60.5".parse().unwrap(), "75.0.0.0/8"));
        assert!(in_block("2606:4700::1".parse().unwrap(), "2606:4700::/32") && !in_block("2606:4701::1".parse().unwrap(), "2606:4700::/32"));
        assert!(in_block("1.2.3.4".parse().unwrap(), "0.0.0.0/0") && !in_block("1.2.3.4".parse().unwrap(), "2001::/16"));
    }

    #[test]
    fn reverse_names_and_dates() {
        assert_eq!(reverse_name("8.8.4.4".parse().unwrap()), "4.4.8.8.in-addr.arpa");
        assert!(reverse_name("2001:db8::1".parse().unwrap()).ends_with("8.b.d.0.1.0.0.2.ip6.arpa"));
        assert_eq!(date(0), "1970-01-01");
        assert_eq!(date(1_798_156_800), "2026-12-25");
        assert_eq!(date(951_782_400), "2000-02-29");
    }

    #[test]
    fn hosts_are_taken_from_what_people_write_and_private_ones_refused() {
        assert_eq!(host_of("https://Example.com/menu?x=1").unwrap(), "example.com");
        assert_eq!(host_of("www.example.com:8443").unwrap(), "www.example.com");
        assert_eq!(host_of("8.8.8.8").unwrap(), "8.8.8.8");
        assert!(host_of("http://192.168.1.10/").is_err());
        assert!(host_of("localhost").is_err());
        assert!(host_of("router.lan").is_err());
    }

    #[test]
    fn certificate_names_are_read() {
        assert_eq!(name_part("CN=R11,O=Let's Encrypt,C=US", "O").as_deref(), Some("Let's Encrypt"));
        assert_eq!(name_part("CN=R11,O=Let's Encrypt,C=US", "CN").as_deref(), Some("R11"));
        let c = Certificate { subject: "CN=example.com".into(), names: vec!["example.com".into(), "www.example.com".into()], issuer: "CN=WE1,O=Google Trust Services,C=US".into(), not_before: 0, not_after: now() + 10 * 86_400 + 60, problem: String::new(), tls: "TLS 1.3".into() };
        let text = describe_certificate(&c);
        assert!(text.contains("issued by Google Trust Services (its certificate WE1) to example.com, also good for www.example.com"), "{text}");
        assert!(text.contains("10 days left") && text.contains("Browsers trust it"), "{text}");
        let bad = Certificate { problem: "invalid peer certificate: Expired".into(), not_after: now() - 3 * 86_400, ..c };
        let text = describe_certificate(&bad);
        assert!(text.contains("EXPIRED 3 days ago") && text.contains("NOT trust"), "{text}");
    }

    #[test]
    fn providers_are_recognised_from_names_and_headers() {
        assert_eq!(providers_in("ns1.cloudflare.com cf-ray 123"), vec!["Cloudflare"]);
        assert_eq!(providers_in("Google LLC GOOGLE-CLOUD"), vec!["Google"]);
        assert_eq!(providers_in("server Pepyaka x-wix-request-id 1"), vec!["Wix"]);
        assert!(providers_in("Some Local ISP").is_empty());
    }

    const PAGE: &str = r##"<html><head><title>The Farm</title><meta name="generator" content="WordPress 6.4">
        <link rel="stylesheet" href="/wp-content/style.css"><script src="https://www.googletagmanager.com/gtag/js?id=G-1"></script>
        <script type="application/ld+json">{"@context":"https://schema.org","@type":"Restaurant","telephone":"(555) 010-2000",
        "address":{"streetAddress":"1 Main St","addressLocality":"Springfield","addressRegion":"OH"},"sameAs":["https://www.yelp.com/biz/the-farm"]}</script></head>
        <body><nav><a href="/menu/">Menu</a> <a href='/about'>About</a> <a href="#top">Top</a></nav><p>Welcome</p>
        <footer><a href="https://www.facebook.com/thefarm/">Facebook</a> <a href="https://instagram.com/the.farm">IG</a>
        <a href="https://www.facebook.com/sharer/sharer.php?u=x">Share</a> <a href="tel:+15550102000">Call</a>
        <a href="mailto:hello@farm.example?subject=hi">Mail</a> <a data-href="https://x.com/nope">no</a></footer></body></html>"##;

    #[test]
    fn a_page_gives_its_social_media_contacts_pages_and_makings() {
        let facts = page_facts(PAGE, "https://www.farm.example/");
        assert!(facts.contains("Facebook facebook.com/thefarm") && facts.contains("Instagram instagram.com/the.farm") && facts.contains("Yelp yelp.com/biz/the-farm"), "{facts}");
        assert!(!facts.contains("sharer") && !facts.contains("x.com/nope"), "share buttons and data- attributes aren't profiles: {facts}");
        assert!(facts.contains("phone +15550102000") && facts.contains("email hello@farm.example"), "{facts}");
        assert!(facts.contains("phone (555) 010-2000") && facts.contains("address 1 Main St, Springfield, OH"), "{facts}");
        assert!(facts.contains("https://www.farm.example/menu") && facts.contains("https://www.farm.example/about") && !facts.contains("style.css"), "{facts}");
        assert!(facts.contains("WordPress 6.4") && facts.contains("Google Tag Manager") && facts.contains("loaded from: googletagmanager.com"), "{facts}");
        assert_eq!(page_facts("<p>hi</p>", "https://a.example/"), "Social media: the page links to none.");
    }

    #[test]
    fn network_commands_become_web_tools() {
        assert_eq!(instead_of_command("curl -s https://thetiltedfarmer.com/"), Some(("web_fetch", "url", "https://thetiltedfarmer.com/".into())));
        assert_eq!(instead_of_command("curl -s https://a.example/ | grep -i facebook"), Some(("web_fetch", "url", "https://a.example/".into())));
        assert_eq!(instead_of_command("curl -sI https://a.example/"), Some(("site_info", "address", "https://a.example/".into())));
        assert_eq!(instead_of_command("dig https://thetiltedfarmer.com/"), Some(("site_info", "address", "https://thetiltedfarmer.com/".into())));
        assert_eq!(instead_of_command("dig +short thetiltedfarmer.com NS"), Some(("site_info", "address", "thetiltedfarmer.com".into())));
        assert_eq!(instead_of_command("whois example.org"), Some(("site_info", "address", "example.org".into())));
        assert_eq!(instead_of_command("echo | openssl s_client -connect example.org:443"), None, "only the first command counts");
        assert_eq!(instead_of_command("openssl s_client -connect example.org:443 -servername example.org"), Some(("site_info", "address", "example.org".into())));
        assert_eq!(instead_of_command("cat notes.txt"), None);
        assert_eq!(instead_of_command("curl --version"), None);
        assert!(!is_address("notes.txt") && !is_address("-I") && !is_address("+short") && is_address("1.1.1.1") && is_address("a.example"));
    }

    /// Uses the network: `OJP_SITE=example.org cargo test -p ojp-core --lib -- --ignored live_site --nocapture`.
    #[test]
    #[ignore]
    fn live_site() {
        crate::tools_ext::set_policy(crate::tools_ext::Policy { internet: true });
        let site = std::env::var("OJP_SITE").unwrap_or_else(|_| "example.org".into());
        println!("{}\n---", site_info(&site).unwrap_or_else(|e| format!("Error: {e:#}")));
        println!("{}", crate::tools_ext::web_fetch(&format!("https://{site}/")).unwrap_or_else(|e| format!("Error: {e:#}")));
    }
}
