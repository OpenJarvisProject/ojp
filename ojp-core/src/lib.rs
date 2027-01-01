//! ojp-core: everything the OJP apps share, with no UI.
//!
//! Every piece is optional and swappable (config.toml): a router model, a
//! main model (in-process GGUF or any OpenAI-compatible server), tools, and
//! the persona (name, wake word, voice). A piece that is missing or fails
//! degrades gracefully instead of taking the rest down; see engine.rs.
/// For the apps, which pass tool arguments along.
pub use serde_json;

pub mod actions;
pub mod agent;
pub mod brain;
pub mod chats;
pub mod commands;
pub mod index;
pub mod games;
pub mod todo;
#[cfg(unix)]
pub mod daemon;
pub mod config;
pub mod cpu;
pub mod dsp;
#[cfg(target_os = "linux")]
pub mod desktop;
pub mod download;
pub mod engine;
pub mod chatmark;
pub mod format;
pub mod learn;
pub mod link;
pub mod manual;
pub mod math;
pub mod memory;
pub mod model;
pub mod platform;
pub mod push;
pub mod site;
pub mod reminders;
pub mod research;
pub mod review;
pub mod root;
pub mod router;
pub mod storage;
pub mod template;
pub mod tools;
pub mod tools_android;
pub mod tools_ext;
pub mod tasks;
pub mod tts;
pub mod units;
pub mod when;

pub use config::Config;
pub use engine::{Engine, Event};
pub use router::Route;

/// One lock for every test that changes process-wide environment variables (HOME, ...).
#[cfg(test)]
pub(crate) static TEST_ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());
