//! Chat messages' formatting, as Fluxer (and Discord) read it, turned into the markdown Slint's
//! `StyledText` draws.
//!
//! What people type: `**bold**`, `*italic*` or `_italic_`, `__underline__`, `~~strikethrough~~`,
//! `***bold italic***`, `` `code` ``, code blocks between ```` ``` ```` lines, `||spoilers||`,
//! `[masked links](https://…)`, bare `https://` links, `> quotes`, `>>> ` (the rest of the message
//! quoted), `#`/`##`/`###` headings, `-# subtext`, `- ` / `* ` / `1. ` lists, and `\` before a
//! character to type it as it is. A model's replies use the same (plus tables and `---` lines).
//!
//! Slint has no sizes or backgrounds in styled text, and rejects block quotes, headings and code
//! blocks: headings are bold, quotes get a bar, subtext is grey, code blocks are lines of code, and
//! spoilers show as blocks until the message is tapped.
use crate::format::breakable;

/// For `-#` subtext and the bar of a quote: readable on light and dark themes.
const MUTED: &str = "#8c8c8c";

/// `text` as markdown `StyledText::from_markdown` accepts. `reveal`: show what spoilers hide.
pub fn to_slint(text: &str, reveal: bool) -> String {
    // Slint's own interpolation marker, never meant as text.
    let text = text.replace('\u{e541}', "");
    let mut out: Vec<String> = Vec::new();
    let mut fence: Option<String> = None;
    let mut quoted_rest = false;
    let lines: Vec<&str> = text.lines().collect();
    for (n, line) in lines.iter().copied().enumerate() {
        let trimmed = line.trim_start();
        if let Some(open) = &fence {
            if trimmed.starts_with(open.as_str()) {
                fence = None;
            } else {
                out.push(code_line(line));
            }
            continue;
        }
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            fence = Some(trimmed[..3].to_string());
            continue;
        }
        let mut line = line;
        let mut quote = quoted_rest;
        if !quoted_rest && let Some(rest) = line.strip_prefix(">>> ") {
            quoted_rest = true;
            quote = true;
            line = rest;
        } else if let Some(rest) = line.strip_prefix("> ").or_else(|| (line == ">").then_some("")) {
            quote = true;
            line = rest;
        }
        let bar = if quote { format!("<font color=\"{MUTED}\">▎</font> ") } else { String::new() };
        // A table: its rows as cells between thin bars, the header (the row above the |---| line) bold.
        if let Some(cells) = table_row(line) {
            if cells.iter().all(|c| !c.is_empty() && c.chars().all(|c| matches!(c, '-' | ':'))) {
                continue;
            }
            let header = lines.get(n + 1).and_then(|l| table_row(l)).is_some_and(|c| c.iter().all(|c| !c.is_empty() && c.chars().all(|c| matches!(c, '-' | ':'))));
            let cells: Vec<String> = cells.iter().map(|c| if header { wrap("**", &inline(c, reveal)) } else { inline(c, reveal) }).collect();
            out.push(format!("{bar}{}", cells.join(&format!(" <font color=\"{MUTED}\">│</font> "))));
            continue;
        }
        out.push(format!("{bar}{}", block_line(line, reveal)));
    }
    // A blank line would end a paragraph and drop the gap; keep one paragraph per line, empty ones as a space.
    out.into_iter().map(|l| if l.trim().is_empty() { "\u{a0}".to_string() } else { l }).collect::<Vec<_>>().join("\n")
}

/// A line of a code block: code, its spaces kept.
fn code_line(line: &str) -> String {
    let line = line.replace('\t', "    ");
    if line.trim().is_empty() {
        return "\u{a0}".into();
    }
    // Leading spaces would be trimmed inside the code span: non-breaking ones keep the indentation.
    let indent = line.len() - line.trim_start().len();
    let body = format!("{}{}", "\u{a0}".repeat(indent), line.trim_start());
    code_span(&body)
}

fn code_span(code: &str) -> String {
    let longest = code.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let ticks = "`".repeat(longest + 1);
    // A space inside the ticks when the code starts or ends with one (CommonMark strips one each side).
    let pad = if code.starts_with('`') || code.ends_with('`') { " " } else { "" };
    format!("{ticks}{pad}{code}{pad}{ticks}")
}

/// A line outside code blocks: its block kind, then its inline formatting.
fn block_line(line: &str, reveal: bool) -> String {
    let indent: String = line.chars().take_while(|c| *c == ' ').collect();
    let rest = &line[indent.len()..];
    // A line of only dashes, stars or underscores: a rule.
    let compact: String = rest.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.len() >= 3 && (compact.chars().all(|c| c == '-') || compact.chars().all(|c| c == '*') || compact.chars().all(|c| c == '_')) {
        return format!("<font color=\"{MUTED}\">────────────</font>");
    }
    if let Some(sub) = rest.strip_prefix("-# ") {
        return format!("<font color=\"{MUTED}\">{}</font>", inline(sub, reveal));
    }
    for marks in ["### ", "## ", "# "] {
        if let Some(heading) = rest.strip_prefix(marks) {
            return wrap("**", &inline(heading, reveal));
        }
    }
    for bullet in ["- ", "* ", "+ ", "• "] {
        if let Some(item) = rest.strip_prefix(bullet) {
            return format!("{indent}- {}", inline(item, reveal));
        }
    }
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if !digits.is_empty() && digits.len() <= 9 && let Some(item) = rest[digits.len()..].strip_prefix(". ") {
        return format!("{indent}{digits}. {}", inline(item, reveal));
    }
    format!("{}{}", if indent.is_empty() { "" } else { "\u{a0}\u{a0}" }, inline(rest, reveal))
}

/// The cells of a markdown table row (`| a | b |`), trimmed.
fn table_row(line: &str) -> Option<Vec<String>> {
    let row = line.trim();
    let inner = row.strip_prefix('|')?.strip_suffix('|')?;
    if inner.is_empty() {
        return None;
    }
    Some(inner.split('|').map(|c| c.trim().to_string()).collect())
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    Text(String),
    Code(String),
    Bold(Vec<Node>),
    Italic(Vec<Node>),
    Underline(Vec<Node>),
    Strike(Vec<Node>),
    Spoiler(Vec<Node>),
    Link(Vec<Node>, String),
}

/// One line's inline formatting, as Slint markdown.
fn inline(text: &str, reveal: bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    emit(&parse(&chars), reveal)
}

fn parse(chars: &[char]) -> Vec<Node> {
    let mut nodes = Vec::new();
    let mut plain = String::new();
    let mut i = 0;
    let at = |i: usize, s: &str| s.chars().enumerate().all(|(k, c)| chars.get(i + k) == Some(&c));
    let flush = |plain: &mut String, nodes: &mut Vec<Node>| {
        if !plain.is_empty() {
            nodes.push(Node::Text(std::mem::take(plain)));
        }
    };
    while i < chars.len() {
        let c = chars[i];
        // `\*`: the character itself.
        if c == '\\' && chars.get(i + 1).is_some_and(|n| n.is_ascii_punctuation()) {
            plain.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '`' {
            let ticks = chars[i..].iter().take_while(|&&c| c == '`').count();
            let marker: String = "`".repeat(ticks);
            if let Some(end) = find(chars, i + ticks, &marker) {
                flush(&mut plain, &mut nodes);
                let code: String = chars[i + ticks..end].iter().collect();
                let code = if code.len() > 2 && code.starts_with(' ') && code.ends_with(' ') { code[1..code.len() - 1].to_string() } else { code };
                nodes.push(Node::Code(code));
                i = end + ticks;
                continue;
            }
            plain.extend(std::iter::repeat_n('`', ticks));
            i += ticks;
            continue;
        }
        // Delimited styles, longest marker first; `***` is bold and italic.
        let styles: [(&str, fn(Vec<Node>) -> Node); 7] = [
            ("||", Node::Spoiler),
            ("***", |n| Node::Bold(vec![Node::Italic(n)])),
            ("**", Node::Bold),
            ("__", Node::Underline),
            ("~~", Node::Strike),
            ("*", Node::Italic),
            ("_", Node::Italic),
        ];
        let mut matched = false;
        for (marker, make) in styles {
            if !at(i, marker) {
                continue;
            }
            let start = i + marker.chars().count();
            // An opening marker is followed by something that isn't a space; `_` only starts a word.
            let opens = chars.get(start).is_some_and(|c| !c.is_whitespace())
                && (marker != "_" || i == 0 || !chars[i - 1].is_alphanumeric())
                && (marker != "*" || !at(start, "*"));
            if !opens {
                continue;
            }
            if let Some(end) = closing(chars, start, marker) {
                flush(&mut plain, &mut nodes);
                nodes.push(make(parse(&chars[start..end])));
                i = end + marker.chars().count();
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        // [text](https://…)
        if c == '['
            && let Some(close) = find(chars, i + 1, "](")
            && let Some(end) = chars[close + 2..].iter().position(|&c| c == ')').map(|p| close + 2 + p)
        {
            let url: String = chars[close + 2..end].iter().collect();
            let url = url.trim().trim_start_matches('<').trim_end_matches('>').to_string();
            if (url.starts_with("https://") || url.starts_with("http://")) && !url.contains(char::is_whitespace) && close > i + 1 {
                flush(&mut plain, &mut nodes);
                nodes.push(Node::Link(parse(&chars[i + 1..close]), url));
                i = end + 1;
                continue;
            }
        }
        // <https://…> and bare addresses.
        let bracketed = c == '<' && (at(i + 1, "https://") || at(i + 1, "http://"));
        if bracketed || ((at(i, "https://") || at(i, "http://")) && (i == 0 || !chars[i - 1].is_alphanumeric())) {
            let from = i + usize::from(bracketed);
            let mut end = from;
            while end < chars.len() && !chars[end].is_whitespace() && !(bracketed && chars[end] == '>') {
                end += 1;
            }
            if !bracketed {
                // Punctuation at the end belongs to the sentence ("see https://example.com.").
                while end > from && matches!(chars[end - 1], '.' | ',' | ')' | '!' | '?' | ':' | ';' | '"' | '\'') {
                    end -= 1;
                }
            }
            let url: String = chars[from..end].iter().collect();
            flush(&mut plain, &mut nodes);
            nodes.push(Node::Link(vec![Node::Text(url.clone())], url));
            i = end + usize::from(bracketed && chars.get(end) == Some(&'>'));
            continue;
        }
        plain.push(c);
        i += 1;
    }
    flush(&mut plain, &mut nodes);
    nodes
}

/// Where `marker` occurs next from `from`.
fn find(chars: &[char], from: usize, marker: &str) -> Option<usize> {
    let m: Vec<char> = marker.chars().collect();
    (from..chars.len().saturating_sub(m.len() - 1)).find(|&j| chars[j..j + m.len()] == m[..])
}

/// The marker that closes a style opened before `from`: not right after a space, not escaped, not inside
/// inline code; for `*` and `_`, not part of a longer run (`**` closes bold, not italic).
fn closing(chars: &[char], from: usize, marker: &str) -> Option<usize> {
    let m: Vec<char> = marker.chars().collect();
    let mut j = from + 1;
    while j + m.len() <= chars.len() {
        if chars[j] == '\\' {
            j += 2;
            continue;
        }
        if chars[j] == '`'
            && let Some(end) = chars[j + 1..].iter().position(|&c| c == '`')
        {
            j += end + 2;
            continue;
        }
        if chars[j..j + m.len()] == m[..] && !chars[j - 1].is_whitespace() {
            let single = m.len() == 1;
            let longer = chars.get(j + m.len()) == Some(&m[0]);
            let underscore_word = marker == "_" && chars.get(j + 1).is_some_and(|c| c.is_alphanumeric());
            if !(single && longer) && !underscore_word {
                return Some(j);
            }
            if single && longer {
                // Skip the whole run: it belongs to another style.
                j += chars[j..].iter().take_while(|&&c| c == m[0]).count();
                continue;
            }
        }
        j += 1;
    }
    None
}

fn emit(nodes: &[Node], reveal: bool) -> String {
    let mut out = String::new();
    for node in nodes {
        match node {
            Node::Text(t) => out.push_str(&escape(&breakable(t))),
            Node::Code(c) => out.push_str(&code_span(&c.replace(char::is_whitespace, " "))),
            Node::Bold(n) => out.push_str(&wrap("**", &emit(n, reveal))),
            Node::Italic(n) => out.push_str(&wrap("*", &emit(n, reveal))),
            Node::Strike(n) => out.push_str(&wrap("~~", &emit(n, reveal))),
            Node::Underline(n) => out.push_str(&format!("<u>{}</u>", emit(n, reveal))),
            Node::Spoiler(n) if reveal => out.push_str(&format!("<font color=\"{MUTED}\">{}</font>", emit(n, reveal))),
            Node::Spoiler(n) => {
                let hidden = plain_len(n).clamp(3, 40);
                out.push_str(&format!("<font color=\"{MUTED}\">{}</font>", "█".repeat(hidden)));
            }
            Node::Link(text, url) => out.push_str(&format!("[{}]({})", emit(text, reveal), url.replace(' ', "%20").replace(')', "%29"))),
        }
    }
    out
}

fn plain_len(nodes: &[Node]) -> usize {
    nodes
        .iter()
        .map(|n| match n {
            Node::Text(t) | Node::Code(t) => t.chars().count(),
            Node::Bold(n) | Node::Italic(n) | Node::Underline(n) | Node::Strike(n) | Node::Spoiler(n) | Node::Link(n, _) => plain_len(n),
        })
        .sum()
}

/// `**` around text: spaces at its ends go outside, or the markers wouldn't count as markdown.
fn wrap(marker: &str, inner: &str) -> String {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return inner.to_string();
    }
    let lead = &inner[..inner.len() - inner.trim_start().len()];
    let tail = &inner[inner.trim_end().len()..];
    format!("{lead}{marker}{trimmed}{marker}{tail}")
}

/// Text as it is, whatever markdown would make of it.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii_punctuation() && !matches!(c, ',' | '.' | '\'' | '"' | '?' | ';' | ':' | '/' | '%' | '$' | '@' | '=' | '^') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Does the text use any formatting (for showing a preview while typing)?
pub fn has_formatting(text: &str) -> bool {
    to_slint(text, true) != escape_all_lines(text)
}

fn escape_all_lines(text: &str) -> String {
    text.replace('\u{e541}', "")
        .lines()
        .map(|l| {
            let t = escape(&breakable(l.trim_start_matches(' ')));
            let indented = l.starts_with(' ') && !l.trim().is_empty();
            if l.trim().is_empty() { "\u{a0}".to_string() } else if indented { format!("\u{a0}\u{a0}{t}") } else { t }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(text: &str) -> String {
        to_slint(text, false)
    }

    #[test]
    fn fluxer_inline_formatting() {
        assert_eq!(s("**bold** and *it* and _it_"), "**bold** and *it* and *it*");
        assert_eq!(s("__under__ ~~gone~~ ***both***"), "<u>under</u> ~~gone~~ ***both***");
        assert_eq!(s("__*mixed* line__"), "<u>*mixed* line</u>");
        assert_eq!(s("`a *b*` c"), "`a *b*` c");
        assert_eq!(s("``has ` tick``"), "``has ` tick``");
        assert_eq!(s(r"\*not italic\*"), r"\*not italic\*");
        assert_eq!(s("snake_case_name stays"), r"snake\_case\_name stays");
        assert_eq!(s("2 * 3 * 4"), r"2 \* 3 \* 4", "a star between spaces is a star");
        assert_eq!(s("** not bold**"), r"\*\* not bold\*\*");
        assert_eq!(s("unclosed **bold"), r"unclosed \*\*bold");
    }

    #[test]
    fn spoilers_hide_until_revealed() {
        let hidden = s("the end: ||he wins||");
        assert!(hidden.contains("███████") && !hidden.contains("wins"), "{hidden}");
        assert!(to_slint("the end: ||he wins||", true).contains(">he wins</font>"));
    }

    #[test]
    fn links() {
        assert_eq!(s("[site](https://example.com/a_b)"), "[site](https://example.com/a_b)");
        assert_eq!(s("see https://example.com/x."), r"see [https://example.com/x](https://example.com/x).");
        assert_eq!(s("<https://example.com>"), "[https://example.com](https://example.com)");
        assert_eq!(s("[bad](javascript:alert)"), r"\[bad\]\(javascript:alert\)");
    }

    #[test]
    fn block_formatting() {
        assert_eq!(s("# Title"), "**Title**");
        assert_eq!(s("-# small print"), "<font color=\"#8c8c8c\">small print</font>");
        assert_eq!(s("> quoted *it*"), "<font color=\"#8c8c8c\">▎</font> quoted *it*");
        assert_eq!(s(">>> one\ntwo"), "<font color=\"#8c8c8c\">▎</font> one\n<font color=\"#8c8c8c\">▎</font> two");
        assert_eq!(s("- a\n  - b\n1. c"), "- a\n  - b\n1. c");
        assert_eq!(s("```rust\nfn main() {\n    go();\n}\n```\nafter"), "`fn main() {`\n`\u{a0}\u{a0}\u{a0}\u{a0}go();`\n`}`\nafter");
        assert_eq!(s("a\n\nb"), "a\n\u{a0}\nb");
        assert_eq!(s("text\n---"), "text\n<font color=\"#8c8c8c\">────────────</font>");
        assert_eq!(s("| a | b |\n|---|:-:|\n| 1 | **2** |"), "**a** <font color=\"#8c8c8c\">│</font> **b**\n1 <font color=\"#8c8c8c\">│</font> **2**");
    }

    /// Whatever is typed, Slint accepts the result (or the message would show as plain text).
    #[test]
    fn slint_reads_everything() {
        for text in [
            "**bold** *it* __u__ ~~s~~ ||sp|| `c` [l](https://x.y) https://a.b",
            "# h\n## h2\n-# sub\n> q\n>>> rest\nmore",
            "- a\n* b\n+ c\n1. d\n  - e",
            "```\ncode `with` ticks\n```",
            "<b>html</b> & <u>not ours</u> {} \u{e541} [x](y) ![img](https://i) 1) a",
            "a * b ** c *** d _ e __ f ~~ g || h ` i",
            "| t | a |\n|---|:-:|\n| 1 | 2 |",
            "***", "> ", ">", "", "    indented code?", "#hashtag", "1.5 million", "- ", "\\",
        ] {
            for reveal in [false, true] {
                let md = to_slint(text, reveal);
                assert!(slint_accepts(&md), "{text:?} became {md:?}");
            }
        }
    }

    /// The block kinds Slint's parser refuses (see i-slint-common's styled_text.rs).
    fn slint_accepts(md: &str) -> bool {
        use pulldown_cmark::{Event, Options, Parser, Tag};
        Parser::new_ext(md, Options::ENABLE_STRIKETHROUGH).all(|e| match e {
            Event::Start(Tag::Heading { .. } | Tag::BlockQuote(_) | Tag::CodeBlock(_) | Tag::HtmlBlock | Tag::Image { .. } | Tag::Table(_)) => false,
            Event::Html(_) | Event::Rule => false,
            Event::InlineHtml(h) => matches!(&*h, "<u>" | "</u>" | "</font>") || h.starts_with("<font color="),
            _ => true,
        })
    }

    #[test]
    fn plain_text_has_no_formatting() {
        assert!(!has_formatting("just words, and a question?"));
        assert!(has_formatting("this is **bold**"));
        assert!(has_formatting("> quote"));
    }
}
