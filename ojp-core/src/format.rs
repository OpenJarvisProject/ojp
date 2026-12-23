//! Make model output readable in a plain chat bubble.
//!
//! Models write math as LaTeX (`\( 2 \times 3 = 6 \)`, `\frac{1}{2}`,
//! `x^2`). The UI renders markdown but has no math engine, so this turns
//! the common LaTeX into Unicode text instead: `2 × 3 = 6`, `1/2`, `x²`.
//! Anything it doesn't recognise is left as written, minus the delimiters.

/// Convert LaTeX math (inline `\( \)`, `$ $`, display `\[ \]`, `$$ $$`)
/// to Unicode; text outside math is returned unchanged.
pub fn latex_to_unicode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let next = [("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")]
            .iter()
            .filter_map(|&(open, close)| rest.find(open).map(|i| (i, open, close)))
            .min_by_key(|&(i, open, _)| (i, usize::MAX - open.len()));
        let Some((start, open, close)) = next else {
            out.push_str(rest);
            break;
        };
        let body_start = start + open.len();
        let Some(len) = rest[body_start..].find(close) else {
            out.push_str(rest);
            break;
        };
        let body = &rest[body_start..body_start + len];
        // A lone "$" followed by a digit and a space is usually money
        // ("costs $5 and $7"), not math.
        let looks_like_money = open == "$" && (body.starts_with(' ') || body.ends_with(' '));
        out.push_str(&rest[..start]);
        if looks_like_money {
            out.push_str(&rest[start..body_start + len]);
            rest = &rest[body_start + len..];
            continue;
        }
        out.push_str(&convert_math(body));
        rest = &rest[body_start + len + close.len()..];
    }
    out
}

const SYMBOLS: &[(&str, &str)] = &[
    ("times", "×"), ("div", "÷"), ("cdot", "·"), ("pm", "±"), ("mp", "∓"),
    ("leq", "≤"), ("le", "≤"), ("geq", "≥"), ("ge", "≥"), ("neq", "≠"), ("ne", "≠"),
    ("approx", "≈"), ("equiv", "≡"), ("infty", "∞"), ("degree", "°"), ("circ", "°"),
    ("rightarrow", "→"), ("to", "→"), ("leftarrow", "←"), ("Rightarrow", "⇒"),
    ("implies", "⇒"), ("sum", "∑"), ("prod", "∏"), ("int", "∫"), ("partial", "∂"),
    ("in", "∈"), ("notin", "∉"), ("subset", "⊂"), ("cup", "∪"), ("cap", "∩"),
    ("forall", "∀"), ("exists", "∃"), ("emptyset", "∅"), ("angle", "∠"),
    ("alpha", "α"), ("beta", "β"), ("gamma", "γ"), ("delta", "δ"), ("epsilon", "ε"),
    ("theta", "θ"), ("lambda", "λ"), ("mu", "μ"), ("pi", "π"), ("rho", "ρ"),
    ("sigma", "σ"), ("tau", "τ"), ("phi", "φ"), ("omega", "ω"), ("Delta", "Δ"),
    ("Sigma", "Σ"), ("Omega", "Ω"), ("Pi", "Π"), ("ldots", "…"), ("dots", "…"),
    ("cdots", "⋯"), ("%", "%"), ("$", "$"), ("{", "{"), ("}", "}"), ("_", "_"),
    ("&", "&"), (",", " "), (";", " "), (":", " "), ("!", ""), ("quad", "  "), ("qquad", "    "),
    ("left", ""), ("right", ""), ("displaystyle", ""), ("\\", "\n"),
];
const SUPERSCRIPT: &[(char, char)] = &[
    ('0', '⁰'), ('1', '¹'), ('2', '²'), ('3', '³'), ('4', '⁴'), ('5', '⁵'), ('6', '⁶'),
    ('7', '⁷'), ('8', '⁸'), ('9', '⁹'), ('+', '⁺'), ('-', '⁻'), ('=', '⁼'), ('(', '⁽'),
    (')', '⁾'), ('n', 'ⁿ'), ('i', 'ⁱ'),
];
const SUBSCRIPT: &[(char, char)] = &[
    ('0', '₀'), ('1', '₁'), ('2', '₂'), ('3', '₃'), ('4', '₄'), ('5', '₅'), ('6', '₆'),
    ('7', '₇'), ('8', '₈'), ('9', '₉'), ('+', '₊'), ('-', '₋'), ('=', '₌'), ('(', '₍'), (')', '₎'),
];

/// Convert one math expression (delimiters already removed).
fn convert_math(math: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = math.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                let name: String = if chars.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic()) {
                    chars[i + 1..].iter().take_while(|c| c.is_ascii_alphabetic()).collect()
                } else {
                    chars.get(i + 1).map(|c| c.to_string()).unwrap_or_default()
                };
                i += 1 + name.chars().count();
                match name.as_str() {
                    "frac" | "dfrac" | "tfrac" => {
                        let (num, next) = group(&chars, i);
                        let (den, next) = group(&chars, next);
                        i = next;
                        out.push_str(&format!("{}/{}", wrap(&convert_math(&num)), wrap(&convert_math(&den))));
                    }
                    "sqrt" => {
                        let (arg, next) = group(&chars, i);
                        i = next;
                        out.push_str(&format!("√{}", wrap(&convert_math(&arg))));
                    }
                    "text" | "textbf" | "mathrm" | "mathbf" | "operatorname" | "boxed" | "mbox" => {
                        let (arg, next) = group(&chars, i);
                        i = next;
                        out.push_str(&convert_math(&arg));
                    }
                    _ => match SYMBOLS.iter().find(|(n, _)| *n == name) {
                        Some((_, symbol)) => out.push_str(symbol),
                        None => out.push_str(&name),
                    },
                }
            }
            c @ ('^' | '_') => {
                let (arg, next) = group(&chars, i + 1);
                i = next;
                let arg = convert_math(&arg);
                let table = if c == '^' { SUPERSCRIPT } else { SUBSCRIPT };
                let mapped: Option<String> =
                    arg.chars().map(|ch| table.iter().find(|(from, _)| *from == ch).map(|(_, to)| *to)).collect();
                match mapped {
                    Some(mapped) => out.push_str(&mapped),
                    None => out.push_str(&format!("{c}({arg})")),
                }
            }
            '{' | '}' => i += 1,
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out.trim().to_string()
}

/// Read a `{...}` group (or a single character) starting at `i`.
fn group(chars: &[char], mut i: usize) -> (String, usize) {
    while chars.get(i) == Some(&' ') {
        i += 1;
    }
    match chars.get(i) {
        Some('{') => {
            let mut depth = 0;
            let start = i + 1;
            while i < chars.len() {
                match chars[i] {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return (chars[start..i].iter().collect(), i + 1);
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            (chars[start..].iter().collect(), chars.len())
        }
        Some(&c) => (c.to_string(), i + 1),
        None => (String::new(), i),
    }
}

/// Parenthesize multi-term operands of a fraction or root.
fn wrap(s: &str) -> String {
    if s.chars().all(|c| c.is_alphanumeric() || c == '.') { s.to_string() } else { format!("({s})") }
}

/// The display widget draws only bold, italic, strikethrough, inline code, lists and links, and refuses a
/// whole message that contains anything else (a quote, heading, code block, rule or image), showing the raw
/// markdown instead. Rewrite those few constructs into ones it can draw: quotes get a bar, headings turn
/// bold, code lines become inline code, rules become a line, images become their description.
pub fn simplify_markdown(text: &str) -> String {
    fn code_span(line: &str) -> String {
        if line.contains('`') { format!("`` {line} ``") } else { format!("`{line}`") }
    }
    fn strip_images(line: &str) -> String {
        let mut out = String::new();
        let mut rest = line;
        while let Some(at) = rest.find("![") {
            out.push_str(&rest[..at]);
            let tail = &rest[at + 2..];
            match (tail.find("]("), tail.find(']')) {
                (Some(close), Some(first)) if close == first => {
                    let alt = &tail[..close];
                    match tail[close + 2..].find(')') {
                        Some(end) => {
                            out.push_str(alt);
                            rest = &tail[close + 2 + end + 1..];
                        }
                        None => {
                            out.push_str("![");
                            rest = tail;
                        }
                    }
                }
                _ => {
                    out.push_str("![");
                    rest = tail;
                }
            }
        }
        out.push_str(rest);
        out
    }
    let mut out: Vec<String> = Vec::new();
    let mut in_code = false;
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            out.push(if line.trim().is_empty() { String::new() } else { code_span(line) });
            continue;
        }
        let bare = t.trim_end();
        if bare.len() >= 3 && ["-", "*", "_"].iter().any(|c| bare.chars().all(|x| x.to_string() == *c || x == ' ') && bare.matches(c).count() >= 3) {
            out.push("────────".into());
            continue;
        }
        let hashes = t.chars().take_while(|&c| c == '#').count();
        if (1..=6).contains(&hashes) && t[hashes..].starts_with(' ') {
            let title = t[hashes..].trim().trim_end_matches('#').trim();
            out.push(if title.is_empty() { String::new() } else { format!("**{title}**") });
            continue;
        }
        if t.starts_with('>') {
            let mut rest = t;
            let mut depth = 0;
            while let Some(r) = rest.strip_prefix('>') {
                rest = r.trim_start_matches(' ');
                depth += 1;
            }
            out.push(format!("{}▎ {rest}", "▎".repeat(depth - 1)));
            continue;
        }
        let mut line = strip_images(line);
        if !line.contains('`') && line.contains('<') {
            line = line.replace('<', "\\<");
        }
        out.push(line);
    }
    // A blank line between list items makes a "loose" list, which the widget
    // draws with each number on a line of its own and the text below it.
    // Drop those blank lines so the list is drawn tight.
    fn is_item(line: &str) -> bool {
        let t = line.trim_start();
        if ["- ", "* ", "+ "].iter().any(|m| t.starts_with(m)) {
            return true;
        }
        let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
        (1..=9).contains(&digits) && (t[digits..].starts_with(". ") || t[digits..].starts_with(") "))
    }
    let mut tight: Vec<String> = Vec::with_capacity(out.len());
    for (i, line) in out.iter().enumerate() {
        if line.trim().is_empty() && tight.last().is_some_and(|l| is_item(l)) {
            if out[i + 1..].iter().find(|l| !l.trim().is_empty()).is_some_and(|l| is_item(l)) {
                continue;
            }
        }
        tight.push(line.clone());
    }
    tight.join("\n")
}

/// Zero-width spaces inside very long words (a command, an address, a file name), so the text can wrap
/// there: the display widget never draws text narrower than its longest word, and one long word made a
/// whole reply wider than the window. Only for showing; copies of the text are taken from the original.
/// Link targets in markdown (`](...)`) are left whole. Running it again changes nothing.
pub fn breakable(text: &str) -> String {
    const ZWSP: char = '\u{200b}';
    const LONG: usize = 24;
    const EVERY: usize = 16;
    let text = text.replace(ZWSP, "");
    let mut out = String::with_capacity(text.len() + 16);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        // A markdown link target goes through untouched.
        if chars[i] == ']' && chars.get(i + 1) == Some(&'(') {
            let end = chars[i..].iter().position(|&c| c == ')').map_or(chars.len(), |p| i + p + 1);
            out.extend(&chars[i..end]);
            i = end;
            continue;
        }
        if chars[i].is_whitespace() {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && !chars[i].is_whitespace() && !(chars[i] == ']' && chars.get(i + 1) == Some(&'(')) {
            i += 1;
        }
        let word = &chars[start..i];
        if word.len() < LONG {
            out.extend(word);
            continue;
        }
        let mut since = 0;
        for (n, &c) in word.iter().enumerate() {
            out.push(c);
            since += 1;
            let last = n + 1 == word.len();
            if !last && (matches!(c, '/' | '=' | ',' | '.' | ':' | '&' | '?' | ';' | '|' | '-') || since >= EVERY) && word[n + 1] != '`' {
                out.push(ZWSP);
                since = 0;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{breakable, simplify_markdown};

    #[test]
    fn long_words_can_wrap() {
        let z = '\u{200b}';
        assert_eq!(breakable("short words stay as they are"), "short words stay as they are");
        let long = "https://example.com/a/very/long/address/that/does/not/break";
        let shown = breakable(long);
        assert!(shown.contains(z) && shown.replace(z, "") == long, "{shown}");
        assert!(shown.split(z).all(|piece| piece.chars().count() <= 16), "{shown}");
        assert_eq!(breakable(&shown), shown);
        let link = "[the page](https://example.com/a/very/long/address/that/does/not/break)";
        assert_eq!(breakable(link), link);
        assert_eq!(breakable("`ffprobe -show_entries=format,stream`"), "`ffprobe -\u{200b}show_entries=\u{200b}format,\u{200b}stream`");
    }

    #[test]
    fn list_items_apart_are_drawn_together() {
        let text = "Here:\n\n1. `get_time`: worked.\n\n2. **calc**: worked.\n\n- a\n\n- b\n\nDone.";
        assert_eq!(simplify_markdown(text), "Here:\n\n1. `get_time`: worked.\n2. **calc**: worked.\n- a\n- b\n\nDone.");
    }

    #[test]
    fn markdown_the_display_widget_refuses_is_rewritten() {
        assert_eq!(simplify_markdown("> **🔥** *text*"), "▎ **🔥** *text*");
        assert_eq!(simplify_markdown(">> deep"), "▎▎ deep");
        assert_eq!(simplify_markdown("## Plan\n- one"), "**Plan**\n- one");
        assert_eq!(simplify_markdown("a\n\n---\n\nb"), "a\n\n────────\n\nb");
        assert_eq!(simplify_markdown("```rust\nlet x = 1;\n\nfoo()\n```"), "`let x = 1;`\n\n`foo()`");
        assert_eq!(simplify_markdown("see ![a cat](http://x/y.png) here"), "see a cat here");
        assert_eq!(simplify_markdown("plain *text* stays"), "plain *text* stays");
        assert_eq!(simplify_markdown("use <b>tags</b>"), "use \\<b>tags\\</b>");
        assert_eq!(simplify_markdown("a `<b>` code"), "a `<b>` code");
    }

    use super::latex_to_unicode as f;

    #[test]
    fn inline_and_display_math() {
        assert_eq!(f(r"So \( 12 \times 13 = 156 \)."), "So 12 × 13 = 156.");
        assert_eq!(f(r"\[ x^2 + y_1 \leq 10 \]"), "x² + y₁ ≤ 10");
        assert_eq!(f(r"$$\frac{1}{2} + \frac{a+b}{c}$$"), "1/2 + (a+b)/c");
        assert_eq!(f(r"$\sqrt{16} = 4$"), "√16 = 4");
        assert_eq!(f(r"\( \text{Area} = \pi r^2 \)"), "Area = π r²");
        assert_eq!(f(r"\( 25\% \) of \( 240 \) is \( \boxed{60} \)"), "25% of 240 is 60");
    }

    #[test]
    fn leaves_plain_text_and_money_alone() {
        assert_eq!(f("No math here."), "No math here.");
        assert_eq!(f("It costs $5 and $7 total."), "It costs $5 and $7 total.");
        assert_eq!(f(r"Unclosed \( math"), r"Unclosed \( math");
    }

    #[test]
    fn unknown_superscript_falls_back() {
        assert_eq!(f(r"$e^{x+y}$"), "e^(x+y)");
    }
}
