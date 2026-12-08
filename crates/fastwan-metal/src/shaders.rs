//! MSL shader sources: one Metal library per pipeline key.
//!
//! Why one library per key: MSL compiles a library source as a single
//! translation unit, so every top-level name in it must be unique. The
//! WGSL originals give each file its own `struct P` and helpers
//! (`load_w`, `unpack_half`, ...), and the linear/conv kernels come in
//! several weight variants of the same file — concatenating all of them
//! into one library redefined `P` fifteen times and the helpers with it
//! (NoMac check, Dec 8 2026: 261 errors, `check` never ran). Each
//! pipeline key therefore gets its own library: the shared helpers plus
//! exactly one kernel body, with `FN` renamed to the key.
//!
//! A second, independent trap: `half` is a reserved type name in MSL, so
//! it cannot be a struct member or a local variable (the compiler reads
//! `r * half` as a function-style cast). The `P` fields that held the
//! 16-bit K/V flag are `half_kv` and the `head_dim / 2` locals are
//! `half_d`; [`check_source`] forbids the bare word `half` in any shader
//! source so a reintroduction fails the Linux test instead of a Mac run.
//!
//! This module is compiled on macOS (used by `imp.rs`) and under
//! `cfg(test)` everywhere, so the source assembly and the checks run on
//! Linux too (`cargo test -p fastwan-metal`).

const COMMON: &str = include_str!("shaders/common.metal");
const LINEAR: &str = include_str!("shaders/linear.metal");
const CONV: &str = include_str!("shaders/conv.metal");
const ATTENTION: &str = include_str!("shaders/attention.metal");
const FLASH: &str = include_str!("shaders/flash.metal");
const NORM: &str = include_str!("shaders/norm.metal");
const HEADS: &str = include_str!("shaders/head_split.metal");
const ELEM: &str = include_str!("shaders/elementwise.metal");
const KV: &str = include_str!("shaders/kv.metal");
const PACK: &str = include_str!("shaders/pack.metal");
const UNPACK: &str = include_str!("shaders/unpack.metal");
const MEMORY: &str = include_str!("shaders/memory.metal");
const VSA_POOL: &str = include_str!("shaders/vsa_pool.metal");
const VSA_COARSE: &str = include_str!("shaders/vsa_coarse.metal");

/// Every compute pipeline key, in the order its library is compiled.
pub(crate) const KEYS: &[&str] = &[
    "linear_f32",
    "linear_f16",
    "linear_q8",
    "linear_q4",
    "conv_f32",
    "conv_f16",
    "elementwise",
    "norm",
    "head_split",
    "attention",
    "flash",
    "kv_store",
    "pack",
    "unpack",
    "memory",
    "vsa_pool",
    "vsa_coarse",
];

/// A GEMM shader reading f32 weights.
fn weight_src(src: &str, f16: bool) -> String {
    if f16 {
        src.replace("{W_TYPE}", "uint").replace(
            "{W_LOAD}",
            "half2 hh = as_type<half2>(w[i >> 1u]); return (i & 1u) == 0u ? float(hh.x) : float(hh.y);",
        )
    } else {
        src.replace("{W_TYPE}", "float")
            .replace("{W_LOAD}", "return w[i];")
    }
}

/// A GEMM shader reading int8 codes packed 4 per word, sign-extended and
/// scaled per group (`p.grp` columns per scale, binding 5).
fn q8_src(src: &str) -> String {
    src.replace("{W_TYPE}", "uint").replace(
        "{W_LOAD}",
        "uint b = (w[i >> 2u] >> ((i & 3u) * 8u)) << 24u; return float(as_type<int>(b) >> 24) * wscale[i / p.grp];",
    )
}

/// The 4-bit twin: 8 codes per word, `(q - zero) * scale` per group with
/// (scale, zero) pairs at binding 5.
fn q4_src(src: &str) -> String {
    src.replace("{W_TYPE}", "uint").replace(
        "{W_LOAD}",
        "uint c = (w[i >> 3u] >> ((i & 7u) * 4u)) & 15u; uint g = i / p.grp; return (float(c) - wscale[2u * g + 1u]) * wscale[2u * g];",
    )
}

/// The library source for one pipeline key: the shared helpers plus
/// exactly one kernel body, its entry point named after the key.
/// Returns `None` for an unknown key.
pub(crate) fn key_source(key: &str) -> Option<String> {
    let body = match key {
        "linear_f32" => weight_src(LINEAR, false),
        "linear_f16" => weight_src(LINEAR, true),
        "linear_q8" => q8_src(LINEAR),
        "linear_q4" => q4_src(LINEAR),
        "conv_f32" => weight_src(CONV, false),
        "conv_f16" => weight_src(CONV, true),
        "elementwise" => ELEM.to_string(),
        "norm" => NORM.to_string(),
        "head_split" => HEADS.to_string(),
        "attention" => ATTENTION.to_string(),
        "flash" => FLASH.to_string(),
        "kv_store" => KV.to_string(),
        "pack" => PACK.to_string(),
        "unpack" => UNPACK.to_string(),
        "memory" => MEMORY.to_string(),
        "vsa_pool" => VSA_POOL.to_string(),
        "vsa_coarse" => VSA_COARSE.to_string(),
        _ => return None,
    };
    Some(format!(
        "{COMMON}\n{}",
        body.replace("kernel void FN(", &format!("kernel void {key}("))
    ))
}

/// Problems that would make an MSL library source fail to compile as a
/// single translation unit: duplicate top-level type/function names, a
/// missing or duplicated kernel entry point, or the bare word `half`
/// used as an identifier (`half` is a reserved type name in MSL).
/// Empty means the source is clean by these rules — a best-effort
/// static guard, not a Metal compiler; the Mac run is the real check.
#[cfg(test)]
pub(crate) fn check_source(key: &str, src: &str) -> Vec<String> {
    let mut problems = Vec::new();
    // Strip `//` comments (these sources use no `/* */` comments) so
    // words in comments cannot trip the checks.
    let stripped: String = src
        .lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let mut types: Vec<(&str, usize)> = Vec::new();
    let mut fns: Vec<(&str, usize)> = Vec::new();
    let mut kernels = 0;
    for (lineno, line) in stripped.lines().enumerate() {
        // Top-level definitions are at column 0 in these files; anything
        // indented is inside a function body.
        if line.starts_with(|c: char| c.is_whitespace()) || line.is_empty() {
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("struct ")
            .or_else(|| line.strip_prefix("enum "))
        {
            let name = rest
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .next()
                .unwrap_or("");
            if !name.is_empty() {
                if let Some(e) = types.iter_mut().find(|(n, _)| *n == name) {
                    e.1 += 1;
                } else {
                    types.push((name, 1));
                }
            }
        }
        if let Some(name) = fn_name(line) {
            if name == key {
                kernels += 1;
            } else if let Some(e) = fns.iter_mut().find(|(n, _)| *n == name) {
                e.1 += 1;
            } else {
                fns.push((name, 1));
            }
        }
        // The bare word `half` as an identifier: `half2` and
        // `unpack_half` are different tokens and are fine.
        for tok in line.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
            if tok == "half" {
                problems.push(format!(
                    "line {}: bare word 'half' is a reserved type name in MSL",
                    lineno + 1
                ));
                break;
            }
        }
    }
    for (name, n) in types {
        if n > 1 {
            problems.push(format!("redefined type '{name}' ({n} definitions)"));
        }
    }
    for (name, n) in fns {
        if n > 1 {
            problems.push(format!("redefined function '{name}' ({n} definitions)"));
        }
    }
    if kernels == 0 {
        problems.push(format!("no kernel entry point 'kernel void {key}('"));
    } else if kernels > 1 {
        problems.push(format!("{kernels} kernel entry points named '{key}'"));
    }
    problems
}

/// The defined function name on a column-0 line, if it is one:
/// `kernel void name(` or `<ret> name(`. `None` for anything else
/// (declarations, calls and assignments have no `(` after a bare name).
#[cfg(test)]
fn fn_name(line: &str) -> Option<&str> {
    let line = line.strip_prefix("kernel ").unwrap_or(line);
    let mut parts = line.splitn(2, ' ');
    let ret = parts.next()?;
    if !matches!(ret, "float" | "uint" | "int" | "void" | "bool") {
        return None;
    }
    let rest = parts.next()?;
    let name = rest.split('(').next()?.trim();
    if name.is_empty()
        || !name.chars().all(|c| c.is_alphanumeric() || c == '_')
        || name == "if"
        || name == "for"
        || name == "while"
        || name == "switch"
        || name == "return"
    {
        return None;
    }
    Some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_key_source_is_clean() {
        for key in KEYS {
            let src = key_source(key).unwrap_or_else(|| panic!("no source for {key}"));
            let problems = check_source(key, &src);
            assert!(problems.is_empty(), "key {key}: {}", problems.join("; "));
        }
    }

    #[test]
    fn keys_are_distinct() {
        let mut seen = std::collections::HashSet::new();
        for key in KEYS {
            assert!(seen.insert(*key), "duplicate key {key}");
            assert!(key_source(key).is_some(), "no source for {key}");
        }
        assert!(key_source("no_such_kernel").is_none());
    }

    #[test]
    fn checker_catches_duplicate_types_and_helpers() {
        let src = "struct P { uint a; };\nstruct P { uint b; };\n\
             float load_w() { return 0.0; }\nfloat load_w() { return 1.0; }\n\
             kernel void k(constant P& p [[buffer(0)]]) {}\n";
        let problems = check_source("k", src);
        assert!(
            problems.iter().any(|p| p.contains("redefined type 'P'")),
            "missed duplicate P: {problems:?}"
        );
        assert!(
            problems
                .iter()
                .any(|p| p.contains("redefined function 'load_w'")),
            "missed duplicate load_w: {problems:?}"
        );
    }

    #[test]
    fn checker_catches_bare_half() {
        let src = "struct P { uint half_kv; };\nuint half = 1u;\n\
             kernel void k(constant P& p [[buffer(0)]]) {}\n";
        let problems = check_source("k", src);
        assert!(
            problems.iter().any(|p| p.contains("bare word 'half'")),
            "missed bare half: {problems:?}"
        );
    }

    #[test]
    fn checker_catches_the_shipped_concatenation() {
        // The pre-fix assembler concatenated every body into one source.
        // Rebuild that concatenation and prove the guard flags it: it
        // must report the redefined `P` that broke the Dec 8 NoMac run.
        let mut src = String::from(COMMON);
        for body in [
            LINEAR, CONV, ATTENTION, FLASH, NORM, HEADS, ELEM, KV, PACK, UNPACK, MEMORY, VSA_POOL,
            VSA_COARSE,
        ] {
            src.push_str(body);
        }
        let problems = check_source("all", &src);
        assert!(
            problems.iter().any(|p| p.contains("redefined type 'P'")),
            "concatenation not flagged: {problems:?}"
        );
        assert!(
            problems
                .iter()
                .any(|p| p.contains("redefined function 'load_w'")),
            "concatenation load_w not flagged: {problems:?}"
        );
    }
}
