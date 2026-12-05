#!/usr/bin/env bash
# Stamp the release version into the working tree before a release build.
#
#   scripts/release/stamp-version.sh 1.2.3
#
# semantic-release decides the version from commits and never pushes a commit
# back to main, so Cargo.toml in git stays at its checked-in value and each
# release build stamps its own copy (CI throws the checkout away afterwards).
# Cargo.lock is stamped the same way so `cargo build --locked` still holds,
# and the binary's `--version` is the tag.
set -euo pipefail
v="${1:?usage: stamp-version.sh MAJOR.MINOR.PATCH}"
[[ "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "not a plain MAJOR.MINOR.PATCH version: $v" >&2; exit 2; }
cd "$(dirname "$0")/../.."

# The first top-level `version = "…"` line of the manifest.
perl -0pi -e 's/^(version = ")[^"]*(")/${1}'"$v"'$2/m' crates/fastwan-cli/Cargo.toml
grep -q "^version = \"$v\"" crates/fastwan-cli/Cargo.toml || { echo "crates/fastwan-cli/Cargo.toml: version not stamped" >&2; exit 1; }

perl -0pi -e 's/(\nname = "fastwan-cli"\nversion = ")[^"]*(")/${1}'"$v"'$2/' Cargo.lock
perl -0ne 'exit(!/\nname = "fastwan-cli"\nversion = "'"$v"'"/)' Cargo.lock || { echo "Cargo.lock: fastwan-cli not stamped" >&2; exit 1; }
echo "stamped $v"
