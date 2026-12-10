# Contributing

## Build and test

```sh
cargo build --workspace
cargo test --workspace
```

Every commit must pass the same checks as CI:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check
cargo +1.87 check --workspace --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
```

Tests that need a GGUF file build one with `hotset-synth` instead of checking in
binaries. Keep test names as statements of behavior, for example
`min_never_loses_to_lru_on_random_traces`.

## Fuzzing

Parsers have a libFuzzer target under `fuzz/`; it needs a nightly toolchain and
`cargo install cargo-fuzz`:

```sh
cargo run -p hotset-synth --example fuzz_seeds -- fuzz/corpus/gguf
cargo run -p hotset-pack --example fuzz_seeds -- fuzz/corpus/pack
cd fuzz && cargo +nightly fuzz run gguf -- -max_total_time=300
```

On Windows the MSVC AddressSanitizer runtime must be on `PATH`, from
`VC/Tools/MSVC/<version>/bin/Hostx64/x64` of the Visual Studio installation.

## Documentation

The documentation site is an [mdBook](https://rust-lang.github.io/mdBook/)
in `book/`, published to GitHub Pages on every push to `main` that touches
it. Build and preview it with mdBook 0.5.4:

```sh
cargo install mdbook --version 0.5.4 --locked
mdbook serve book --open
```

Update the book together with the behavior it describes. The command-line
reference in `book/src/reference/cli.md` is the `--help` output of each
command.

## Commits

One logical change per commit; each commit builds and passes the tests.

The summary line is `area: imperative summary`, lower case, at most 72
characters, no trailing period:

```
model: derive tensor size from offset gap for unknown types
```

Areas: `model`, `trace`, `hw`, `sim`, `plan`, `pack`, `runtime`, `capture`,
`capi`, `python`, `cli`, `docs`, `ci`, `build`, `test`.

Add a body, wrapped at 72 columns, when the reason for the change is not obvious
from the summary. A new dependency is always explained in the body: what it
replaces and what it pulls in.

## Dependencies

The dependency list is kept short on purpose. `cargo deny` checks licenses,
advisories, sources and duplicate versions.

## Measurements

Performance claims need a `criterion` benchmark or a reproducible command, the
hardware, the model and the hotset version. Numbers without that are not merged.

## Releases

1. Set the new version in `[workspace.package]` of `Cargo.toml`, in the
   `version` of every `hotset-*` dependency under `crates/` and `cli/`, and
   in `bindings/python/Cargo.toml`, then run `cargo check` to update the
   lock files.
2. Move the `Unreleased` entries of `CHANGELOG.md` under the new version.
3. Commit, then tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`.

The `release` workflow checks that the tag matches both versions, publishes
the crates to crates.io and the wheels and sdist to PyPI, and creates a
GitHub release from the changelog section. crates.io limits how many new
crates can be published in a short time; if the `crates` job stops with
status 429, rerun it after the time the error names. Versions already
published are skipped.
