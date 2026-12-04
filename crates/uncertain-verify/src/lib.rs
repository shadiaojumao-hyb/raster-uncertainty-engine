//! Integration-test and benchmark harness for the whole workspace.
//!
//! This crate intentionally contains no runtime code: it exists so that the
//! workspace root can stay a pure virtual manifest while `cargo test
//! --workspace --release` still discovers the cross-crate acceptance suites in
//! `tests/` and the Criterion benches in `benches/`.

#![forbid(unsafe_code)]
