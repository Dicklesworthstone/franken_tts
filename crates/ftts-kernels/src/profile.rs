//! Build-profile and foreign-symbol linkage introspection for `ftts-kernels`.
//!
//! This module exists so callers and audit harnesses inspect what math code and foreign OS/native
//! symbols are *actually* compiled into a target build before claiming a native profile. In
//! particular:
//!
//! - The `libm` crate (`libm::erff` / `libm::erf`) is **pure Rust** math compiled into the crate,
//!   not dynamic linkage against a platform C `libm.so`.
//! - Enabling the Cargo feature `accelerate-sgemm` on Linux does **not** link Apple's
//!   `Accelerate.framework`; [`KernelBuildProfile::inspect`] reports
//!   `external_native_math_linked = false` on non-Apple targets instead of claiming an external
//!   BLAS profile that is absent.
//! - Building with `--no-default-features` removes `libc` from the dependency graph entirely and
//!   yields [`NativeProfileClaim::PortablePureRust`] with zero declared foreign symbols.

use crate::int8::Int8Tier;
use crate::packed_gemm::F32GemmLevel;
use std::fmt::Write as _;

/// How a math subsystem is implemented in the current target build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathImplementation {
    /// Pure portable Rust (including the pure-Rust `libm` crate for `erf`/`erff`).
    PureRust,
    /// Pure Rust containing runtime-dispatched target ISA SIMD micro-kernels, with zero foreign
    /// library linkage.
    PureRustWithIsaIntrinsics,
    /// Standard Rust `f32`/`f64` math methods (`exp`, `sin`, `cos`, `powf`, `tanh`, `mul_add`,
    /// rounding) lowered by `rustc` to target instructions or target C `libm` symbols (distinct
    /// from both pure-Rust `libm` crate functions and external BLAS/Accelerate linkage).
    RustStdTargetLibm,
    /// Calls into an external platform native library (e.g., Apple `Accelerate.framework`).
    ExternalNativeLibrary,
}

impl MathImplementation {
    /// Stable machine-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PureRust => "pure-rust",
            Self::PureRustWithIsaIntrinsics => "pure-rust-isa-intrinsics",
            Self::RustStdTargetLibm => "rust-std-target-libm",
            Self::ExternalNativeLibrary => "external-native-library",
        }
    }
}

/// Honest classification of the crate's compiled native/host linkage posture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeProfileClaim {
    /// Zero host-adapter/mmap/libc linkage and zero external native math libraries; all kernels
    /// run in portable pure Rust.
    PortablePureRust,
    /// Zero host-adapter/mmap/libc/external-BLAS linkage; pure Rust math with compiled target ISA
    /// SIMD islands.
    PureRustIsaAccelerated,
    /// Host OS adapter (`libc` mmap and/or host worker/QoS integration) is compiled in, while all
    /// kernel math remains pure Rust (portable or ISA-intrinsic) with no external BLAS/math library.
    HostAdapterWithPureRustMath,
    /// An external native math library (`Accelerate.framework`: `cblas_sgemm`, `vvsinf`, `vvexpf`)
    /// is actually linked into this target build.
    ExternalNativeMathLinked,
}

impl NativeProfileClaim {
    /// Stable machine-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PortablePureRust => "portable-pure-rust",
            Self::PureRustIsaAccelerated => "pure-rust-isa-accelerated",
            Self::HostAdapterWithPureRustMath => "host-adapter-with-pure-rust-math",
            Self::ExternalNativeMathLinked => "external-native-math-linked",
        }
    }
}

/// Category of a declared foreign symbol compiled into `ftts-kernels`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForeignSymbolKind {
    /// Host POSIX virtual-memory / page-residency syscall (`mmap`, `munmap`, `madvise`, ...).
    HostMemoryMapping,
    /// Host thread QoS / affinity syscall (`pthread_set_qos_class_self_np`).
    HostThreadAffinity,
    /// External native math library symbol (`cblas_sgemm`, `vvsinf`, `vvexpf`).
    ExternalNativeMath,
}

impl ForeignSymbolKind {
    /// Stable machine-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostMemoryMapping => "host-memory-mapping",
            Self::HostThreadAffinity => "host-thread-affinity",
            Self::ExternalNativeMath => "external-native-math",
        }
    }
}

/// One explicitly declared foreign symbol compiled into `ftts-kernels` for this target+feature set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForeignSymbolSpec {
    /// Unmangled C symbol name (without leading Mach-O underscore or ELF `@GLIBC` version).
    pub symbol: &'static str,
    /// Native library or framework providing the symbol.
    pub library: &'static str,
    /// Role of this foreign symbol.
    pub kind: ForeignSymbolKind,
}

/// Feature flags active when `ftts-kernels` was compiled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompiledFeatureFlags {
    pub host_adapter: bool,
    pub native_mmap: bool,
    pub accelerate_sgemm: bool,
    pub neon_dotprod: bool,
    pub x86_int8: bool,
    pub x86_f32: bool,
}

/// Per-subsystem distinction between pure-Rust math and actual external native library linkage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MathComponentProfile {
    /// `erf`/`erff` used by canonical/portable GELU: always pure-Rust `libm` crate, never C `libm.so`.
    pub transcendentals_erf: MathImplementation,
    /// `sleef.rs` polynomial transcendentals: always pure Rust.
    pub transcendentals_sleef: MathImplementation,
    /// General `std` float methods (`f32::exp`, `sin`, `cos`, `powf`, `tanh`, `mul_add`, etc.)
    /// lowered by `rustc` to target instructions or platform C `libm` (reported transparently so
    /// audits distinguish `std` float lowering from both pure-Rust `libm` and external BLAS).
    pub std_float_transcendentals: MathImplementation,
    /// Dense f32 GEMM (`packed_gemm.rs` / Apple Accelerate SGEMM).
    pub f32_gemm: MathImplementation,
    /// Quantized W8A8 int8 GEMM/GEMV (`int8.rs`).
    pub int8_gemm: MathImplementation,
    /// Quantized W4A8 int4 GEMV (`int4.rs`).
    pub int4_gemm: MathImplementation,
    /// Scalar reference implementation is unconditionally compiled and selectable for comparison.
    pub scalar_reference_available: bool,
}

/// Complete compile-time + runtime-verified profile of `ftts-kernels`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelBuildProfile {
    pub target_arch: &'static str,
    pub target_os: &'static str,
    pub compiled_features: CompiledFeatureFlags,
    pub libc_crate_linked: bool,
    pub external_native_math_linked: bool,
    pub math_components: MathComponentProfile,
    pub declared_foreign_symbols: Vec<ForeignSymbolSpec>,
    pub claim: NativeProfileClaim,
    pub available_int8_tiers: Vec<Int8Tier>,
    pub available_f32_gemm_levels: Vec<F32GemmLevel>,
}

impl KernelBuildProfile {
    /// Inspects the actual compiled features, target OS/architecture, math backends, and foreign
    /// symbol declarations of this build before producing a [`NativeProfileClaim`].
    #[must_use]
    pub fn inspect() -> Self {
        let compiled_features = CompiledFeatureFlags {
            host_adapter: cfg!(feature = "host-adapter"),
            native_mmap: cfg!(feature = "native-mmap"),
            accelerate_sgemm: cfg!(feature = "accelerate-sgemm"),
            neon_dotprod: cfg!(feature = "neon-dotprod"),
            x86_int8: cfg!(feature = "x86-int8"),
            x86_f32: cfg!(feature = "x86-f32"),
        };

        let mut declared_foreign_symbols = Vec::new();
        if cfg!(all(feature = "native-mmap", unix)) {
            for symbol in ["mmap", "munmap", "madvise", "mincore", "sysconf"] {
                declared_foreign_symbols.push(ForeignSymbolSpec {
                    symbol,
                    library: "libc",
                    kind: ForeignSymbolKind::HostMemoryMapping,
                });
            }
        }
        if cfg!(all(feature = "host-adapter", target_vendor = "apple")) {
            declared_foreign_symbols.push(ForeignSymbolSpec {
                symbol: "pthread_set_qos_class_self_np",
                library: "libc",
                kind: ForeignSymbolKind::HostThreadAffinity,
            });
        }
        let external_native_math_linked = cfg!(all(
            feature = "accelerate-sgemm",
            any(target_os = "macos", target_os = "ios")
        ));
        if external_native_math_linked {
            declared_foreign_symbols.push(ForeignSymbolSpec {
                symbol: "cblas_sgemm",
                library: "Accelerate.framework",
                kind: ForeignSymbolKind::ExternalNativeMath,
            });
        }
        if cfg!(all(feature = "accelerate-sgemm", target_os = "macos")) {
            for symbol in ["vvsinf", "vvexpf"] {
                declared_foreign_symbols.push(ForeignSymbolSpec {
                    symbol,
                    library: "Accelerate.framework",
                    kind: ForeignSymbolKind::ExternalNativeMath,
                });
            }
        }

        let libc_crate_linked = cfg!(any(feature = "host-adapter", feature = "native-mmap"));

        let f32_gemm = if external_native_math_linked {
            MathImplementation::ExternalNativeLibrary
        } else if cfg!(all(target_arch = "x86_64", feature = "x86-f32")) {
            MathImplementation::PureRustWithIsaIntrinsics
        } else {
            MathImplementation::PureRust
        };

        let int8_gemm = if cfg!(any(
            all(target_arch = "aarch64", feature = "neon-dotprod"),
            all(target_arch = "x86_64", feature = "x86-int8"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        )) {
            MathImplementation::PureRustWithIsaIntrinsics
        } else {
            MathImplementation::PureRust
        };

        let int4_gemm = if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
            MathImplementation::PureRustWithIsaIntrinsics
        } else {
            MathImplementation::PureRust
        };

        let math_components = MathComponentProfile {
            transcendentals_erf: MathImplementation::PureRust,
            transcendentals_sleef: MathImplementation::PureRust,
            std_float_transcendentals: MathImplementation::RustStdTargetLibm,
            f32_gemm,
            int8_gemm,
            int4_gemm,
            scalar_reference_available: true,
        };

        let any_isa_math = matches!(
            (f32_gemm, int8_gemm, int4_gemm),
            (MathImplementation::PureRustWithIsaIntrinsics, _, _)
                | (_, MathImplementation::PureRustWithIsaIntrinsics, _)
                | (_, _, MathImplementation::PureRustWithIsaIntrinsics)
        );

        let claim = if external_native_math_linked {
            NativeProfileClaim::ExternalNativeMathLinked
        } else if compiled_features.host_adapter
            || compiled_features.native_mmap
            || libc_crate_linked
        {
            NativeProfileClaim::HostAdapterWithPureRustMath
        } else if any_isa_math {
            NativeProfileClaim::PureRustIsaAccelerated
        } else {
            NativeProfileClaim::PortablePureRust
        };

        Self {
            target_arch: std::env::consts::ARCH,
            target_os: std::env::consts::OS,
            compiled_features,
            libc_crate_linked,
            external_native_math_linked,
            math_components,
            declared_foreign_symbols,
            claim,
            available_int8_tiers: Int8Tier::available(),
            available_f32_gemm_levels: F32GemmLevel::available(),
        }
    }

    /// True when no host adapter, no native mmap, no `libc` crate, and no external native math
    /// libraries are compiled in.
    #[must_use]
    pub fn is_portable_host_free(&self) -> bool {
        !self.compiled_features.host_adapter
            && !self.compiled_features.native_mmap
            && !self.libc_crate_linked
            && !self.external_native_math_linked
            && self.declared_foreign_symbols.is_empty()
    }

    /// Deterministic JSON encoding of this profile (without external serializer dependencies).
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"target_arch\":\"{}\",\"target_os\":\"{}\",\"claim\":\"{}\",\
             \"portable_host_free\":{},\"libc_crate_linked\":{},\
             \"external_native_math_linked\":{},\"scalar_reference_available\":{},\
             \"features\":{{\"host_adapter\":{},\"native_mmap\":{},\"accelerate_sgemm\":{},\
             \"neon_dotprod\":{},\"x86_int8\":{},\"x86_f32\":{}}},\
             \"math\":{{\"transcendentals_erf\":\"{}\",\"transcendentals_sleef\":\"{}\",\
             \"std_float_transcendentals\":\"{}\",\
             \"f32_gemm\":\"{}\",\"int8_gemm\":\"{}\",\"int4_gemm\":\"{}\"}},\
             \"declared_foreign_symbols\":[",
            self.target_arch,
            self.target_os,
            self.claim.as_str(),
            self.is_portable_host_free(),
            self.libc_crate_linked,
            self.external_native_math_linked,
            self.math_components.scalar_reference_available,
            self.compiled_features.host_adapter,
            self.compiled_features.native_mmap,
            self.compiled_features.accelerate_sgemm,
            self.compiled_features.neon_dotprod,
            self.compiled_features.x86_int8,
            self.compiled_features.x86_f32,
            self.math_components.transcendentals_erf.as_str(),
            self.math_components.transcendentals_sleef.as_str(),
            self.math_components.std_float_transcendentals.as_str(),
            self.math_components.f32_gemm.as_str(),
            self.math_components.int8_gemm.as_str(),
            self.math_components.int4_gemm.as_str(),
        );
        for (idx, sym) in self.declared_foreign_symbols.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"symbol\":\"{}\",\"library\":\"{}\",\"kind\":\"{}\"}}",
                sym.symbol,
                sym.library,
                sym.kind.as_str()
            );
        }
        out.push_str("],\"available_int8_tiers\":[");
        for (idx, tier) in self.available_int8_tiers.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\"", tier.as_str());
        }
        out.push_str("],\"available_f32_gemm_levels\":[");
        for (idx, level) in self.available_f32_gemm_levels.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\"", level.as_str());
        }
        out.push_str("]}");
        out
    }
}

/// Host/native symbols that must never appear undefined inside `ftts-kernels` object code unless
/// explicitly declared by the active [`KernelBuildProfile`].
const MONITORED_FOREIGN_SYMBOLS: &[&str] = &[
    // Host mapping / virtual memory
    "mmap",
    "mmap64",
    "munmap",
    "madvise",
    "mincore",
    "sysconf",
    // Host threads / affinity / QoS
    "pthread_create",
    "pthread_set_qos_class_self_np",
    "pthread_setaffinity_np",
    "sched_setaffinity",
    "clone",
    "clone3",
    // Host filesystem / dynamic loading
    "open",
    "open64",
    "openat",
    "openat64",
    "fopen",
    "fopen64",
    "dlopen",
    // External native math / BLAS
    "cblas_sgemm",
    "cblas_dgemm",
    "sgemm_",
    "dgemm_",
    "vvsinf",
    "vvexpf",
    "erff",
    "erf",
];

/// Standard C `libm` symbols that `rustc` emits for `std` `f32`/`f64` math methods on glibc/Unix
/// targets (separated transparently from pure-Rust `libm` crate calls and external BLAS).
const STD_FLOAT_LIBM_SYMBOLS: &[&str] = &[
    "ceil", "ceilf", "cos", "cosf", "exp", "expf", "floor", "floorf", "fma", "fmaf", "log", "logf",
    "pow", "powf", "rint", "rintf", "round", "roundf", "sin", "sinf", "sqrt", "sqrtf", "tanh",
    "tanhf",
];

/// Result of auditing observed undefined symbols (e.g., from `nm -u` on `libftts_kernels.rlib`)
/// against a [`KernelBuildProfile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForeignSymbolAuditReport {
    /// Observed symbols that are explicitly declared by the active profile.
    pub declared_foreign_symbols: Vec<String>,
    /// Observed symbols belonging to pure-Rust math (`libm` crate mangled symbols).
    pub pure_rust_math_symbols: Vec<String>,
    /// Observed C `libm` symbols lowered by `rustc` from `std` `f32`/`f64` float methods.
    pub std_float_libm_symbols: Vec<String>,
    /// Monitored host/OS/native-math symbols observed WITHOUT declaration in the active profile.
    pub undeclared_forbidden_symbols: Vec<String>,
}

impl ForeignSymbolAuditReport {
    /// True iff no monitored host/native-math symbol appeared undeclared.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.undeclared_forbidden_symbols.is_empty()
    }
}

/// Normalizes a symbol name from `nm -u` / `readelf` by stripping ELF version suffixes
/// (`@GLIBC_2.2.5`) and leading Mach-O underscores (`_mmap` -> `mmap`) while leaving Rust v0/legacy
/// mangled names (`_ZN...`, `_R...`) intact.
#[must_use]
pub fn normalize_symbol_name(raw: &str) -> &str {
    let trimmed = raw.trim();
    let without_version = trimmed.split('@').next().unwrap_or(trimmed);
    if without_version.starts_with("_ZN") || without_version.starts_with("_R") {
        without_version
    } else {
        without_version.strip_prefix('_').unwrap_or(without_version)
    }
}

/// Audits a list of observed undefined symbols (e.g., from `nm -u`) against `profile`.
///
/// Clearly separates pure-Rust `libm` crate symbols from declared foreign linkage and flags any
/// undeclared host-mapping, thread/affinity, filesystem, or external-BLAS/C-math symbol.
#[must_use]
pub fn audit_undefined_symbols<'a>(
    observed_undef_symbols: impl IntoIterator<Item = &'a str>,
    profile: &KernelBuildProfile,
) -> ForeignSymbolAuditReport {
    let mut declared_foreign_symbols = Vec::new();
    let mut pure_rust_math_symbols = Vec::new();
    let mut std_float_libm_symbols = Vec::new();
    let mut undeclared_forbidden_symbols = Vec::new();

    for raw in observed_undef_symbols {
        let sym = normalize_symbol_name(raw);
        if sym.is_empty() {
            continue;
        }
        // Pure-Rust `libm` crate symbols carry Rust mangling (`_ZN4libm...` or `_R...4libm...`).
        if (sym.starts_with("_ZN4libm") || (sym.starts_with("_R") && sym.contains("4libm")))
            && !pure_rust_math_symbols
                .iter()
                .any(|existing| existing == sym)
        {
            pure_rust_math_symbols.push(sym.to_owned());
            continue;
        }
        if profile
            .declared_foreign_symbols
            .iter()
            .any(|spec| spec.symbol == sym)
        {
            if !declared_foreign_symbols
                .iter()
                .any(|existing| existing == sym)
            {
                declared_foreign_symbols.push(sym.to_owned());
            }
            continue;
        }
        if STD_FLOAT_LIBM_SYMBOLS.contains(&sym) {
            if !std_float_libm_symbols
                .iter()
                .any(|existing| existing == sym)
            {
                std_float_libm_symbols.push(sym.to_owned());
            }
            continue;
        }
        if MONITORED_FOREIGN_SYMBOLS.contains(&sym)
            && !undeclared_forbidden_symbols
                .iter()
                .any(|existing| existing == sym)
        {
            undeclared_forbidden_symbols.push(sym.to_owned());
        }
    }

    ForeignSymbolAuditReport {
        declared_foreign_symbols,
        pure_rust_math_symbols,
        std_float_libm_symbols,
        undeclared_forbidden_symbols,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_distinguishes_pure_rust_math_from_native_linkage() {
        let profile = KernelBuildProfile::inspect();
        assert!(profile.math_components.scalar_reference_available);
        assert_eq!(
            profile.math_components.transcendentals_erf,
            MathImplementation::PureRust
        );
        assert_eq!(
            profile.math_components.transcendentals_sleef,
            MathImplementation::PureRust
        );
        if cfg!(not(any(target_os = "macos", target_os = "ios"))) {
            assert!(!profile.external_native_math_linked);
            assert_ne!(profile.claim, NativeProfileClaim::ExternalNativeMathLinked);
        }
        if cfg!(all(
            not(feature = "host-adapter"),
            not(feature = "native-mmap"),
            not(feature = "accelerate-sgemm"),
            not(feature = "neon-dotprod"),
            not(feature = "x86-int8"),
            not(feature = "x86-f32"),
        )) {
            assert!(profile.is_portable_host_free());
            assert_eq!(profile.claim, NativeProfileClaim::PortablePureRust);
            assert!(profile.declared_foreign_symbols.is_empty());
        }
        let json = profile.to_json();
        assert!(json.contains("\"scalar_reference_available\":true"));
        assert!(json.contains("\"transcendentals_erf\":\"pure-rust\""));
    }

    #[test]
    fn symbol_audit_distinguishes_rust_libm_and_flags_undeclared_host_calls() {
        let mut portable = KernelBuildProfile::inspect();
        portable.declared_foreign_symbols.clear();
        let report = audit_undefined_symbols(
            [
                "_ZN4libm4math4erff4erff17h1234567890abcdefE",
                "mmap@GLIBC_2.2.5",
                "pthread_create@GLIBC_2.34",
                "cblas_sgemm",
                "erff@GLIBC_2.2.5",
                "_openat",
            ],
            &portable,
        );
        assert!(!report.passed());
        assert_eq!(report.pure_rust_math_symbols.len(), 1);
        assert_eq!(
            report.undeclared_forbidden_symbols,
            vec!["mmap", "pthread_create", "cblas_sgemm", "erff", "openat"]
        );

        let clean = audit_undefined_symbols(
            [
                "_RNvNtNtCs9tifkPbipLy_4libm4math4erff4erff",
                "expf",
                "sinf",
                "_ZN4core9panicking5panic17h0000000000000000E",
                "memcpy",
            ],
            &portable,
        );
        assert!(clean.passed());
        assert_eq!(clean.pure_rust_math_symbols.len(), 1);
        assert_eq!(clean.std_float_libm_symbols, vec!["expf", "sinf"]);
        assert!(clean.undeclared_forbidden_symbols.is_empty());
    }
}
