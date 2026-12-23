// AVX2 + FMA intrinsics. On other CPUs (Apple silicon, ARM Linux) SIMDe translates them, e.g. to NEON.
#pragma once
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#else
#define SIMDE_ENABLE_NATIVE_ALIASES
#include "simde/x86/avx2.h"
#include "simde/x86/fma.h"
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif
