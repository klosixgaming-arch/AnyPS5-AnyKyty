# libc

## add Functional

- [expf](../../../core/libs/prx/libc/src/MathExpf.cpp) (libc) follows the msun-derived PPSA21564 implementation, including its argument-1 literal, `_Feraise` range branches, small-argument inexact trigger and directed-rounding operation order. Its dedicated source uses `-frounding-math`; guarded CPU fixtures compare result bits, raw flags, errno and caller controls. Console and Windows qualification of these changes remain unverified. Earlier all-float Windows replay applied to the older default-rounding port. FMA-contracted PPSA13934 differs by 1 ulp on 82,009 arguments, so no single implementation matches every title build. Labels: tested, console, windows
