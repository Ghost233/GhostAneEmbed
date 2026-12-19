#!/usr/bin/env python3
"""Regenerate tests/t16c_iq4_golden.h from the independent llama.cpp libggml
reference quantizers/dequantizers (external verification harness only)."""
import argparse, ctypes, math

def fmt_hex(b):
    return '\n'.join('    "' + b[i:i+32].hex() + '"' for i in range(0, len(b), 32))

def fmt_floats(vals):
    return '\n'.join('    ' + ', '.join(repr(float(x)) + 'f' for x in vals[i:i+8]) + ',' for i in range(0, len(vals), 8))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--libggml', required=True, help='llama.cpp libggml-base dynamic library')
    parser.add_argument('--out', default='tests/t16c_iq4_golden.h')
    args = parser.parse_args()
    lib = ctypes.CDLL(args.libggml)
    for name in ('quantize_row_iq4_nl_ref', 'dequantize_row_iq4_nl', 'quantize_row_iq4_xs_ref', 'dequantize_row_iq4_xs'):
        fn = getattr(lib, name)
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    def gen(kind, vals):
        n = len(vals)
        src = (ctypes.c_float * n)(*vals)
        block_bytes = 18 if kind == 'nl' else 136
        blocks = n // (32 if kind == 'nl' else 256)
        blk = (ctypes.c_uint8 * (block_bytes * blocks))()
        (lib.quantize_row_iq4_nl_ref if kind == 'nl' else lib.quantize_row_iq4_xs_ref)(src, blk, n)
        out = (ctypes.c_float * n)()
        (lib.dequantize_row_iq4_nl if kind == 'nl' else lib.dequantize_row_iq4_xs)(blk, out, n)
        return bytes(blk), [out[i] for i in range(n)]
    nl_input = [(i * 0.37 - 5.0) * math.sin(i * 1.3) + 0.2 * math.cos(i * 0.7) for i in range(32)] + \
               [0.9 * ((i % 7) - 3) + 0.03 * i for i in range(32)]
    xs_input = [(i * 0.37 - 5.0) * math.sin(i * 1.3) + 0.2 * math.cos(i * 0.7) for i in range(256)] + \
               [((-1) ** i) * (0.15 * i - 18.0) + 0.25 * math.sin(i * 0.11) for i in range(256)]
    nl_b, nl_e = gen('nl', nl_input)
    xs_b, xs_e = gen('xs', xs_input)
    lines = [
        '// Golden IQ4_NL / IQ4_XS block decode vectors for T16c unit tests.',
        '// Blocks were produced by the independent llama.cpp libggml reference',
        '// quantizers (quantize_row_iq4_nl_ref / quantize_row_iq4_xs_ref) and the',
        '// expected FP32 values by dequantize_row_iq4_nl / dequantize_row_iq4_xs.',
        '// Do not edit by hand.',
        '#pragma once', '#include <cstdint>', 'namespace t16c_golden {',
        'inline constexpr const char *kIq4NlHex =', fmt_hex(nl_b) + ';',
        'inline constexpr float kIq4NlExpected[64] = {', fmt_floats(nl_e), '};',
        'inline constexpr const char *kIq4XsHex =', fmt_hex(xs_b) + ';',
        'inline constexpr float kIq4XsExpected[512] = {', fmt_floats(xs_e), '};',
        '}  // namespace t16c_golden',
    ]
    open(args.out, 'w').write('\n'.join(lines) + '\n')

if __name__ == '__main__':
    main()
