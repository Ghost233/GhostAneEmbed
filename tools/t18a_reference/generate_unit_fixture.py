#!/usr/bin/env python3
"""Generate MLX MXFP4/MXFP8 dequantization reference fixtures for T18a unit tests.

External reference tooling only (MLX Python environment). Cases cover:
  * mlx.core.quantize(..., mode='mxfp4'|'mxfp8', group_size=32) output dequantized
    by mlx.core.dequantize (CPU stream so the OCP E8M0 exponent-0 value 2^-127 is
    exercised deterministically, matching MLX's CPU/fp8.h semantics);
  * raw packed U32 weight + U8 E8M0 scale bytes exercising every E2M1 code and
    every finite E4M3 code, shared scales per 32-column group and E8M0 byte values
    0, 1, 2, 126, 127, 253 and 254.
E8M0 byte 0xFF (NaN) and E4M3 NaN codes are intentionally absent: the native
decoder rejects them and unit tests construct those invalid encodings directly.
"""
import argparse
import json
from pathlib import Path


def hex_bytes(arr):
    return arr.tobytes().hex()


def pack_mxfp4(codes, rows, cols):
    assert cols % 32 == 0
    assert len(codes) == rows * cols
    words = []
    for row in range(rows):
        row_codes = codes[row * cols:(row + 1) * cols]
        for w in range(cols // 8):
            word = 0
            for k in range(8):
                code = int(row_codes[w * 8 + k]) & 0xF
                word |= code << (4 * k)
            words.append(word)
    return words


def pack_mxfp8(codes, rows, cols):
    assert cols % 32 == 0
    assert len(codes) == rows * cols
    words = []
    for row in range(rows):
        row_codes = codes[row * cols:(row + 1) * cols]
        for w in range(cols // 4):
            word = 0
            for k in range(4):
                code = int(row_codes[w * 4 + k]) & 0xFF
                word |= code << (8 * k)
            words.append(word)
    return words


def mlx_dequant(mx, np, mode, qw, sw, rows, cols, group_size=32, bits=None):
    bits = bits or (4 if mode == 'mxfp4' else 8)
    wq = mx.array(np.asarray(qw, dtype=np.uint32).reshape(rows, cols * bits // 32))
    sc = mx.array(np.asarray(sw, dtype=np.uint8).reshape(rows, cols // group_size))
    d = mx.dequantize(wq, sc, group_size=group_size, bits=bits, mode=mode, dtype=mx.float32, stream=mx.cpu)
    mx.eval(d)
    return np.array(d.astype(mx.float32))


def case_from_quantized(mx, np, name, mode, x_np):
    rows, cols = x_np.shape
    bits = 4 if mode == 'mxfp4' else 8
    if x_np.dtype == np.uint16:
        x = mx.array(x_np).view(mx.bfloat16)
        source_dtype = 'BF16'
    else:
        x = mx.array(x_np.astype(np.float32))
        source_dtype = 'F32'
    q, s = mx.quantize(x, group_size=32, bits=bits, mode=mode)
    mx.eval(q, s)
    qw = np.array(q)
    sw = np.array(s)
    mx.eval(q, s)
    expected = mlx_dequant(mx, np, mode, qw, sw, rows, cols)
    assert np.isfinite(expected).all(), name
    return {
        'name': name,
        'kind': 'quantized',
        'mode': mode,
        'bits': bits,
        'group_size': 32,
        'rows': rows,
        'cols': cols,
        'source_dtype': source_dtype,
        'weight_words_hex': hex_bytes(qw),
        'scales_hex': hex_bytes(sw),
        'expected': [float(v) for v in expected.reshape(-1)],
    }


def case_from_raw(mx, np, name, mode, rows, cols, codes, scales):
    bits = 4 if mode == 'mxfp4' else 8
    qw = pack_mxfp4(codes, rows, cols) if mode == 'mxfp4' else pack_mxfp8(codes, rows, cols)
    sw = np.asarray(scales, dtype=np.uint8).reshape(rows, cols // 32)
    assert len(qw) == rows * cols * bits // 32
    expected = mlx_dequant(mx, np, mode, qw, sw, rows, cols)
    assert np.isfinite(expected).all(), name
    return {
        'name': name,
        'kind': 'raw',
        'mode': mode,
        'bits': bits,
        'group_size': 32,
        'rows': rows,
        'cols': cols,
        'weight_words_hex': np.asarray(qw, dtype=np.uint32).tobytes().hex(),
        'scales_hex': sw.tobytes().hex(),
        'expected': [float(v) for v in expected.reshape(-1)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'gemma_mlx_mxfp_reference.json'))
    args = parser.parse_args()
    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(18040)
    cases = []
    # Quantized by MLX from F32 and BF16 inputs.
    cases.append(case_from_quantized(mx, np, 'mxfp4-gaussian-f32', 'mxfp4',
                                     rng.standard_normal((2, 256)).astype(np.float32)))
    # Deterministic BF16 bit patterns: round float32 to BF16 with round-to-nearest-even.
    def to_bf16_u16(a):
        u = np.asarray(a, dtype=np.float32).view(np.uint32)
        rounding = 0x7FFF + ((u >> 16) & 1)
        return ((u + rounding) >> 16).astype(np.uint16)
    cases.append(case_from_quantized(mx, np, 'mxfp4-gaussian-bf16', 'mxfp4',
                                     to_bf16_u16(rng.standard_normal((2, 128)).astype(np.float32) * 3.0).reshape(2, 128)))
    z = rng.standard_normal((2, 64)).astype(np.float32)
    z[0, :] = 0.0
    cases.append(case_from_quantized(mx, np, 'mxfp4-zero-and-normal-groups', 'mxfp4', z))
    cases.append(case_from_quantized(mx, np, 'mxfp8-gaussian-f32', 'mxfp8',
                                     rng.standard_normal((2, 256)).astype(np.float32)))
    cases.append(case_from_quantized(mx, np, 'mxfp8-gaussian-bf16', 'mxfp8',
                                     to_bf16_u16(rng.standard_normal((2, 128)).astype(np.float32) * 3.0).reshape(2, 128)))
    z8 = rng.standard_normal((2, 64)).astype(np.float32)
    z8[0, :] = 0.0
    cases.append(case_from_quantized(mx, np, 'mxfp8-zero-and-normal-groups', 'mxfp8', z8))

    # Raw E2M1: all 16 codes at several E8M0 exponents, rows share 1 group each.
    rows = 4
    cols = 32
    codes = [i % 16 for i in range(rows * cols)]
    cases.append(case_from_raw(mx, np, 'raw-e2m1-all-codes', 'mxfp4', rows, cols, codes, [127, 126, 1, 0]))
    # Raw E8M0 exponent table with code 2 = +1.0.
    scale_rows = [0, 1, 2, 126, 127, 253, 254]
    cases.append(case_from_raw(mx, np, 'raw-e8m0-scales-mxfp4', 'mxfp4', len(scale_rows), cols,
                               [2] * (len(scale_rows) * cols), scale_rows))
    # Raw E4M3: all 254 finite codes (0x7F and 0xFF are NaN and therefore excluded), padded to 8x32.
    finite_codes = [c for c in range(256) if c not in (0x7F, 0xFF)]
    finite_codes += [0] * (256 - len(finite_codes))
    assert len(finite_codes) == 256
    cases.append(case_from_raw(mx, np, 'raw-e4m3-all-finite-codes', 'mxfp8', 8, cols, finite_codes, [127] * 8))
    cases.append(case_from_raw(mx, np, 'raw-e8m0-scales-mxfp8', 'mxfp8', len(scale_rows), cols,
                               [0x38] * (len(scale_rows) * cols), scale_rows))

    fixture = {
        'format': 'ghostane-t18a-mlx-mxfp-unit-reference/1',
        'generator': 'tools/t18a_reference/generate_unit_fixture.py',
        'mlx_version': mx.__version__,
        'dequantize_stream': 'cpu',
        'note': 'MXFP weights quantized/dequantized by MLX and raw OCP E2M1/E4M3 + UE8M0 shared-scale byte layouts; expected values are float32 outputs of mx.dequantize on the CPU stream (E8M0 byte 0 -> 2^-127 per OCP/MLX CPU semantics).',
        'cases': cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print('wrote %s with %d cases (%d bytes)' % (out, len(cases), out.stat().st_size))


if __name__ == '__main__':
    raise SystemExit(main())
