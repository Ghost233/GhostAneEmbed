#!/usr/bin/env python3
"""Generate MLX NVFP4 dequantization reference fixtures for T18b unit tests.

External reference tooling only (MLX Python environment). Cases cover:
  * mlx.core.quantize(..., mode='nvfp4', group_size=16, bits=4) output
    dequantized by mlx.core.dequantize on the CPU stream, both without a global
    scale (plain MLX dense weight output) and with global_scale=max|w| stored as
    a per-tensor F32 scalar (mlx-lm NVFP4 convention);
  * raw packed U32 E2M1 weight words with U8 FP8 E4M3FN group scales exercising
    every E2M1 code, positive/negative scales, every finite E4M3FN scale code
    (0x7F and 0xFF are NaN and intentionally absent) and a global_scale case.
"""
import argparse
import json
from pathlib import Path


def hex_bytes(arr):
    return arr.tobytes().hex()


def pack_nvfp4(codes, rows, cols):
    assert cols % 16 == 0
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
    assert len(words) == rows * cols // 8
    return words


def mlx_dequant(mx, np, qw, sw, rows, cols, global_scale=None):
    wq = mx.array(np.asarray(qw, dtype=np.uint32).reshape(rows, cols // 8))
    sc = mx.array(np.asarray(sw, dtype=np.uint8).reshape(rows, cols // 16))
    kwargs = {}
    if global_scale is not None:
        kwargs['global_scale'] = mx.array(float(global_scale), dtype=mx.float32)
    d = mx.dequantize(wq, sc, group_size=16, bits=4, mode='nvfp4', dtype=mx.float32,
                      stream=mx.cpu, **kwargs)
    mx.eval(d)
    return np.array(d.astype(mx.float32))


def case_from_quantized(mx, np, name, x_np, with_global_scale=False):
    rows, cols = x_np.shape
    if x_np.dtype == np.uint16:
        x = mx.array(x_np).view(mx.bfloat16)
        source_dtype = 'BF16'
    else:
        x = mx.array(x_np.astype(np.float32))
        source_dtype = 'F32'
    kwargs = {}
    global_scale = None
    if with_global_scale:
        gs = mx.max(mx.abs(x)).astype(mx.float32)
        mx.eval(gs)
        global_scale = float(gs)
        kwargs['global_scale'] = gs
    q, s = mx.quantize(x, group_size=16, bits=4, mode='nvfp4', **kwargs)
    mx.eval(q, s)
    qw = np.array(q)
    sw = np.array(s)
    assert qw.shape == (rows, cols // 8) and qw.dtype == np.uint32
    assert sw.shape == (rows, cols // 16) and sw.dtype == np.uint8
    expected = mlx_dequant(mx, np, qw, sw, rows, cols, global_scale)
    assert np.isfinite(expected).all(), name
    case = {
        'name': name,
        'kind': 'quantized',
        'mode': 'nvfp4',
        'bits': 4,
        'group_size': 16,
        'rows': rows,
        'cols': cols,
        'source_dtype': source_dtype,
        'weight_words_hex': hex_bytes(qw),
        'scales_hex': hex_bytes(sw),
        'expected': [float(v) for v in expected.reshape(-1)],
    }
    if with_global_scale:
        case['global_scale'] = global_scale
    return case


def case_from_raw(mx, np, name, rows, cols, codes, scales, global_scale=None):
    qw = pack_nvfp4(codes, rows, cols)
    sw = np.asarray(scales, dtype=np.uint8).reshape(rows, cols // 16)
    expected = mlx_dequant(mx, np, qw, sw, rows, cols, global_scale)
    assert np.isfinite(expected).all(), name
    case = {
        'name': name,
        'kind': 'raw',
        'mode': 'nvfp4',
        'bits': 4,
        'group_size': 16,
        'rows': rows,
        'cols': cols,
        'weight_words_hex': np.asarray(qw, dtype=np.uint32).tobytes().hex(),
        'scales_hex': sw.tobytes().hex(),
        'expected': [float(v) for v in expected.reshape(-1)],
    }
    if global_scale is not None:
        case['global_scale'] = global_scale
    return case


def to_bf16_u16(a):
    import numpy as np
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'gemma_mlx_nvfp4_reference.json'))
    args = parser.parse_args()
    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(18041)
    cases = []
    cases.append(case_from_quantized(mx, np, 'nvfp4-gaussian-f32', rng.standard_normal((2, 128)).astype(np.float32)))
    cases.append(case_from_quantized(mx, np, 'nvfp4-gaussian-bf16',
                                     to_bf16_u16(rng.standard_normal((2, 64)).astype(np.float32) * 3.0).reshape(2, 64)))
    z = rng.standard_normal((2, 64)).astype(np.float32)
    z[0, :] = 0.0
    cases.append(case_from_quantized(mx, np, 'nvfp4-zero-and-normal-groups', z))
    cases.append(case_from_quantized(mx, np, 'nvfp4-global-gaussian-f32',
                                     rng.standard_normal((2, 128)).astype(np.float32), True))
    cases.append(case_from_quantized(mx, np, 'nvfp4-global-gaussian-bf16',
                                     to_bf16_u16(rng.standard_normal((2, 64)).astype(np.float32) * 3.0).reshape(2, 64), True))

    rows, cols = 4, 16
    codes = [i % 16 for i in range(rows * cols)]
    cases.append(case_from_raw(mx, np, 'raw-e2m1-all-codes', rows, cols, codes, [0x38, 0x28, 0x01, 0x7E]))
    cases.append(case_from_raw(mx, np, 'raw-e2m1-all-codes-negative-scales', 2, 16,
                               [i % 16 for i in range(32)], [0xFE, 0xB8]))
    finite_codes = [c for c in range(256) if c not in (0x7F, 0xFF)]
    assert len(finite_codes) == 254
    cases.append(case_from_raw(mx, np, 'raw-e4m3fn-scales-all-finite-codes', 254, 16,
                               [2] * (254 * 16), finite_codes))
    cases.append(case_from_raw(mx, np, 'raw-e2m1-all-codes-global-scale', rows, cols, codes,
                               [0x7E, 0x38, 0x01, 0x28], 2.5))

    fixture = {
        'format': 'ghostane-t18b-mlx-nvfp4-unit-reference/1',
        'generator': 'tools/t18b_reference/generate_unit_fixture.py',
        'mlx_version': mx.__version__,
        'dequantize_stream': 'cpu',
        'note': 'MLX NVFP4 weights quantized/dequantized by MLX and raw FP4 E2M1 x FP8 E4M3FN group-scale byte layouts with optional F32 global_scale; expected values are float32 outputs of mx.dequantize on the CPU stream.',
        'cases': cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print('wrote %s with %d cases (%d bytes)' % (out, len(cases), out.stat().st_size))


if __name__ == '__main__':
    raise SystemExit(main())
