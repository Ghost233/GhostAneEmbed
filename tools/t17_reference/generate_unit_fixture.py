#!/usr/bin/env python3
"""Generate MLX affine dequantization reference fixtures for T17 unit tests.

External reference tooling only (MLX Python environment). For each supported
affine bit width (2/3/4/5/6/8) and group size (32/64/128) the fixture stores
deterministic weights quantized by mlx.core.quantize and the float32 values
returned by mlx.core.dequantize together with the raw safetensors byte layout
(U32 packed weight, F32 or BF16 scales/biases).
"""
import argparse
import json
from pathlib import Path

def hex_bytes(arr):
    return arr.tobytes().hex()

def make_case(mx, np, bits, group_size, scale_encoding, rows=2, cols=256):
    rng = np.random.default_rng(17000 + bits * 100 + group_size)
    weights = rng.standard_normal((rows, cols)).astype(np.float32)
    x = mx.array(weights)
    if scale_encoding == 'BF16':
        x = x.astype(mx.bfloat16)
    elif scale_encoding == 'F16':
        x = x.astype(mx.float16)
    q, s, b = mx.quantize(x, group_size=group_size, bits=bits, mode='affine')
    mx.eval(q, s, b)
    # FP32 dequantization of the same source: widen scales/biases to float32
    # before asking MLX to dequantize, so arithmetic is float32 q*scale+bias.
    d = mx.dequantize(q, scales=s.astype(mx.float32), biases=b.astype(mx.float32),
                      group_size=group_size, bits=bits, mode='affine')
    mx.eval(d)
    qw = np.array(q)
    if scale_encoding == 'F32':
        s_raw = np.array(s.astype(mx.float32))
        b_raw = np.array(b.astype(mx.float32))
        scales_bytes = s_raw.tobytes()
        biases_bytes = b_raw.tobytes()
    else:
        s_raw = np.array(s.view(mx.uint16))
        b_raw = np.array(b.view(mx.uint16))
        scales_bytes = s_raw.tobytes()
        biases_bytes = b_raw.tobytes()
    expected = np.array(d.astype(mx.float32))
    return {
        'bits': bits,
        'group_size': group_size,
        'rows': rows,
        'cols': cols,
        'float_encoding': scale_encoding,
        'weight_words_hex': hex_bytes(qw),
        'scales_hex': scales_bytes.hex(),
        'biases_hex': biases_bytes.hex(),
        'expected': [float(v) for v in expected.reshape(-1)],
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'gemma_mlx_affine_reference.json'))
    args = parser.parse_args()
    import mlx.core as mx
    import numpy as np
    cases = []
    for bits in (2, 3, 4, 5, 6, 8):
        for group_size in (32, 64, 128):
            cases.append(make_case(mx, np, bits, group_size, 'F32'))
    cases.append(make_case(mx, np, 4, 64, 'BF16', rows=2, cols=128))
    cases.append(make_case(mx, np, 6, 32, 'BF16', rows=2, cols=128))
    cases.append(make_case(mx, np, 3, 64, 'F16', rows=2, cols=128))
    fixture = {
        'format': 'ghostane-t17-mlx-affine-unit-reference/1',
        'generator': 'tools/t17_reference/generate_unit_fixture.py',
        'mlx_version': mx.__version__,
        'note': 'Weights quantized and dequantized by MLX; raw bytes are the on-disk U32/F32/BF16/F16 little-endian layout. expected values are FP32 dequantization via mx.dequantize after widening scales/biases to float32.',
        'cases': cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print('wrote %s with %d cases (%d bytes)' % (out, len(cases), out.stat().st_size))

if __name__ == '__main__':
    raise SystemExit(main())