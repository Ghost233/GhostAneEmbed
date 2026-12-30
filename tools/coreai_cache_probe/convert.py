"""Lower only the single-function F16 text packages emitted by GhostAneEmbed."""

import struct
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
from coreai import authoring as a
from coremltools.proto import Model_pb2

if len(sys.argv) != 3 or Path(sys.argv[2]).exists():
    raise SystemExit("Expected an input package and a new .aimodel destination")
p = Path(sys.argv[1]) / "Data/com.apple.CoreML"
m = Model_pb2.Model.FromString((p / "model.mlmodel").read_bytes())
if len(m.mlProgram.functions) != 1:
    raise ValueError("Expected one text function per package")
name, f = next(iter(m.mlProgram.functions.items()))
if name not in {
    "embed_64",
    "embed_512",
    "embed_768",
    "winl3072_b512",
    "winl4096_b512",
    "winl6144_b512",
    "winl8192_b512",
}:
    raise ValueError("Unsupported text function")
if len(f.block_specializations) != 1:
    raise ValueError("Expected one specialization")
ops = next(iter(f.block_specializations.values())).operations
weights = (p / "weights/weight.bin").read_bytes()


def shape(v):
    return tuple(d.constant.size for d in v.type.tensorType.dimensions)


shapes = {v.name: shape(v) for v in list(f.inputs) + [o.outputs[0] for o in ops]}


def const(o):
    v = o.attributes["val"]
    t = v.immediateValue.tensor
    s = shape(o.outputs[0])
    if v.HasField("blobFileValue"):
        ptr = v.blobFileValue.offset
        magic, ty, size, off = struct.unpack_from("<IIQQ", weights, ptr)
        if magic != 0xDEADBEEF or ty != 1 or size != 2 * np.prod(s):
            raise ValueError("Expected an F16 weight blob of the declared size")
        return a.constant.constant(
            np.frombuffer(weights, np.float16, size // 2, off).reshape(s)
        )
    if t.bytes.values:
        return a.constant.constant(np.frombuffer(t.bytes.values, np.float16).reshape(s))
    for k, dtype in [
        ("ints", np.int32),
        ("bools", np.bool_),
        ("floats", np.float32),
        ("strings", str),
    ]:
        vals = getattr(t, k).values
        if vals:
            return np.array(vals, dtype).reshape(s)
    raise ValueError("Unsupported constant encoding")


def swap(x, shape):
    perm = list(range(len(shape)))
    perm[-2:] = perm[-2:][::-1]
    return a.transpose(x, np.array(perm, np.uint32))


def lower(o, env):
    name = o.outputs[0].name
    out = shapes[name]
    op = o.type
    if op == "const":
        return const(o)
    args = {k: env[v.arguments[0].name] for k, v in o.inputs.items()}
    x = args.get("x")
    y = args.get("y")

    def size(k):
        return shapes[o.inputs[k].arguments[0].name]

    if op in ("mul", "add", "maximum", "real_div"):
        return getattr(a, "broadcasting_" + ("divide" if op == "real_div" else op))(
            x, y
        )
    if op in ("abs", "tanh"):
        return (a.abs_ if op == "abs" else a.tanh)(x)
    if op in ("inverse", "rsqrt"):
        z = a.broadcasting_add(x, np.float16(args["epsilon"]))
        return a.rsqrt(z) if op == "rsqrt" else a.broadcasting_divide(np.float16(1), z)
    if op.startswith("reduce_"):
        z = getattr(a, op)(x, args["axes"] % len(size("x")))
        return z if args["keep_dims"] else a.reshape(z, np.array(out, np.int32))
    if op == "linear":
        return a.broadcasting_add(
            a.broadcasting_batch_matmul(x, swap(args["weight"], size("weight"))),
            args["bias"],
        )
    if op == "matmul":
        return a.broadcasting_batch_matmul(
            swap(x, size("x")) if args["transpose_x"] else x,
            swap(y, size("y")) if args["transpose_y"] else y,
        )
    if op == "reshape":
        return a.reshape(x, np.array(out, np.int32))
    if op == "transpose":
        return a.transpose(x, args["perm"].astype(np.uint32))
    if op == "softmax":
        return a.softmax(x, np.int32(int(args["axis"]) % len(out)))
    if op == "concat":
        if args["interleave"]:
            raise ValueError("Interleaved concat is unsupported")
        return a.concat(
            np.int32(int(args["axis"]) % len(out)),
            [env[v.name] for v in o.inputs["values"].arguments],
        )
    if op == "slice_by_index":
        ends = np.where(args["end_mask"], np.array(size("x"), np.int32), args["end"])
        z = a.slice_(x, args["begin"], ends, np.ones_like(ends))
        return a.reshape(z, np.array(out, np.int32)) if "squeeze_mask" in args else z
    if op == "cast":
        return a.cast(x, a.float32)
    raise ValueError(op)


def translate(env):
    for i, o in enumerate(ops):
        v = o.outputs[0]
        try:
            value = lower(o, env)
            if isinstance(value, a.Value) and tuple(value.type.shape) != shape(v):
                raise ValueError((value.type, shape(v)))
            env[v.name] = value
        except Exception:
            print(i, v.name, o.type, file=sys.stderr, flush=True)
            raise
    print("verified", name, len(ops), "ops", file=sys.stderr, flush=True)
    return env["embedding"]


if name.startswith("winl"):

    def main(inputs_embeds, key_bias, band_bias, pool):
        return translate(locals())
else:

    def main(inputs_embeds, global_bias, local_bias, pool):
        return translate(locals())


main.__annotations__ = {
    v.name: Annotated[a.Value, a.TensorSpec(shape(v), a.float16, name=v.name)]
    for v in f.inputs
}
main.__annotations__["return"] = Annotated[
    a.Value, a.TensorSpec(shapes["embedding"], a.float32, name="embedding")
]
with a.Module.create() as module:
    g = a.graph(main)
    module.verify()
    a.AIProgram(module).save_asset(Path(sys.argv[2]))
