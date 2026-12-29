"""Build the offline MobileNetV2 verifier from the pinned ONNX Model Zoo graph."""
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import onnx
import ziglang

SHA = "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"


def pack():
    raw = Path("mobile.onnx").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Expected ONNX Model Zoo mobilenetv2-12.onnx")
    g = onnx.load_from_string(raw).graph
    weights = {t.name: onnx.numpy_helper.to_array(t) for t in g.initializer}
    # The pinned network adds skip inputs after three convolutions.
    skips = {n.input[0] for n in g.node if n.op_type == "Add"}
    plan = []
    data = bytearray()
    side, cin = 224, 3
    saved = None
    for i, n in enumerate(g.node):
        if n.op_type == "Gemm":
            # Collapse the ImageNet linear layer and the existing 4-way head.
            with np.load("MobileNetV2.npz") as h:
                fc = h["w"] @ weights[n.input[1]]
                bias = h["w"] @ weights[n.input[2]] + h["b"]
            data.extend(fc.astype("<f4").tobytes())
            data.extend(bias.astype("<f4").tobytes())
        if n.op_type != "Conv":
            continue
        w, b = (weights[k] for k in n.input[1:])
        cout, c, k, _ = w.shape
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        stride = attrs["strides"][0]
        depth = int(attrs["group"] != 1)
        assert c == (1 if depth else cin) and cout % 8 == 0
        assert k in (1, 3) and (k == 3 or stride == 1)
        assert side * side * cin <= 112 * 112 * 96 and w.size <= 320 * 1280
        scale = np.maximum(np.abs(w).max(axis=(1, 2, 3)), 1e-15) / 127
        q = np.rint(w / scale[:, None, None, None]).astype("i1")
        data.extend(b.astype("<f4").tobytes())
        data.extend(scale.astype("<f4").tobytes())
        data.extend(q.transpose(2, 3, 1, 0).tobytes())
        nxt = g.node[i + 1]
        relu = int(nxt.op_type == "Clip")
        add = int(nxt.op_type == "Add")
        if add:
            assert saved == (nxt.input[0], side, cout)
            saved = None
        save = int(n.input[0] in skips)
        if save:
            assert saved is None and side * side * cin <= 56 * 56 * 24
            saved = (n.input[0], side, cin)
        plan.append((side, cin, cout, k, stride, depth, relu, add, save))
        side //= stride
        cin = cout
    assert len(plan) == 52 and (side, cin) == (7, 1280) and fc.shape == (4, 1280)
    return plan, data


def build_detail(d):
    plan, data = pack()
    rows = ",\n".join("{" + ",".join(map(str, row)) + "}" for row in plan)
    (d / "plan.h").write_text(
        f"constexpr int bytes = {len(data)};\nconstexpr Layer layers[] = {{{rows}}};\n"
    )
    target = d / "detail.wasm"
    subprocess.run([
        str(Path(ziglang.__file__).with_name("zig")), "cc", "-target",
        "wasm32-freestanding", "-msimd128", "-O3", "-ffast-math", "-nostdlib",
        "-std=c++17", "-I", str(d), "-Wl,--no-entry", "-Wl,--export=pixels",
        "-Wl,--export=weights", "-Wl,--export=infer", "-Wl,--export-memory",
        "-Wl,--strip-all", "detail.cpp", "-o", str(target)
    ], check=True)
    return target.read_bytes(), data
