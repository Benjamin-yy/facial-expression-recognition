"""把 ONNX 中较大的 float32 权重存成 float16, 并在图开头插入 Cast(->float32)。计算仍是 fp32 (浏览器 wasm 兼容), 文件体积约减半。
python src/onnx_fp16_storage.py in.onnx out.onnx"""
import sys, numpy as np, onnx
from onnx import numpy_helper, helper, TensorProto
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src); g = m.graph; casts = []; keep = []
for init in g.initializer:
    a = numpy_helper.to_array(init)
    if a.dtype == np.float32 and a.size >= 256:
        h = numpy_helper.from_array(a.astype(np.float16), init.name + "__fp16"); keep.append(h)
        casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name="cast_" + init.name))
    else:
        keep.append(init)
del g.initializer[:]; g.initializer.extend(keep)
nodes = list(g.node); del g.node[:]; g.node.extend(casts + nodes)
onnx.checker.check_model(m); onnx.save(m, dst)
import onnxruntime as ort, os
s1, s2 = ort.InferenceSession(src), ort.InferenceSession(dst)
feeds = {i.name: np.random.randn(*[d.dim_value if d.dim_value > 0 else 2 for d in i.type.tensor_type.shape.dim]).astype(np.float32) for i in s1.get_inputs()}
o1, o2 = s1.run(None, feeds)[0], s2.run(None, feeds)[0]
print("size MB", os.path.getsize(src) / 1e6, "->", os.path.getsize(dst) / 1e6, " max abs diff", float(np.abs(o1 - o2).max()))
