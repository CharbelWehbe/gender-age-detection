"""Export the trained PyTorch model to ONNX so the PC app can run it with ONNX Runtime (no PyTorch needed)."""
import numpy as np
import torch

from .model import ExportWrapper


def export_onnx(model, onnx_path, img_size=128):
    model = model.cpu().float().eval()
    wrapper = ExportWrapper(model).eval()
    dummy = torch.rand(2, 3, img_size, img_size)
    torch.onnx.export(
        wrapper, (dummy,), onnx_path,
        input_names=["face"], output_names=["p_female", "age"],
        dynamic_axes={"face": {0: "batch"}, "p_female": {0: "batch"}, "age": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    # sanity check: ONNX Runtime must give the same numbers as PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    x = torch.rand(4, 3, img_size, img_size)
    with torch.no_grad():
        p_t, a_t = wrapper(x)
    p_o, a_o = sess.run(None, {"face": x.numpy()})
    assert np.allclose(p_t.numpy(), p_o, atol=1e-4) and np.allclose(a_t.numpy(), a_o, atol=1e-2), "ONNX mismatch!"
    print(f"Exported and verified: {onnx_path}")
    return onnx_path
