import os
import sys
import torch
import onnx
from onnxsim import simplify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ADAFACE_DIR = os.path.join(BASE_DIR, "AdaFace")
SFAS_DIR = os.path.join(BASE_DIR, "Silent-Face-Anti-Spoofing")

if os.path.isdir(ADAFACE_DIR):
    sys.path.append(ADAFACE_DIR)
if os.path.isdir(SFAS_DIR):
    sys.path.append(SFAS_DIR)

from net import build_model

OUTPUT_DIR = r"C:\kyc-stack\adaface-windows\models"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class AdaFaceEmbeddingWrapper(torch.nn.Module):
    """Wraps AdaFace Backbone to emit only the normalized-ready embedding tensor."""

    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb, _ = self.backbone(x)
        return emb


def export_adaface(ckpt_path: str, arch: str = "ir_50"):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"AdaFace checkpoint not found: {ckpt_path}")

    print(f"[1/2] Exporting AdaFace ({arch}) to ONNX...")
    backbone = build_model(arch)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    state_dict = {
        k.replace("model.", ""): v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith("model.")
    }
    backbone.load_state_dict(state_dict)
    backbone.eval()
    model = AdaFaceEmbeddingWrapper(backbone).eval()

    dummy_input = torch.randn(1, 3, 112, 112, dtype=torch.float32)
    raw_onnx = os.path.join(OUTPUT_DIR, "adaface_raw.onnx")
    final_onnx = os.path.join(OUTPUT_DIR, f"adaface_{arch}_webface4m.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        raw_onnx,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
    )

    model_simp, check = simplify(onnx.load(raw_onnx))
    assert check, "AdaFace ONNX simplification failed!"
    onnx.save(model_simp, final_onnx)
    os.remove(raw_onnx)
    print(f"SUCCESS -> {final_onnx}")


def export_minifasnet(pth_path: str):
    if not os.path.isdir(SFAS_DIR):
        raise FileNotFoundError(
            f"Silent-Face-Anti-Spoofing repository not found at {SFAS_DIR}. "
            "Clone it into export_tools/Silent-Face-Anti-Spoofing before exporting MiniFASNetV2."
        )
    if not os.path.isfile(pth_path):
        raise FileNotFoundError(f"MiniFASNetV2 weights not found: {pth_path}")

    from src.model_lib.MiniFASNet import MiniFASNetV2

    print("[2/2] Exporting MiniFASNetV2 to ONNX...")
    model = MiniFASNetV2(conv6_kernel=(5, 5), num_classes=3)
    state_dict = torch.load(pth_path, map_location="cpu", weights_only=False)

    clean_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict)
    model.eval()

    dummy_input = torch.randn(1, 3, 80, 80, dtype=torch.float32)
    raw_onnx = os.path.join(OUTPUT_DIR, "minifas_raw.onnx")
    final_onnx = os.path.join(OUTPUT_DIR, "minifasnet_v2_80x80.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        raw_onnx,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    model_simp, check = simplify(onnx.load(raw_onnx))
    assert check, "MiniFASNet ONNX simplification failed!"
    onnx.save(model_simp, final_onnx)
    os.remove(raw_onnx)
    print(f"SUCCESS -> {final_onnx}")


if __name__ == "__main__":
    export_adaface(os.path.join(BASE_DIR, "weights", "adaface_ir50_webface4m.ckpt"), arch="ir_50")
    export_minifasnet(os.path.join(BASE_DIR, "weights", "2.7_80x80_MiniFASNetV2.pth"))
