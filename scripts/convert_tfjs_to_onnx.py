"""Convert a Teachable Machine TFJS image model (.zip or directory) to ONNX.

Builds an opset-13 ONNX model with BatchNormalization folded into Conv2D /
DepthwiseConv2D layers, outputs pre-softmax logits compatible with classifier.py
and Android CurrencyAnalyzer.kt, maps Teachable Machine labels to canonical
INR_<DENOM> / unknown class names, and verifies numerical equivalence against a
pure-NumPy Keras reference forward pass using ONNX Runtime.
"""

import argparse
import json
import os
import re
import struct
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Minimal pure-Python ONNX Protobuf (IR v7, Opset 13) encoder
# ---------------------------------------------------------------------------

def _varint(val: int) -> bytes:
    if val < 0:
        val &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _field_varint(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _field_bytes(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _field_str(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def _field_float(field_num: int, val: float) -> bytes:
    return _varint((field_num << 3) | 5) + struct.pack("<f", float(val))


def _unpacked_ints(field_num: int, vals: List[int]) -> bytes:
    return b"".join(_field_varint(field_num, v) for v in vals)


def _make_tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    parts = [
        _unpacked_ints(1, list(arr.shape)),  # dims
        _field_varint(2, 1),                 # data_type = FLOAT (1)
        _field_str(8, name),                 # name
        _field_bytes(9, arr.tobytes()),      # raw_data
    ]
    return b"".join(parts)


def _make_attr_int(name: str, val: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, val) + _field_varint(20, 2)


def _make_attr_ints(name: str, vals: List[int]) -> bytes:
    return _field_str(1, name) + _unpacked_ints(8, vals) + _field_varint(20, 7)


def _make_attr_float(name: str, val: float) -> bytes:
    return _field_str(1, name) + _field_float(2, val) + _field_varint(20, 1)


def _make_node(
    op_type: str,
    inputs: List[str],
    outputs: List[str],
    name: str,
    attrs: Optional[List[bytes]] = None,
) -> bytes:
    parts = [_field_str(1, x) for x in inputs]
    parts += [_field_str(2, x) for x in outputs]
    parts.append(_field_str(3, name))
    parts.append(_field_str(4, op_type))
    if attrs:
        parts += [_field_bytes(5, a) for a in attrs]
    return b"".join(parts)


def _make_value_info(name: str, dims: List[Any]) -> bytes:
    dim_msgs = []
    for d in dims:
        if isinstance(d, int):
            dim_msgs.append(_field_bytes(1, _field_varint(1, d)))
        else:
            dim_msgs.append(_field_bytes(1, _field_str(2, str(d))))
    shape_proto = b"".join(dim_msgs)
    tensor_type = _field_varint(1, 1) + _field_bytes(2, shape_proto)  # FLOAT = 1
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _make_model_proto(
    graph_name: str,
    nodes: List[bytes],
    initializers: List[bytes],
    inputs: List[bytes],
    outputs: List[bytes],
    opset_version: int = 13,
) -> bytes:
    graph_parts = (
        [_field_bytes(1, n) for n in nodes]
        + [_field_str(2, graph_name)]
        + [_field_bytes(5, init) for init in initializers]
        + [_field_bytes(11, inp) for inp in inputs]
        + [_field_bytes(12, out) for out in outputs]
    )
    graph_bytes = b"".join(graph_parts)
    opset_bytes = _field_str(1, "") + _field_varint(2, opset_version)
    model_parts = [
        _field_varint(1, 7),  # ir_version = 7
        _field_str(2, "tfjs_to_onnx_converter"),
        _field_str(3, "1.0"),
        _field_bytes(7, graph_bytes),
        _field_bytes(8, opset_bytes),
    ]
    return b"".join(model_parts)


# ---------------------------------------------------------------------------
# Label & TFJS archive loading
# ---------------------------------------------------------------------------

def map_tm_label(raw_label: str) -> str:
    """Convert Teachable Machine display labels to canonical <CURRENCY>_<DENOM>."""
    cleaned = raw_label.strip()
    if cleaned.lower() in {"unknown", "none", "background", "bg", "other"}:
        return "unknown"
    if re.match(r"^[A-Z]{3}_\d+$", cleaned):
        return cleaned
    m = re.search(r"(\d+)", cleaned)
    if m:
        return f"INR_{m.group(1)}"
    return cleaned.lower().replace(" ", "_")


def load_tfjs_archive(source_path: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]:
    """Load metadata.json, model.json, and float32 weights from a zip or directory."""
    if os.path.isfile(source_path) and source_path.lower().endswith(".zip"):
        with zipfile.ZipFile(source_path, "r") as zf:
            metadata = json.loads(zf.read("metadata.json").decode("utf-8"))
            model_json = json.loads(zf.read("model.json").decode("utf-8"))
            raw_bin = zf.read("weights.bin")
    else:
        with open(os.path.join(source_path, "metadata.json"), "r", encoding="utf-8") as f:
            metadata = json.load(f)
        with open(os.path.join(source_path, "model.json"), "r", encoding="utf-8") as f:
            model_json = json.load(f)
        with open(os.path.join(source_path, "weights.bin"), "rb") as f:
            raw_bin = f.read()

    weights: Dict[str, np.ndarray] = {}
    offset = 0
    for group in model_json["weightsManifest"]:
        for spec in group["weights"]:
            shape = tuple(spec["shape"])
            count = int(np.prod(shape))
            byte_len = count * 4
            arr = np.frombuffer(raw_bin, dtype="<f4", count=count, offset=offset).reshape(shape).copy()
            offset += byte_len
            weights[spec["name"]] = arr

    if offset != len(raw_bin):
        raise ValueError(f"Weight byte mismatch: parsed {offset} bytes, archive has {len(raw_bin)} bytes.")

    return metadata, model_json, weights


def _flatten_tm_layers(model_json: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract backbone Functional model layers and classifier head layers."""
    top_layers = model_json["modelTopology"]["config"]["layers"]
    seq1 = top_layers[0]["config"]["layers"]
    backbone_model = seq1[0]["config"]["layers"]
    head_layers = top_layers[1]["config"]["layers"]
    return backbone_model, head_layers


# ---------------------------------------------------------------------------
# Pure-NumPy reference evaluator (NHWC) for numerical verification
# ---------------------------------------------------------------------------

def _np_conv2d(x: np.ndarray, w: np.ndarray, b: Optional[np.ndarray], strides: List[int], pads: List[int]) -> np.ndarray:
    pt, pl, pb, pr = pads
    if pt or pl or pb or pr:
        x = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant")
    N, H, W, C_in = x.shape
    kH, kW, _, C_out = w.shape
    sH, sW = strides
    oH = (H - kH) // sH + 1
    oW = (W - kW) // sW + 1
    out = np.zeros((N, oH, oW, C_out), dtype=np.float32)
    w_flat = w.reshape(kH * kW * C_in, C_out)
    for oy in range(oH):
        iy = oy * sH
        for ox in range(oW):
            ix = ox * sW
            patch = x[:, iy:iy + kH, ix:ix + kW, :].reshape(N, kH * kW * C_in)
            out[:, oy, ox, :] = patch @ w_flat
    if b is not None:
        out += b
    return out


def _np_depthwise_conv2d(x: np.ndarray, w: np.ndarray, b: Optional[np.ndarray], strides: List[int], pads: List[int]) -> np.ndarray:
    pt, pl, pb, pr = pads
    if pt or pl or pb or pr:
        x = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant")
    N, H, W, C = x.shape
    kH, kW, _, _ = w.shape
    sH, sW = strides
    oH = (H - kH) // sH + 1
    oW = (W - kW) // sW + 1
    out = np.zeros((N, oH, oW, C), dtype=np.float32)
    for ky in range(kH):
        for kx in range(kW):
            out += x[:, ky:ky + oH * sH:sH, kx:kx + oW * sW:sW, :] * w[ky, kx, :, 0]
    if b is not None:
        out += b
    return out


def _compute_same_pads(h: int, w: int, kh: int, kw: int, sh: int, sw: int) -> List[int]:
    oh = (h + sh - 1) // sh
    ow = (w + sw - 1) // sw
    ptot = max((oh - 1) * sh + kh - h, 0)
    wtot = max((ow - 1) * sw + kw - w, 0)
    pt = ptot // 2
    pl = wtot // 2
    return [pt, pl, ptot - pt, wtot - pl]


def evaluate_numpy_reference(
    model_json: Dict[str, Any],
    weights: Dict[str, np.ndarray],
    x_nchw: np.ndarray,
) -> np.ndarray:
    """Run exact unfolded Keras forward pass in NumPy (returning pre-softmax logits)."""
    backbone_layers, head_layers = _flatten_tm_layers(model_json)
    tensors: Dict[str, np.ndarray] = {}
    x_nhwc = np.transpose(x_nchw, (0, 2, 3, 1)).astype(np.float32)

    last_tensor_name = None
    for layer in backbone_layers:
        cn = layer["class_name"]
        cfg = layer["config"]
        name = layer["name"]
        if cn == "InputLayer":
            tensors[name] = x_nhwc
            last_tensor_name = name
            continue

        inbound = layer["inbound_nodes"][0]
        if cn == "Add":
            t0 = tensors[inbound[0][0]]
            t1 = tensors[inbound[1][0]]
            tensors[name] = t0 + t1
        else:
            x = tensors[inbound[0][0]]
            if cn == "ZeroPadding2D":
                (pt, pb), (pl, pr) = cfg["padding"]
                tensors[name] = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant")
            elif cn == "Conv2D":
                w = weights[f"{name}/kernel"]
                b = weights.get(f"{name}/bias")
                sh, sw = cfg["strides"]
                kh, kw = cfg["kernel_size"]
                pads = _compute_same_pads(x.shape[1], x.shape[2], kh, kw, sh, sw) if cfg["padding"] == "same" else [0, 0, 0, 0]
                tensors[name] = _np_conv2d(x, w, b, [sh, sw], pads)
            elif cn == "DepthwiseConv2D":
                w = weights[f"{name}/depthwise_kernel"]
                b = weights.get(f"{name}/bias")
                sh, sw = cfg["strides"]
                kh, kw = cfg["kernel_size"]
                pads = _compute_same_pads(x.shape[1], x.shape[2], kh, kw, sh, sw) if cfg["padding"] == "same" else [0, 0, 0, 0]
                tensors[name] = _np_depthwise_conv2d(x, w, b, [sh, sw], pads)
            elif cn == "BatchNormalization":
                eps = float(cfg.get("epsilon", 0.001))
                gamma = weights[f"{name}/gamma"]
                beta = weights[f"{name}/beta"]
                mean = weights[f"{name}/moving_mean"]
                var = weights[f"{name}/moving_variance"]
                tensors[name] = gamma * (x - mean) / np.sqrt(var + eps) + beta
            elif cn == "ReLU":
                max_v = cfg.get("max_value")
                out = np.maximum(x, 0.0)
                if max_v is not None:
                    out = np.minimum(out, float(max_v))
                tensors[name] = out
            else:
                raise ValueError(f"Unsupported backbone layer: {cn}")
        last_tensor_name = name

    # GlobalAveragePooling2D
    feat = np.mean(tensors[last_tensor_name], axis=(1, 2))

    # Classifier head (returning pre-softmax logits)
    for layer in head_layers:
        cn = layer["class_name"]
        cfg = layer["config"]
        name = cfg["name"]
        if cn != "Dense":
            raise ValueError(f"Unsupported head layer: {cn}")
        w = weights[f"{name}/kernel"]
        b = weights.get(f"{name}/bias")
        feat = feat @ w
        if b is not None:
            feat = feat + b
        act = cfg.get("activation", "linear")
        if act == "relu":
            feat = np.maximum(feat, 0.0)
        elif act in ("softmax", "linear"):
            pass
        else:
            raise ValueError(f"Unsupported Dense activation: {act}")

    return feat


# ---------------------------------------------------------------------------
# TFJS -> ONNX Converter
# ---------------------------------------------------------------------------

def convert_tfjs_to_onnx(
    source_path: str,
    onnx_out_path: str,
    classes_out_path: str,
    verify: bool = True,
) -> List[str]:
    metadata, model_json, weights = load_tfjs_archive(source_path)
    img_size = int(metadata.get("imageSize", 224))
    raw_labels = metadata.get("labels", [])
    canonical_classes = [map_tm_label(lbl) for lbl in raw_labels]

    backbone_layers, head_layers = _flatten_tm_layers(model_json)

    # Track spatial dimensions (H, W) per Keras layer name to calculate SAME padding statically
    spatial_shapes: Dict[str, Tuple[int, int]] = {}
    # Map Keras layer name -> ONNX tensor name (folded layers alias to previous tensor)
    onnx_tensor_of: Dict[str, str] = {}
    pending_pads: Dict[str, Tuple[str, List[int]]] = {}  # ZeroPadding2D name -> (src_layer_name, [pt, pl, pb, pr])

    nodes: List[bytes] = []
    initializers: List[bytes] = []

    # Constant scalars for ReLU6 Clip(0, 6)
    initializers.append(_make_tensor_proto("clip_min_0", np.array(0.0, dtype=np.float32)))
    initializers.append(_make_tensor_proto("clip_max_6", np.array(6.0, dtype=np.float32)))

    # Index layers for lookahead Conv+BN folding
    idx = 0
    last_onnx_tensor = "input"

    while idx < len(backbone_layers):
        layer = backbone_layers[idx]
        cn = layer["class_name"]
        cfg = layer["config"]
        name = layer["name"]

        if cn == "InputLayer":
            onnx_tensor_of[name] = "input"
            spatial_shapes[name] = (img_size, img_size)
            last_onnx_tensor = "input"
            idx += 1
            continue

        inbound = layer["inbound_nodes"][0]

        if cn == "ZeroPadding2D":
            src_name = inbound[0][0]
            (pt, pb), (pl, pr) = cfg["padding"]
            pending_pads[name] = (src_name, [pt, pl, pb, pr])
            sh, sw = spatial_shapes[src_name]
            spatial_shapes[name] = (sh + pt + pb, sw + pl + pr)
            onnx_tensor_of[name] = onnx_tensor_of[src_name]
            idx += 1
            continue

        if cn in ("Conv2D", "DepthwiseConv2D"):
            src_name = inbound[0][0]
            if src_name in pending_pads:
                real_src_name, explicit_pads = pending_pads[src_name]
                in_tensor = onnx_tensor_of[real_src_name]
                in_h, in_w = spatial_shapes[real_src_name]
            else:
                explicit_pads = None
                in_tensor = onnx_tensor_of[src_name]
                in_h, in_w = spatial_shapes[src_name]

            sh, sw = cfg["strides"]
            kh, kw = cfg["kernel_size"]

            if explicit_pads is not None:
                pads = explicit_pads
            elif cfg["padding"] == "same":
                pads = _compute_same_pads(in_h, in_w, kh, kw, sh, sw)
            else:
                pads = [0, 0, 0, 0]

            out_h = (in_h + pads[0] + pads[2] - kh) // sh + 1
            out_w = (in_w + pads[1] + pads[3] - kw) // sw + 1

            if cn == "Conv2D":
                w_keras = weights[f"{name}/kernel"]
                b_keras = weights.get(f"{name}/bias")
                group = 1
            else:
                w_keras = weights[f"{name}/depthwise_kernel"]
                b_keras = weights.get(f"{name}/bias")
                group = w_keras.shape[2]

            # Look ahead: fold immediately following BatchNormalization into Conv weights + bias
            folded_bn_name = None
            if idx + 1 < len(backbone_layers) and backbone_layers[idx + 1]["class_name"] == "BatchNormalization":
                bn_layer = backbone_layers[idx + 1]
                bn_inbound = bn_layer["inbound_nodes"][0][0][0]
                if bn_inbound == name:
                    folded_bn_name = bn_layer["name"]
                    bn_cfg = bn_layer["config"]
                    eps = float(bn_cfg.get("epsilon", 0.001))
                    gamma = weights[f"{folded_bn_name}/gamma"]
                    beta = weights[f"{folded_bn_name}/beta"]
                    mean = weights[f"{folded_bn_name}/moving_mean"]
                    var = weights[f"{folded_bn_name}/moving_variance"]
                    scale = gamma / np.sqrt(var + eps)

                    if cn == "Conv2D":
                        w_folded = w_keras * scale[None, None, None, :]
                        w_onnx = np.transpose(w_folded, (3, 2, 0, 1))
                    else:
                        w_folded = w_keras * scale[None, None, :, None]
                        w_onnx = np.transpose(w_folded, (2, 3, 0, 1))

                    if b_keras is not None:
                        b_onnx = (b_keras - mean) * scale + beta
                    else:
                        b_onnx = beta - mean * scale
            else:
                if cn == "Conv2D":
                    w_onnx = np.transpose(w_keras, (3, 2, 0, 1))
                else:
                    w_onnx = np.transpose(w_keras, (2, 3, 0, 1))
                b_onnx = b_keras

            w_name = f"{name}_W"
            initializers.append(_make_tensor_proto(w_name, w_onnx))
            conv_inputs = [in_tensor, w_name]
            if b_onnx is not None:
                b_name = f"{name}_B"
                initializers.append(_make_tensor_proto(b_name, b_onnx))
                conv_inputs.append(b_name)

            out_tensor = folded_bn_name if folded_bn_name else name
            attrs = [
                _make_attr_ints("kernel_shape", [kh, kw]),
                _make_attr_ints("strides", [sh, sw]),
                _make_attr_ints("pads", pads),
                _make_attr_int("group", group),
            ]
            nodes.append(_make_node("Conv", conv_inputs, [out_tensor], name, attrs))

            spatial_shapes[name] = (out_h, out_w)
            onnx_tensor_of[name] = out_tensor
            last_onnx_tensor = out_tensor

            if folded_bn_name:
                spatial_shapes[folded_bn_name] = (out_h, out_w)
                onnx_tensor_of[folded_bn_name] = out_tensor
                idx += 2
            else:
                idx += 1
            continue

        if cn == "ReLU":
            src_name = inbound[0][0]
            in_tensor = onnx_tensor_of[src_name]
            max_v = cfg.get("max_value")
            if max_v is not None and float(max_v) == 6.0:
                nodes.append(_make_node("Clip", [in_tensor, "clip_min_0", "clip_max_6"], [name], name))
            elif max_v is None:
                nodes.append(_make_node("Relu", [in_tensor], [name], name))
            else:
                max_name = f"{name}_clip_max"
                initializers.append(_make_tensor_proto(max_name, np.array(float(max_v), dtype=np.float32)))
                nodes.append(_make_node("Clip", [in_tensor, "clip_min_0", max_name], [name], name))
            spatial_shapes[name] = spatial_shapes[src_name]
            onnx_tensor_of[name] = name
            last_onnx_tensor = name
            idx += 1
            continue

        if cn == "Add":
            src0 = inbound[0][0]
            src1 = inbound[1][0]
            nodes.append(_make_node("Add", [onnx_tensor_of[src0], onnx_tensor_of[src1]], [name], name))
            spatial_shapes[name] = spatial_shapes[src0]
            onnx_tensor_of[name] = name
            last_onnx_tensor = name
            idx += 1
            continue

        raise ValueError(f"Unsupported layer in ONNX export: {cn} ({name})")

    # GlobalAveragePooling2D -> Flatten
    gap_out = "global_avg_pool_out"
    nodes.append(_make_node("GlobalAveragePool", [last_onnx_tensor], [gap_out], "GlobalAveragePool"))
    flat_out = "flatten_out"
    nodes.append(_make_node("Flatten", [gap_out], [flat_out], "Flatten", [_make_attr_int("axis", 1)]))
    cur = flat_out

    # Classifier head Dense layers (outputting pre-softmax logits)
    for h_idx, layer in enumerate(head_layers):
        cn = layer["class_name"]
        cfg = layer["config"]
        name = cfg["name"]
        if cn != "Dense":
            raise ValueError(f"Unsupported head layer: {cn}")

        w = weights[f"{name}/kernel"]
        b = weights.get(f"{name}/bias")
        w_name = f"{name}_W"
        initializers.append(_make_tensor_proto(w_name, w))

        gemm_inputs = [cur, w_name]
        if b is not None:
            b_name = f"{name}_B"
            initializers.append(_make_tensor_proto(b_name, b))
            gemm_inputs.append(b_name)

        is_last = h_idx == len(head_layers) - 1
        act = cfg.get("activation", "linear")
        gemm_out = "output" if (is_last and act in ("softmax", "linear")) else f"{name}_gemm"
        nodes.append(_make_node("Gemm", gemm_inputs, [gemm_out], name, [
            _make_attr_float("alpha", 1.0),
            _make_attr_float("beta", 1.0),
            _make_attr_int("transA", 0),
            _make_attr_int("transB", 0),
        ]))
        cur = gemm_out

        if act == "relu":
            relu_out = "output" if is_last else f"{name}_relu"
            nodes.append(_make_node("Relu", [cur], [relu_out], f"{name}_Relu"))
            cur = relu_out
        elif act in ("softmax", "linear"):
            # Intentionally emit raw pre-softmax logits to match classifier.py and CurrencyAnalyzer.kt
            pass
        else:
            raise ValueError(f"Unsupported head activation: {act}")

    num_classes = len(canonical_classes)
    model_bytes = _make_model_proto(
        graph_name="teachable_machine_mobilenetv2",
        nodes=nodes,
        initializers=initializers,
        inputs=[_make_value_info("input", ["batch_size", 3, img_size, img_size])],
        outputs=[_make_value_info("output", ["batch_size", num_classes])],
        opset_version=13,
    )

    os.makedirs(os.path.dirname(os.path.abspath(onnx_out_path)), exist_ok=True)
    with open(onnx_out_path, "wb") as f:
        f.write(model_bytes)

    os.makedirs(os.path.dirname(os.path.abspath(classes_out_path)), exist_ok=True)
    with open(classes_out_path, "w", encoding="utf-8") as f:
        json.dump(canonical_classes, f)

    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_out_path, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

        # Deterministic synthetic pattern in [-1, 1] without np.random DLL dependency
        grid = np.linspace(-1.0, 1.0, 3 * img_size * img_size, dtype=np.float32)
        test_x = np.sin(grid * 17.0).reshape(1, 3, img_size, img_size)

        ort_logits = sess.run([out_name], {inp_name: test_x})[0]
        ref_logits = evaluate_numpy_reference(model_json, weights, test_x)
        max_diff = float(np.max(np.abs(ort_logits - ref_logits)))
        print(f"Verified ONNX vs NumPy reference: max_abs_diff = {max_diff:.2e}")
        if max_diff > 1e-4:
            raise AssertionError(f"ONNX numerical mismatch: max_abs_diff={max_diff}")

    return canonical_classes


def main():
    parser = argparse.ArgumentParser(description="Convert Teachable Machine TFJS model zip to ONNX.")
    parser.add_argument("--input", default="tm-my-image-model.zip", help="Path to TFJS model zip or directory")
    parser.add_argument("--onnx-out", default="models/classifier.onnx", help="Output ONNX path")
    parser.add_argument("--classes-out", default="models/classes.json", help="Output classes.json path")
    parser.add_argument("--no-verify", action="store_true", help="Skip ONNX Runtime numerical verification")
    args = parser.parse_args()

    classes = convert_tfjs_to_onnx(
        source_path=args.input,
        onnx_out_path=args.onnx_out,
        classes_out_path=args.classes_out,
        verify=not args.no_verify,
    )
    print(f"Exported ONNX model to {args.onnx_out}")
    print(f"Exported class mapping ({len(classes)} classes) to {args.classes_out}: {classes}")


if __name__ == "__main__":
    main()
