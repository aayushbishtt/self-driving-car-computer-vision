"""How big and how fast each steering model is, on THIS machine.

Weights are random: size and speed do not depend on training, so no checkpoint or dataset is needed.
Run from the project root:
    python model_training/train_steering_transformer/benchmark.py                 # CPU
    python model_training/train_steering_transformer/benchmark.py --device mps     # Apple GPU
    python model_training/train_steering_transformer/benchmark.py --device cuda

Latency is for ONE frame (batch size 1), which is how the live demo calls the model.
FLOPs are counted by PyTorch's FlopCounterMode (1 multiply-add = 2 FLOPs).
For the temporal models there are two rows: "full window" encodes all T frames for every
prediction; "streaming" encodes only the new frame and reuses the vectors of the previous
T-1 frames, which is how it would run in a car.
"""
import argparse
import contextlib
import os
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformer_models import ARCHS, FRAME_SHAPE, TEMPORAL_ARCHS, build_model  # noqa: E402


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def latency_ms(fn, device, runs):
    with torch.no_grad():
        for _ in range(10):
            fn()
        sync(device)
        t0 = time.perf_counter()
        for _ in range(runs):
            fn()
        sync(device)
    return (time.perf_counter() - t0) / runs * 1000


def count_flops(model, fn):
    # Train mode + plain math attention, so no fused kernel hides work from the counter
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        math_attention = sdpa_kernel(SDPBackend.MATH)
    except ImportError:
        math_attention = contextlib.nullcontext()
    model.train()
    with torch.no_grad(), math_attention, FlopCounterMode(display=False) as counter:
        fn()
    model.eval()
    return counter.get_total_flops()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--backbone", default="deit_tiny_patch16_224")
    p.add_argument("--img-size", type=int, nargs=2, default=[128, 384])
    args = p.parse_args()
    device = torch.device(args.device)

    print(f"Device: {device}, PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads\n")
    print(f"{'model':<34}{'params':>12}{'GFLOPs/frame':>14}{'ms/frame':>11}")
    print("-" * 71)
    for arch in ARCHS:
        try:
            model = build_model(arch, seq_len=args.seq_len, backbone=args.backbone,
                                img_size=args.img_size, pretrained=False).eval()
        except ImportError as e:
            print(f"{arch:<34}skipped ({e}; pip install timm)")
            continue
        params = sum(q.numel() for q in model.parameters())
        shape = (1, args.seq_len, *FRAME_SHAPE) if arch in TEMPORAL_ARCHS else (1, *FRAME_SHAPE)
        x = torch.randn(shape)
        flops = count_flops(model, lambda: model(x))
        model.to(device)
        x = x.to(device)
        name = f"{arch} (full window, T={args.seq_len})" if arch in TEMPORAL_ARCHS else arch
        ms = latency_ms(lambda: model(x), device, args.runs)
        print(f"{name:<34}{params:>12,}{flops / 1e9:>14.3f}{ms:>11.2f}")

        if arch in TEMPORAL_ARCHS:
            frame = x[:, -1]
            with torch.no_grad():
                past = model.embed(x[0, :-1]).unsqueeze(0)  # vectors of the previous T-1 frames

            def step():
                return model.predict_from_embeddings(torch.cat([past, model.embed(frame).unsqueeze(1)], 1))
            model.cpu()
            flops = count_flops(model, lambda: model.predict_from_embeddings(
                torch.cat([past.cpu(), model.embed(frame.cpu()).unsqueeze(1)], 1)))
            model.to(device)
            ms = latency_ms(step, device, args.runs)
            print(f"{arch + ' (streaming)':<34}{params:>12,}{flops / 1e9:>14.3f}{ms:>11.2f}")
    print("\nFor scale: the lane model in the demo (YOLO11m-seg) is about 123 GFLOPs per frame.")


if __name__ == "__main__":
    main()
