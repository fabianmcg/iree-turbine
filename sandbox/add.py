import argparse
import torch
import torch.nn as nn
from typing import Optional, Sequence

from util import compile_and_run, torch_types

torch.set_default_device("cuda")

def run(
    input_shape: tuple[int, ...],
    dtype: torch.dtype,
    num_its: int,
    torch_compile: bool,
):
    class Add(nn.Module):
        def forward(self, a, b, c):
            return a + b + c
    print("*" * 80, flush=True)
    print(f"Add", flush=True)
    print(
        f"\tinput_shape={input_shape}", flush=True
    )
    print(f"\tdtypes={dtype}", flush=True)
    print(f"\tnum_its={num_its}, torch_compile={torch_compile}", flush=True)

    # Get the sample args and model.
    device = torch.get_default_device()
    print(device)
    args = [torch.randn(input_shape, dtype=dtype, device=device) for _ in range(3)]

    print("\n" + ("=" * 40), flush=True)
    print("Inputs:", flush=True)
    for i, arg in enumerate(args):
        print(
            f"\tInput[0]: shape={arg.shape}, strides={arg.stride()}, dtype={arg.dtype}",
            flush=True,
        )
    model = Add()
    compile_and_run(model, device, args, num_its=num_its, torch_compile=torch_compile)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shape",
        "-s",
        metavar="<shape>",
        nargs="+",
        type=int,
        default=(),
        help="shape",
    )
    parser.add_argument(
        "--dtype", "-t", type=str, default="f16", choices=torch_types.keys()
    )
    parser.add_argument(
        "--num-its",
        "-i",
        metavar="<num its>",
        type=int,
        default=10,
        help="number of iterations to execute",
    )
    parser.add_argument("-c", action="store_true", help="whether to use torch compile")
    args = parser.parse_args()
    run(
        input_shape=tuple(args.shape),
        dtype=torch_types[args.dtype],
        num_its=args.num_its,
        torch_compile=args.c,
    )


if __name__ == "__main__":
    main()
