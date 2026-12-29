import torch
from pathlib import Path

from safetensors.torch import save_file
from torchvision.models.inception import (
    BasicConv2d,
    InceptionA,
    InceptionB,
    InceptionC,
    InceptionD,
    InceptionE,
)

FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures"

BLOCKS = [
    ("basic_conv2d", lambda: BasicConv2d(3, 32, kernel_size=3, stride=2, padding=0), (3, 4, 4)),
    ("inception_a", lambda: InceptionA(3, 6), (3, 4, 4)),
    ("inception_b", lambda: InceptionB(3), (3, 4, 4)),
    ("inception_c", lambda: InceptionC(3, 64), (3, 4, 4)),
    ("inception_d", lambda: InceptionD(3), (3, 4, 4)),
    ("inception_e", lambda: InceptionE(3), (3, 4, 4)),
]


@torch.no_grad()
def init_weights(block):
    for module in block.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.BatchNorm2d)):
            torch.nn.init.normal_(module.weight, std=0.1)
            if module.bias is not None:
                torch.nn.init.normal_(module.bias, std=0.1)
            if isinstance(module, torch.nn.BatchNorm2d):
                torch.nn.init.normal_(module.running_mean)
                torch.nn.init.uniform_(module.running_var, 0.5, 1.5)


def save_tensor(tensor, path):
    tensor.detach().cpu().contiguous().numpy().tofile(path)


def main():
    torch.manual_seed(42)

    for name, build_block, input_shape in BLOCKS:
        block_dir = FIXTURES_PATH / name
        block_dir.mkdir(parents=True, exist_ok=True)

        block = build_block().eval()
        init_weights(block)

        save_file(block.state_dict(), block_dir / "weights.safetensors")

        input = torch.randn(1, *input_shape)
        save_tensor(input.squeeze(0), block_dir / "input.bin")

        with torch.no_grad():
            expected = block(input)
        save_tensor(expected.squeeze(0), block_dir / "expected.bin")

        print(f"[{name}] -> {block_dir}")


if __name__ == "__main__":
    main()
