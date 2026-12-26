import os
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import save_file

from gen.base_generator import BaseGenerator


class SafetensorsGenerator(BaseGenerator):

    def __init__(self, fixtures_path, dtypes):
        super().__init__(fixtures_path, dtypes)

    def generate(self):
        os.makedirs(self.fixtures_path, exist_ok=True)
        self.errors_metadata = []

        errors_save_path = self.fixtures_path / "errors"
        os.makedirs(errors_save_path, exist_ok=True)

        self.generate_dtypes(errors_save_path)
        self.generate_truncated(errors_save_path)
        self.save_metadata(self.errors_metadata, errors_save_path / "metadata.csv")

        self.generate_healthy(self.fixtures_path)

    def generate_truncated(self, save_path):

        name = "TRUNC"
        exception = "Tensor data exceeds file lenght"

        model = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        ).eval()

        valid_path = Path("/tmp/valid.safetensors")
        save_file(model.state_dict(), valid_path)

        raw = valid_path.read_bytes()

        header_size = int.from_bytes(raw[:8], "little")
        truncated = raw[: 8 + header_size + 10]

        truncated_path = save_path / "truncated.safetensors"
        truncated_path.write_bytes(truncated)

        self.errors_metadata.append([name, truncated_path, exception])

    def generate_dtypes(self, save_path):
        name = "DTYPE"
        exception = "Unsupported dtype"
        i = 0

        for dtype in [torch.float64, torch.float16]:
            model = nn.Linear(3, 2, dtype=dtype).eval()
            weights_path = save_path / f"{i}_dtype.safetensors"
            save_file(model.state_dict(), weights_path)

            self.errors_metadata.append(
                [
                    name + "_" + str(dtype).removeprefix("torch."),
                    weights_path,
                    exception,
                ]
            )
            i += 1

    def generate_healthy(self, save_path):
        model = nn.Sequential(
            nn.Conv2d(3, 8, (3, 3), (2, 2)),
            nn.ReLU(),
            nn.Conv2d(8, 16, (3, 3), (2, 2)),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        ).eval()

        state_dict = model.state_dict()

        weights_path = save_path / "healthy.safetensors"
        save_file(state_dict, weights_path)

        metadata = [
            [weights_path, ";".join(state_dict.keys())]
        ]
        self.save_metadata(metadata, save_path / "metadata.csv")
