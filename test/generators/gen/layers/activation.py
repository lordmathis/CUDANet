import os

import torch

from gen.base_generator import BaseGenerator, to_torch_dtype

class ActivationLayerGenerator(BaseGenerator):

    def generate(self):
        os.makedirs(self.fixtures_path, exist_ok=True)

        sizes = [1, 10, 128, 129, 512]
        activation_types = ["sigmoid", "relu", "softmax"]
        i = 0
        metadata = []

        for size in sizes:
            for dtype in self.dtypes:
                torch_dtype = to_torch_dtype(dtype)

                for a_type in activation_types:
                    distributions = [torch.randn]
                    if a_type == "softmax":
                        distributions.append(lambda n: -torch.rand(n))

                    for dist in distributions:
                        input = dist(size).to(torch_dtype)
                        input_save_path = self.fixtures_path / f"{i}_input.bin"
                        self.save_tensor(input, input_save_path)

                        if a_type == "sigmoid":
                            expected = torch.nn.functional.sigmoid(input)
                        elif a_type == "relu":
                            expected = torch.nn.functional.relu(input)
                        elif a_type == "softmax":
                            expected = torch.nn.functional.softmax(input, dim=0)

                        expected_save_path = self.fixtures_path / f"{i}_expected.bin"
                        self.save_tensor(expected, expected_save_path)

                        metadata.append([
                            dtype,
                            a_type,
                            size,
                            input_save_path,
                            expected_save_path
                        ])

                        i += 1

        self.save_metadata(metadata, self.fixtures_path / "metadata.csv")