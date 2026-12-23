import os

import torch

from gen.base_generator import BaseGenerator, to_torch_dtype

class AddLayerGenerator(BaseGenerator):

    def generate(self):
        os.makedirs(self.fixtures_path, exist_ok=True)

        sizes = [1, 10, 128, 129, 512]
        i = 0
        metadata = []

        for size in sizes:
            for dtype in self.dtypes:
                torch_dtype = to_torch_dtype(dtype)

                input_a = torch.randn(size, dtype=torch_dtype)
                input_a_save_path = self.fixtures_path / f"{i}_input_a.bin"
                self.save_tensor(input_a, input_a_save_path)

                input_b = torch.randn(size, dtype=torch_dtype)
                input_b_save_path = self.fixtures_path / f"{i}_input_b.bin"
                self.save_tensor(input_b, input_b_save_path)

                expected = torch.add(input_a, input_b)
                expected_save_path = self.fixtures_path / f"{i}_expected.bin"
                self.save_tensor(expected, expected_save_path)

                metadata.append([
                    dtype,
                    size,
                    input_a_save_path,
                    input_b_save_path,
                    expected_save_path
                ])

                i += 1

        self.save_metadata(metadata, self.fixtures_path / "metadata.csv")