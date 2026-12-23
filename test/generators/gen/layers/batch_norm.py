import os

import torch
import torch.nn.functional as F

from gen.base_generator import BaseGenerator, to_torch_dtype

class BatchNormLayerGenerator(BaseGenerator):

    def generate(self):
        os.makedirs(self.fixtures_path, exist_ok=True)

        # c, h, w, epsilon
        configs = [
            (1, 1, 1, 1e-5),
            (1, 5, 5, 1e-5),
            (3, 32, 32, 1e-5),
            (3, 28, 32, 1e-5),
            (8, 16, 16, 1e-5),
            (4, 8, 12, 1e-3),
        ]

        i = 0
        metadata = []

        for c, h, w, epsilon in configs:
            for dtype in self.dtypes:
                torch_dtype = to_torch_dtype(dtype)

                input = torch.randn(1, c, h, w, dtype=torch_dtype)
                input_save_path = self.fixtures_path / f"{i}_input.bin"
                self.save_tensor(input.squeeze(0), input_save_path)

                weights = torch.randn(c, dtype=torch_dtype)
                weights_save_path = self.fixtures_path / f"{i}_weights.bin"
                self.save_tensor(weights, weights_save_path)

                biases = torch.randn(c, dtype=torch_dtype)
                biases_save_path = self.fixtures_path / f"{i}_biases.bin"
                self.save_tensor(biases, biases_save_path)

                running_mean = torch.randn(c, dtype=torch_dtype)
                running_mean_save_path = self.fixtures_path / f"{i}_running_mean.bin"
                self.save_tensor(running_mean, running_mean_save_path)

                running_var = torch.rand(c, dtype=torch_dtype)
                running_var_save_path = self.fixtures_path / f"{i}_running_var.bin"
                self.save_tensor(running_var, running_var_save_path)

                expected = F.batch_norm(
                    input,
                    running_mean,
                    running_var,
                    weights,
                    biases,
                    eps=epsilon
                )
                expected_save_path = self.fixtures_path / f"{i}_expected.bin"
                self.save_tensor(expected.squeeze(0), expected_save_path)

                metadata.append([
                    dtype,
                    str(c),
                    str(h),
                    str(w),
                    str(epsilon),
                    weights_save_path,
                    biases_save_path,
                    running_mean_save_path,
                    running_var_save_path,
                    input_save_path,
                    expected_save_path
                ])

                i += 1

        self.save_metadata(metadata, self.fixtures_path / "metadata.csv")

