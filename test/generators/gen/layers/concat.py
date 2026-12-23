import os

import torch

from gen.base_generator import BaseGenerator, to_torch_dtype

class ConcatLayerGenerator(BaseGenerator):

    def generate(self):
        os.makedirs(self.fixtures_path, exist_ok=True)

        shapes = [(1, 1, 1, 1), (10, 10, 3, 5), (128, 128, 3, 64), (512, 256, 16, 32)]

        i = 0
        metadata = []

        for shape in shapes:
            for dtype in self.dtypes:
                torch_dtype = to_torch_dtype(dtype)

                h, w, c_a, c_b = shape

                input_a = torch.randn(c_a, h, w, dtype=torch_dtype)
                input_a_save_path = self.fixtures_path / f"{i}_input_a.bin"
                self.save_tensor(input_a, input_a_save_path)

                input_b = torch.randn(c_b, h, w, dtype=torch_dtype)
                input_b_save_path = self.fixtures_path / f"{i}_input_b.bin"
                self.save_tensor(input_b, input_b_save_path)

                expected = torch.cat((input_a, input_b), dim=0)
                expected_save_path = self.fixtures_path / f"{i}_expected.bin"
                self.save_tensor(expected, expected_save_path)

                metadata.append([
                    dtype,
                    h,
                    w,
                    c_a,
                    c_b,
                    input_a_save_path,
                    input_b_save_path,
                    expected_save_path
                ])

                i += 1
             
        self.save_metadata(metadata, self.fixtures_path / "metadata.csv")