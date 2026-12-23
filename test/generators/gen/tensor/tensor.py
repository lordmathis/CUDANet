import os

import torch

from gen.base_generator import BaseGenerator


class TensorOpsGenerator(BaseGenerator):
    def __init__(self, fixtures_path, dtypes):
        super().__init__(fixtures_path, dtypes)

    def generate(self):
        self._generate_tensor_ops(
            self.fixtures_path / "max",
            [1, 5, 128, 512, 1024],
            torch.max,
            distributions=[torch.randn, lambda size: -torch.rand(size)],
        )
        self._generate_tensor_ops(
            self.fixtures_path / "sum", [1, 5, 128, 512, 1024], torch.sum
        )

    def _generate_tensor_ops(self, save_path, sizes, torch_op, distributions=None):
        if distributions is None:
            distributions = [torch.randn]

        os.makedirs(save_path, exist_ok=True)

        i = 0
        metadata = []
        for size in sizes:
            for dtype in self.dtypes:
                for dist in distributions:
                    vector = dist(size)
                    vector_save_path = save_path / f"{i}_vector.bin"
                    self.save_tensor(vector, vector_save_path)

                    expected = torch_op(vector)
                    expected_save_path = save_path / f"{i}_expected.bin"
                    self.save_tensor(expected, expected_save_path)

                    metadata.append(
                        [
                            dtype,
                            str(size),
                            vector_save_path,
                            expected_save_path,
                        ]
                    )
                    i += 1

        self.save_metadata(metadata, save_path / "metadata.csv")
