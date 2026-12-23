import os

import torch
import torch.nn.functional as F

from gen.base_generator import BaseGenerator, to_torch_dtype

class AvgPoolLayerGenerator(BaseGenerator):

    def generate(self):
        os.makedirs(self.fixtures_path, exist_ok=True)

        # c, h, w, (pool_h, pool_w), (stride_h, stride_w), (padding_h, padding_w)
        configs = [
            (1, 2, 2, (2, 2), (2, 2), (0, 0)),
            (1, 5, 5, (2, 2), (2, 2), (0, 0)),
            (3, 32, 32, (2, 2), (2, 2), (0, 0)),
            (3, 28, 32, (2, 2), (2, 2), (0, 0)),
            (4, 16, 16, (2, 3), (2, 2), (0, 0)),
            (3, 16, 16, (3, 3), (1, 2), (0, 0)),
            (8, 28, 28, (3, 2), (2, 1), (0, 0)),
            (2, 8, 8, (3, 3), (2, 2), (1, 1)),
            (3, 16, 16, (2, 3), (2, 2), (1, 0)),
        ]

        i = 0
        metadata = []

        for c, h, w, (pool_h, pool_w), (stride_h, stride_w), (padding_h, padding_w) in configs:
            for dtype in self.dtypes:
                torch_dtype = to_torch_dtype(dtype)

                input = torch.randn(1, c, h, w, dtype=torch_dtype)
                input_save_path = self.fixtures_path / f"{i}_input.bin"
                self.save_tensor(input.squeeze(0), input_save_path)

                expected = F.avg_pool2d(
                    input,
                    kernel_size=(pool_h, pool_w),
                    stride=(stride_h, stride_w),
                    padding=(padding_h, padding_w)
                )

                expected_save_path = self.fixtures_path / f"{i}_expected.bin"
                self.save_tensor(expected.squeeze(0), expected_save_path)

                metadata.append(
                    [
                        dtype,
                        str(h),
                        str(w),
                        str(c),
                        str(pool_h),
                        str(pool_w),
                        str(stride_h),
                        str(stride_w),  
                        str(padding_h),
                        str(padding_w),
                        input_save_path,
                        expected_save_path,
                    ]
                )
                i += 1
        self.save_metadata(metadata, self.fixtures_path / "metadata.csv")
