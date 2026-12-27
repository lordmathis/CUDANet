import os
from collections import OrderedDict

import torch
from torch import nn
from safetensors.torch import save_file

from gen.base_generator import BaseGenerator


class ModelGenerator(BaseGenerator):

    def __init__(self, fixtures_path, dtypes):
        super().__init__(fixtures_path, dtypes)

    def generate(self):
        os.makedirs(self.fixtures_path, exist_ok=True)

        model = nn.Sequential(
            OrderedDict([
                ("conv1", nn.Conv2d(1, 8, (3, 3), (1, 1), (1, 1))),
                ("bn1", nn.BatchNorm2d(8)),
                ("relu1", nn.ReLU()),
                ("conv2", nn.Conv2d(8, 16, (3, 3), (2, 2), (1, 1))),
                ("bn2", nn.BatchNorm2d(16)),
                ("relu2", nn.ReLU()),
                ("flatten", nn.Flatten()),
                ("fc1", nn.Linear(16 * 14 * 14, 128)),
                ("relu3", nn.ReLU()),
                ("fc2", nn.Linear(128, 10)),
            ])
        ).eval()

        model(torch.randn(1, 1, 28, 28))

        for _, param in model.named_parameters():
            nn.init.normal_(param, std=0.1)

        for name, buffer in model.named_buffers():
            if name.endswith("running_mean"):
                nn.init.normal_(buffer)
            elif name.endswith("running_var"):
                nn.init.uniform_(buffer, 0.5, 1.5)

        state_dict = model.state_dict()

        weights_path = self.fixtures_path / "model.safetensors"
        save_file(state_dict, weights_path)
