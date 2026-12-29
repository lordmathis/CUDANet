import argparse

import torch
import torchvision
from PIL import Image
from safetensors.torch import save_file
from torchvision import transforms


def predict(model, categories, image_path):
    # Mirrors the preprocessing done by the C++ example (resize 256, crop 227),
    # so both produce comparable outputs
    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(227),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    image = Image.open(image_path).convert("RGB")
    input_batch = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_batch)

    probabilities = torch.softmax(logits[0], dim=0)
    top5 = torch.topk(probabilities, 5)
    for probability, index in zip(top5.values.tolist(), top5.indices.tolist()):
        print(f"{probability:.4f} {index:4d} {categories[index]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export pretrained AlexNet weights to safetensors and optionally run prediction"
    )
    parser.add_argument(
        "-o",
        "--output",
        default="alexnet.safetensors",
        help="Path of the exported safetensors file",
    )
    parser.add_argument(
        "--image",
        help="Run prediction on this image and print the top-5 classes",
    )
    args = parser.parse_args()

    weights = torchvision.models.AlexNet_Weights.DEFAULT
    alexnet = torchvision.models.alexnet(weights=weights)
    alexnet.eval()

    save_file(alexnet.state_dict(), args.output)
    print(f"Exported weights to {args.output}")

    if args.image:
        predict(alexnet, weights.meta["categories"], args.image)
