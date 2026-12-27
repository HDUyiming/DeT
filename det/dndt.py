# Noise model adapted from unprocess.py. Copyright 2019 The Google Research Authors.
# Modified for DNDT. See licenses/Apache-2.0.txt.

import argparse
import math
import random
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as TF


def _images(directory):
    return sorted(
        p
        for p in directory.glob("*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.is_file()
    )


def _coefficient(low, high):
    # Eq. (5) specifies the variance of the Gaussian before truncation.
    while True:
        value = random.gauss(0.1, math.sqrt(0.08))
        if low < value < high:
            return value


class DNDT:
    """Day-to-Night Domain Transforming, Sec. 4.2. Input and output use [0, 255]."""

    def __init__(self, flare_dir, image_format="BGR"):
        self.image_format = image_format
        self.flares = []
        if flare_dir is not None:
            root = Path(flare_dir).expanduser()
            self.flares = _images(root / "Scattering_Flare" / "Compound_Flare")
            self.flares += _images(root / "Reflective_Flare")
            if not self.flares:
                self.flares = _images(root)
            if not self.flares:
                raise FileNotFoundError(f"No flare images in {root}. Check DET.DNDT.FLARE_DIR.")
        self.affine = T.RandomAffine(
            degrees=(0, 360), scale=(0.8, 1.5), translate=(300 / 1440, 300 / 1440), shear=(-20, 20)
        )

    def _flare(self, size):
        with Image.open(random.choice(self.flares)) as image:
            flare = self.affine(image.convert("RGB"))
            flare = TF.to_tensor(TF.resize(flare, list(size)))
        if self.image_format == "BGR":
            flare = flare.flip(0)
        black = flare.amin(dim=(1, 2), keepdim=True)
        white = flare.amax(dim=(1, 2), keepdim=True)
        return (flare - black) * white / (white - black).clamp_min(1e-7)

    @torch.no_grad()
    def __call__(self, image):
        gamma = random.uniform(2.0, 3.5)
        raw = (image.float() / 255.0).pow(gamma)
        dark = raw * _coefficient(0.01, 1.0)

        # Use the log-linear camera noise model to set the photon scale and read variance.
        log_shot = random.uniform(math.log(1e-4), math.log(0.012))
        shot = math.exp(log_shot)
        read_var = math.exp(2.18 * log_shot + 1.20 + random.gauss(0, 0.26))
        noisy = torch.poisson(dark / shot) * shot + torch.randn_like(dark) * math.sqrt(read_var)
        night = noisy.clamp_min(0).pow(1.0 / gamma)

        if self.flares:
            flare = self._flare(image.shape[-2:]).to(image.device)
            night = night + _coefficient(0.1, 2.0) * flare
        return night.clamp(0, 1) * 255.0


def main():
    parser = argparse.ArgumentParser(description="Apply DNDT to an image or a directory of images.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--flare-dir", type=Path)
    group.add_argument("--no-flare", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    transform = DNDT(args.flare_dir, image_format="RGB")
    inputs = _images(args.input) if args.input.is_dir() else [args.input]
    if not inputs:
        parser.error("The input directory contains no images.")
    for path in inputs:
        output = args.output / path.name if args.input.is_dir() else args.output
        if path.resolve() == output.resolve():
            parser.error("Choose an output path different from the input.")
        with Image.open(path) as image:
            result = transform(TF.pil_to_tensor(image.convert("RGB")))
        output.parent.mkdir(parents=True, exist_ok=True)
        TF.to_pil_image(result.round().byte()).save(output)


if __name__ == "__main__":
    main()
