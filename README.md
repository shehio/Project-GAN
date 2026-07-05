# Project-GAN

Let's explore GANs together. This repo implements a **DCGAN** (Deep Convolutional GAN, [Radford et al. 2015](https://arxiv.org/abs/1511.06434)) that learns to generate 64x64 face images from the CelebA dataset, following [PyTorch's DCGAN tutorial](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html).

## Layout

Two equivalent implementations:

- **Modular version** — `main.py` (entry point + hyperparameters), `generator.py` and `discriminator.py` (the two networks), `minimizer.py` (the adversarial training loop).
- **`dcgan.py`** — the original PyTorch tutorial as a single annotated script.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Download the [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) aligned images (`img_align_celeba.zip`) and extract into a `celeba/` folder so that images live in a subdirectory (required by `ImageFolder`):

```
celeba/
  img_align_celeba/
    000001.jpg
    ...
```

## Run

```bash
# modular version — expects the dataset at ../celeba (relative to the repo)
python main.py

# tutorial script — dataset path is configurable
python dcgan.py --dataroot /path/to/celeba
```

Training runs on GPU automatically when CUDA is available, otherwise CPU (slow). Both scripts plot sample training images, the G/D loss curves, and the generator's progress on a fixed noise batch.
