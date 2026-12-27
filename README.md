# DeT | Debiased Teacher

**Debiased Teacher for Day-to-Night Domain Adaptive Object Detection**  
Yiming Cui, Liang Li, Haibing Yin, Yuhan Gao, Yaoqi Sun and Chenggang Yan  
IEEE/CVF International Conference on Computer Vision (ICCV), 2025

[Paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Cui_Debiased_Teacher_for_Day-to-Night_Domain_Adaptive_Object_Detection_ICCV_2025_paper.pdf) · [Supplement](https://www.openaccess.thecvf.com/content/ICCV2025/supplemental/Cui_Debiased_Teacher_for_ICCV_2025_supplemental.pdf) · [Data](#data) · [Training](#training) · [Inference](#inference) 

<p align="center">
<img src="arch.png" width="100%">
</p>



This is the official PyTorch implementation of DeT. It adapts a Faster R-CNN
detector with a ResNet-50 backbone from labeled daytime images to unlabeled
nighttime images. At inference time, a single detector runs on the original image.

## Method

| Module | Code entry point | Role in training |
| --- | --- | --- |
| **DNDT** · Day-to-Night Domain Transforming | [`det/dndt.py`](det/dndt.py) | Simulate low light, sensor noise and lens flare while preserving object coordinates. |
| **CDRC** · Cross-Domain Representation Compensating | [`det/cdrc.py`](det/cdrc.py) | Estimate class frequencies across both domains and paste selected objects in both directions. |
| **ConCal** · Pseudo Label Confirmation Calibrating | [`det/concal.py`](det/concal.py) | Calibrate per-class thresholds on night-like images and recover matching teacher–student detections on each night image. |

[DeTTrainer.run_step](det/trainer.py) implements Algorithm 1. The student first
learns from DNDT images with daytime labels. During mutual learning, the EMA
teacher and student produce pseudo labels through ConCal. CDRC builds two
mixed batches for the student update.

## Installation

Run commands from the repository root. The reference environment uses Linux,
Python 3.9, PyTorch 1.11.0, torchvision 0.12.0 and Detectron2 0.6 at the revision
below. Building the CUDA operators requires a C++ compiler, Git and a local
CUDA toolkit matching the PyTorch build. The example uses CUDA 11.3.

```bash
conda create -n det python=3.9 -y
conda activate det
python -m pip install "setuptools==68.2.2" wheel ninja
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation \
  "git+https://github.com/facebookresearch/detectron2.git@536dc9d527074e3b15df5f6677ffe1f4e104a4ab"
python -m detectron2.utils.collect_env
python -m unittest discover -s tests -v
```

The tests run on CPU without dataset downloads. For other CUDA builds, see
the [PyTorch version matrix](https://pytorch.org/get-started/previous-versions/)
and [Detectron2 installation guide](https://detectron2.readthedocs.io/en/v0.6/tutorials/install.html).

## Data

Download images from each dataset provider. The DeT split files use COCO JSON.


| Images | DeT annotations |Pretrained model | Day train | Night train | Night val | Paper AP50 (%) |
| --- | --- | --- | ---: | ---: | ---: | :---: |
| [BDD100K](https://github.com/bdd100k/bdd100k) | [BDD100K Label](https://drive.google.com/drive/folders/11Z-KGsNQ43lJ9JDtrubDaoEZyWg9blEO?usp=sharing) | [weights](https://drive.google.com/file/d/1OocGQFppftcZ_CqxzS6cr8eZZssJ0pmG/view?usp=sharing) | 36,728 | 27,971 | 3,929 | 50.9 |
| [SHIFT](https://github.com/SysCV/shift-dev) | [SHIFT Label](https://drive.google.com/drive/folders/1Fl1gFSenPKoBomXOjg4KXR3e9b1oLP3e?usp=sharing) | [weight](https://drive.google.com/file/d/1LMPCHn3ltnZwdcZMbqgZWFLm36rN7Lbh/view?usp=sharing) | 19,452 | 8,497 | 1,200 | 52.8 |
| [TDND](https://github.com/biubiu3/TDND-dataset) | [TDND Label](https://drive.google.com/drive/folders/1bZQYVIzOfpDeiEOqccvCCqwkvBZ_yspr?usp=sharing) | [weights](https://drive.google.com/file/d/1dkQYNWp7NCgAW6LkR21GBNuXw3qivZpI/view?usp=sharing) | 1,916 | 7,663 | 2,523 | 46.7 |

( BDD100K checkpoint compatibility:
The legacy BDD100K teacher uses a 10-class detection head. The default configuration expects 9 classes, so these weights require a compatible 10-class head for inference. )

AP50 values are from Tables 1–3 of the paper. The release has been checked
with short training runs. Full benchmark reproduction is pending.

Set the data root once. The default is `./datasets`. Only the selected
benchmark and [Flare7K](https://github.com/ykdai/Flare7K) are needed to train.

```bash
export DETECTRON2_DATASETS="$PWD/datasets"
```

```text
datasets/
├── bdd100k/
│   ├── images/100k/
│   │   ├── train/
│   │   └── val/
│   └── day2night/
│       ├── bdd100k_labels_daytime_coco_train.json
│       ├── bdd100k_labels_night_coco_train.json
│       └── bdd100k_labels_night_coco_val.json
├── SHIFT/
│   ├── SHIFT_images_train_val/<sequence>/<frame>.jpg
│   └── label/
│       ├── train_day.json
│       ├── train_night.json
│       └── val_night.json
├── TDND/
│   ├── train/train/Images/
│   ├── val/val/Images/
│   ├── train_day.json
│   ├── train_night.json
│   └── val_night.json
└── Flare7Kpp/Flare7K/
    ├── Scattering_Flare/Compound_Flare/
    └── Reflective_Flare/
```

Each `file_name` is relative to its [registered image root](det/datasets.py).
Keep the same category IDs in daytime training and nighttime validation.
Nighttime training reads only the `images` entries (`id`, `file_name`, `width`,
`height`). Target annotations can be omitted.

DNDT uses 5,000 scattering and 2,000 reflective flares. To use a different
bank, append `DET.DNDT.FLARE_DIR my_flares` to the training command. The
folder can hold PNG or JPEG files directly. Relative paths resolve under
`DETECTRON2_DATASETS`.

## Training


Run one command for the selected benchmark. The first run loads the ImageNet
ResNet-50 backbone through Detectron2. To use a cached copy, append
`MODEL.WEIGHTS weights/R-50.pkl`.

```bash
python train_net.py --num-gpus 3 --config-file configs/faster_rcnn_R50_bdd100k.yaml
python train_net.py --num-gpus 3 --config-file configs/faster_rcnn_R50_shift.yaml
python train_net.py --num-gpus 3 --config-file configs/faster_rcnn_R50_tdnd.yaml
```

Each run writes logs and checkpoints to `output/<benchmark>/`. The batch
size is global per domain. For a smaller single-GPU run, override it on the
command line and use a separate output directory.

```bash
python train_net.py --num-gpus 1 --config-file configs/faster_rcnn_R50_tdnd.yaml \
  SOLVER.IMS_PER_BATCH 1 OUTPUT_DIR output/tdnd_small
```

To resume, keep the original configuration and output directory. The trainer
reads `last_checkpoint` and restores both detectors, optimizer, scheduler,
ConCal statistics and CDRC counts.

```bash
python train_net.py --resume --num-gpus 3 \
  --config-file configs/faster_rcnn_R50_bdd100k.yaml
```

## Evaluation

Use the matching configuration and a trained checkpoint. Evaluation requires
only the night validation images and JSON. The paper metric is `bbox/AP50`
at IoU 0.5. Per-class AP50 is logged alongside the standard COCO metrics.

```bash
python train_net.py --eval-only --num-gpus 1 \
  --config-file configs/faster_rcnn_R50_bdd100k.yaml \
  MODEL.WEIGHTS output/bdd100k/model_final.pth OUTPUT_DIR output/eval_bdd100k
```

## Inference

Pass a single image or a directory of JPEG and PNG files. This command uses
the EMA teacher after burn-in and works without dataset files or a flare bank.

```bash
python predict.py --config-file configs/faster_rcnn_R50_bdd100k.yaml \
  --weights output/bdd100k/model_final.pth \
  --input night.jpg --output output/predictions --threshold 0.5
```

The output directory contains an annotated image and a JSON file for each
input. Each detection has a zero-based class ID, name, score and pixel
coordinates `[x1, y1, x2, y2]` in the original image. Use `--device cpu` for
CPU prediction. Load only checkpoints from trusted sources.


## Citation

```bibtex
@inproceedings{cui2025debiased,
  title     = {Debiased Teacher for Day-to-Night Domain Adaptive Object Detection},
  author    = {Cui, Yiming and Li, Liang and Yin, Haibing and Gao, Yuhan and Sun, Yaoqi and Yan, Chenggang},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {2577--2587},
  year      = {2025}
}
```

## Acknowledgments and license

DeT builds on [2PCNet](https://github.com/mecarill/2pcnet),
[Adaptive Teacher](https://github.com/facebookresearch/adaptive_teacher)
and [Detectron2](https://github.com/facebookresearch/detectron2).
The repository retains the [CC BY-NC 4.0 license](LICENSE) for noncommercial
use.
