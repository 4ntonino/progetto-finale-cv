# Concrete Crack Detection

Final project for Introduction to Computer Vision, EPICODE Institute of Technology.

Author: Antonino Augugliaro

## Overview

The program looks at photos of concrete and asphalt. It says if there is a crack and shows where it is.

I compare two models: an SVM with HOG and LBP features, and VGG16 with fine-tuning.

![Examples](results/segmentation_examples.png)

## How to run

You need Python 3.10 or newer and git.

```
git clone https://github.com/4ntonino/progetto-finale-cv.git
cd progetto-finale-cv
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

On Windows, use `env\Scripts\activate` instead of the `source` line.

Then run the files in this order:

```
python prepare_data.py
python train_svm.py
python train_vgg16.py
python evaluate.py
python segment_cracks.py
```

Close each plot window to continue. The results are saved in the `results` folder. Training VGG16 took about 12 minutes on my MacBook.

## Pipeline

1. `prepare_data.py` downloads the photos and cuts them into patches of 96x96 pixels, with crack or without crack.
2. `train_svm.py` trains the SVM. The functions for the median filter, HOG and LBP are in `crack_utils.py`.
3. `train_vgg16.py` trains VGG16. First only the new layers, then also the last block.
4. `evaluate.py` tests the two models on photos they have never seen.
5. `segment_cracks.py` draws the shape of the crack with black-hat, Otsu and morphology.

## Results

| Model | Accuracy | Precision | Recall | F1-score | Dice | mIoU |
|---|---|---|---|---|---|---|
| SVM | 0.856 | 0.787 | 0.868 | 0.826 | 0.626 | 0.707 |
| VGG16 | 0.933 | 0.943 | 0.882 | 0.912 | 0.654 | 0.725 |

VGG16 is better, mostly because it gives fewer false alarms. Both have problems with thin cracks and rough asphalt. More details are in `Technical_Analysis_Document.pdf`.

## Dataset

[DeepCrack](https://github.com/yhlleo/DeepCrack), by Y. Liu and others (2019). It can be used only for research and education, not for commercial use. The photos are not in this repository: `prepare_data.py` downloads them.

## Credits

I started from the code of the course laboratories.
