# Deep Feature-Based Spatio-Temporal Keyframe Selection with Attention-TCN for Video Violence Detection

## Overview

Video violence detection is an important task in intelligent video surveillance. However, processing every frame of a video can increase the computational cost of temporal classification, while uniform frame sampling may overlook informative events.

This repository contains the implementation and experimental notebooks for an adaptive spatio-temporal keyframe selection framework for video-based violence detection. The framework combines spatial and temporal information extracted from video frames to identify informative frames and reduce the number of frames processed by the temporal classifier.

The proposed approach uses MobileNetV3-Small as a pretrained feature extractor, estimates frame importance from spatial feature responses and temporal feature variations, and applies Otsu thresholding to select keyframes. The selected frame features are arranged in chronological order and used for violence classification with an Attention-enhanced Temporal Convolutional Network (Attention-TCN).

The framework is evaluated on the Real-Life Violence and Violent-Flows datasets.

## Methodology

The proposed framework consists of the following main stages:

1. **Deep feature extraction:** MobileNetV3-Small pretrained on ImageNet is used to extract deep visual features from video frames. The feature extractor is kept frozen during feature extraction.
2. **Spatial importance estimation:** Spatial saliency is estimated from the magnitude of the extracted feature representations.
3. **Temporal importance estimation:** Temporal variation is measured using differences between feature representations of consecutive frames.
4. **Spatio-temporal score fusion:** Spatial and temporal importance scores are combined to obtain a unified frame-importance score.
5. **Adaptive keyframe selection:** Otsu thresholding is applied to the importance scores to determine the keyframes. The first and last frames are retained to preserve the temporal boundaries of each video.
6. **Violence classification:** The selected frame features are maintained in chronological order and provided to the Attention-TCN classifier for video-level prediction.

The framework is designed to reduce redundant temporal input while retaining informative visual and temporal cues.

## Key Components

- MobileNetV3-Small for deep visual feature extraction
- Spatial and temporal frame-importance estimation
- Spatial-only, temporal-only, and combined selection strategies
- Softmax-based fusion of spatial and temporal importance
- Otsu thresholding for adaptive keyframe selection
- Attention-enhanced Temporal Convolutional Network (Attention-TCN)
- Video-level evaluation using cross-validation

## Experimental Datasets

The experiments are conducted on the following datasets:

### Real-Life Violence Situations (RLVS)

The Real-Life Violence Situations dataset contains videos of violent and non-violent real-life activities.

Dataset source:
[Real-Life Violence Situations Dataset on Kaggle](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset)

### Violent-Flows

The Violent-Flows dataset is used to evaluate violence detection in crowd scenes.

Dataset source:
[Violence Detection – Violent Flow Dataset on Kaggle](https://www.kaggle.com/code/joyee19/violence-detection-violence-flow-dataset)

The datasets are not included in this repository. Users should download them from the linked sources and organize the files according to the directory structure expected by the notebooks.

Please refer to the dataset pages for their respective terms of use and licensing information.

## Repository Contents

### `Realife-Proposed.ipynb`

Experimental notebook for the Real-Life Violence dataset. It includes the implementation and evaluation of the spatial, temporal, and combined keyframe selection strategies.

### `Violent-flow-Proposed.ipynb`

Experimental notebook for the Violent-Flows dataset. It includes the implementation and evaluation of the spatial, temporal, and combined keyframe selection strategies.

## Selection Strategies

The notebooks evaluate three keyframe selection settings.

### Spatial Selection

Frames are selected according to their spatial feature importance. This setting examines the contribution of visual feature responses to keyframe selection.

### Temporal Selection

Frames are selected according to changes between consecutive feature representations. This setting emphasizes temporal variations in the video.

### Combined Spatio-Temporal Selection

Spatial and temporal importance scores are combined to obtain a unified frame-importance score. Otsu thresholding is then used to select keyframes based on the distribution of the importance scores.

The combined strategy is intended to account for both visual content and temporal changes during keyframe selection.

## Reported Results

The experiments reported in the manuscript achieved the following video-level classification accuracies:

| Dataset | Accuracy |
|---|---:|
| Real-Life Violence | 96.05% |
| Violent-Flows | 94.37% |

For the combined selection strategy, the reported reduction in the number of frames supplied to the temporal classification stage was:

| Dataset | Training Frames Reduced | Validation Frames Reduced |
|---|---:|---:|
| Real-Life Violence | 49.86% | 49.62% |
| Violent-Flows | 40.62% | 40.57% |

These results indicate that the proposed selection framework can reduce the number of frames processed by the temporal classifier while maintaining the reported classification performance on the evaluated datasets.

The results should be interpreted in the context of the experimental settings and datasets used in the study.

## Requirements

The implementation uses Python and common deep learning and computer vision libraries, including:

- PyTorch
- torchvision
- NumPy
- OpenCV
- scikit-learn
- Jupyter Notebook

The exact software versions and additional dependencies may depend on the execution environment.

## How to Use

1. Clone this repository.
2. Download the Real-Life Violence and/or Violent-Flows dataset using the links provided above.
3. Extract the downloaded dataset files.
4. Install the required Python packages.
5. Open the corresponding notebook.
6. Update the dataset paths and output directories according to your environment.
7. Run the notebook cells to perform feature extraction, keyframe selection, and the corresponding experiments.

The notebooks may require a GPU for faster feature extraction and experimentation. Execution time depends on the dataset, hardware, and configuration.

## Reproducibility

The notebooks provide the experimental implementation used to investigate spatial, temporal, and combined keyframe selection.

For reproducibility, users should maintain the same dataset organization, preprocessing settings, feature extraction configuration, and evaluation protocol as described in the manuscript.

Results may vary when different software versions, hardware configurations, or experimental settings are used.

## Code and Data Availability

The source code and experimental notebooks are provided in this repository.

The datasets used in this study are available through the linked Kaggle pages and are not redistributed here. No video datasets are included in this repository.

## Manuscript Status

The manuscript entitled:

*“Deep Feature-Based Spatio-Temporal Keyframe Selection with Attention-TCN for Video Violence Detection”*

is currently **under review** at the *Journal of Electronic Imaging*.

## Citation

If you use this code in your research, please cite the associated manuscript after its publication.

**Manuscript:** Deep Feature-Based Spatio-Temporal Keyframe Selection with Attention-TCN for Video Violence Detection

**Journal:** Journal of Electronic Imaging

**Status:** Under review

## Authors and Affiliations

**Akram Rahmani¹**, **Seyfollah Soleimani²***

¹ Department of Computer Engineering, Faculty of Engineering, Arak University, Arak 38156-8-8349, Iran

² Department of Computer Engineering, Faculty of Engineering, Arak University, Arak 38156-8-8349, Iran

**Corresponding Author:** Seyfollah Soleimani

Department of Computer Engineering, Faculty of Engineering, Arak University, Arak 38156-8-8349, Iran

**Email:** [s-soleimani@araku.ac.ir](mailto:s-soleimani@araku.ac.ir)
