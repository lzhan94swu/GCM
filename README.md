# **Beyond Pairwise Connections: Extracting High-Order Functional Brain Network Structures under Global Constraints**

## **Offical Code for GCM accepted by NeurIPS 25 (poster)**

![Poster on NeurIPS](https://github.com/lzhan94swu/GCM/blob/240c6a915c1760a268d5bdc50757a98b9b5124ed/poster.png)

## Description
**GCM** is designed to automatically learn brain network structures according to 4 distinct research scales, namely sample-scale, subject-scale, group-scale and group-scale, respectively. The description and typical scenario of these four scales are as follow:
- Sample-Scale focuses on short time segments, essential for studying dynamic neural processes (e.g. dynamic brain network configuration).
- Subject-Scale aggregates samples from the same subject (individual/participand, etc.), preserving personal variability (e.g., brain fingerprinting).
- Group-Scale identifies shared patterns between groups (categories/classes), capturing representative group-level patterns (e.g., gender, mental disease).
- Project-Scale uncovers dataset-wide patterns, providing insights that cannot be derived from individual groups alone (e.g., brain atlas, human connectome project).


## Environment
- cuda 11.8
- pytorch == 2.3.1
- pytorch geometric == 2.5.3
- numpy == 1.26.4
- sklearn == 1.5.1

## Dataset
- [HCP]{https://www.humanconnectome.org}, [NeuroGraph]{https://anwar-said.github.io/anwarsaid/neurograph.html}
- [Cog State]{https://openneuro.org/datasets/ds004148}
- [SLIM]{https://fcon_1000.projects.nitrc.org/indi/retro/southwestuni_qiu_index.html}

## Tools for Dataset Preprocess
- [DPABI]{https://rfmri.org/DPABI}
- [EEGLab]{https://sccn.ucsd.edu/eeglab/index.php}

## Use
The model can be trained and tested by the following command
```bash
python main.py
```

The hyperparameters are set in config.py


If you find this work useful in your research, please consider citing:
```bibtex
@inproceedings{zhan2025beyond,
title     = {Beyond Pairwise Connections: Extracting High-Order Functional Brain Network Structures under Global Constraints},
author    = {Zhan, Ling and Huang, Junjie and Yu, Xiaoyao and Chen, Wenyu and Jia, Tao},
booktitle = {The Thirty-ninth Annual Conference on Neural Information Processing Systems},
year      = {2025},
url       = {https://openreview.net/forum?id=ybH0avRV4n}
}
```
