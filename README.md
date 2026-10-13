


## CALR: Confusion-Aware Local Refinement for Imbalanced Malicious Traffic Classification
Malicious traffic classification plays a critical role in network security by enabling fine-grained identification of cyberattacks. Despite recent advances in learning-based classification methods, their effectiveness remains limited by two intertwined challenges: class imbalance and inter-class confusion. Existing approaches primarily address class imbalance by adjusting sample distributions or class-specific learning weights, while largely overlooking the confusion relationships among traffic classes. Consequently, they may struggle to distinguish minority attacks from other classes exhibiting similar traffic characteristics. 
To address these limitations, we propose Confusion-Aware Local Refinement (CALR), a global-to-local classification framework that explicitly models inter-class confusion and selectively refines ambiguous predictions. Specifically, CALR first constructs a weighted confusion graph from the predictions of a global classifier and automatically identifies groups of highly confusable traffic classes. For each identified group, a dedicated local classifier is trained using a confusion-aware sampling strategy that jointly considers class frequency and confusion intensity to improve fine-grained discrimination. Furthermore, a confidence-guided inference mechanism selectively activates local refinement for uncertain samples, avoiding unnecessary computation for confidently classified traffic. 
Extensive experiments on four benchmark datasets demonstrate that CALR outperforms eleven representative baseline methods, achieving relative macro-F1 improvements of 4.44\%, 2.13\%, 11.81\%, and 17.19\% over the strongest baseline on CIC-IDS2017, CIC-IDS2018, CIC-DDoS2019, and CICAPT-IIoT2024, respectively. Furthermore, CALR achieves a macro-F1 improvement of up to 0.3059 on highly confusable class groups, demonstrating its effectiveness in distinguishing challenging traffic classes.


#### Usage Guide

Please follow the steps below to run our code.

###### 1. Install Dependencies
```shell
pip install -r requirements.txt
```

###### 2. Create Required Directories
```shell
mkdir models
mkdir data
mkdir results
```

###### 3. Run Training Command
```shell
python Ours_train.py -d DATASET -o false
```
Parameters:
- -d: Name of the dataset to use, e.g., ["cicddos2019", "cicids2017", "cicids2018", "ciciiot2024"]
- -o: Whether to use only stage 2. Default is false

###### 4. Run Testing Command
```shell
python Ours_test.py -d DATASET
```

Parameters:
- -d: Name of the dataset to use, e.g., ["cicddos2019", "cicids2017", "cicids2018", "ciciiot2024"]

>Note: Other adjustable parameters can be found in the .env file.


#### Dataset Acquisition

The latest version of CIC-IDS2017 can be obtained from link [1], while the other datasets are all available on Kaggle. The access links for each dataset are provided below:

[1] CIC-IDS2017      https://intrusion-detection.distrinet-research.be/CNS2022/index.html

[2] CIC-IDS2018      https://www.kaggle.com/datasets/towhidultonmoy/cicids2018

[3] CIC-DDoS2019     https://www.kaggle.com/datasets/dhoogla/cicddos2019

[4] CICAPT-IIoT2024  https://www.kaggle.com/datasets/waqarkha/cicapt-iiot

After downloading, you need to convert the datasets to Parquet format and save them in the `data` folder.

#### Issues
If you encounter any problems while running the code, please submit an issue.
