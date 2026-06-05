


## CALR: Confusion-Aware Local Refinement for Imbalanced Malicious Traffic Classification

Malicious traffic classification is a fundamental task in network security, but its performance is often limited by severe class imbalance and strong inter-class confusion. Existing imbalance-aware methods mainly focus on class frequency by modifying the training distribution or optimization objective, while often neglecting the fact that different attack categories may exhibit highly similar statistical and behavioral patterns. To address this problem, we propose CALR, a Confusion-Aware Local Refinement framework for imbalanced malicious traffic classification. CALR first trains a global main classifier to perform overall traffic classification and then constructs a weighted confusion graph from its prediction results to explicitly model inter-class misclassification relationships. Based on the confusion graph, CALR automatically discovers high-confusion class groups and trains dedicated local refinement classifiers for fine-grained discrimination within these groups. During inference, an uncertainty-triggered strategy is introduced to activate local refinement only for ambiguous samples, thereby improving classification performance while limiting additional computational overhead. Moreover, we design a confusion-aware sampling strategy that jointly considers class frequency and confusion degree to enhance the learning of minority and hard-to-distinguish classes. Extensive experiments on four public malicious traffic datasets demonstrate that CALR achieves superior performance compared with representative imbalance-aware and ensemble-based methods, especially in minority-class recognition and high-confusion class discrimination.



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
