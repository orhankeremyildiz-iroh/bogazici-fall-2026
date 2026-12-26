# Boğaziçi University, Fall 2026 coursework

My homework and projects from three courses. Each folder has one final notebook, plus its data or result files where they can be shared.

## IE 423 Quality Engineering

| Work | What it is | Result |
|---|---|---|
| [Fabric defect detection](ie423-fabric-spc/) | Marks defect pixels in fabric images with control charts on AR(6) residuals, no machine learning. Start with the [explained notebook](ie423-fabric-spc/project_v2_explained.ipynb); the method is in [main.py](ie423-fabric-spc/main.py). | Final run: 26 of 27 defects found, 1 false alarm on 9 clean frames |

## IE 425 Data Mining

| Work | Topic |
|---|---|
| [HW1](ie425-data-mining/hw1/HW1_report.ipynb) | Customer panel: data checks, nearest neighbours, spend regression, churn |
| [HW2](ie425-data-mining/hw2/HW2_report.ipynb) | Model evaluation: cost-based cut-offs, ROC/AUC, cross-validation |
| [HW3](ie425-data-mining/hw3/HW3_answers.ipynb) | SVM vs. logistic regression, class imbalance |
| [HW4](ie425-data-mining/hw4/HW4_report.ipynb) | Interpreting a random forest: importance, partial dependence, proximity |
| [Term project: Oslo bike arrivals](ie425-data-mining/oslo-bike-project/) | Next-day forecasts for five station clusters, using recent counts, season and weather. The full story is in [eda_v2.ipynb](ie425-data-mining/oslo-bike-project/eda_v2.ipynb) (in Turkish). WMAPE 0.156 in round 1 (2nd of 18 groups) and 0.157 in round 2 (3rd of 18). |

## MATH 482

| Work | Task | Result |
|---|---|---|
| [HW1](math482-deep-learning/hw1-wind-power/HW1.ipynb) | Wind power forecasting, mean and uncertainty | Public RMSE 0.17389, public NLL -0.38398 |
| [HW2](math482-deep-learning/hw2-mlp-backprop/HW2.ipynb) | Loss functions, MLP and backpropagation in NumPy | |
| [HW3](math482-deep-learning/hw3-driver-activity/HW3.ipynb) | Driver activity recognition, small ResNet ensemble with self-training | Validation log loss 0.189, accuracy 95.2% |
| [HW4](math482-deep-learning/hw4-well-correlation/HW4.ipynb) | Well-log correlation with a small Transformer | Public score 1.35259 (lower is better) |
| [HW5](math482-deep-learning/hw5-earthquake-location/HW5.ipynb) | Earthquake location with learned travel times | Public score 0.38892 (lower is better) |

HW1, HW3, HW4 and HW5 were Kaggle competitions; the CSV files next to them are my predictions.

## Notes

- **Data included:** `panel.csv` and `panel_tl.csv` are customer-quarter tables prepared for the course from [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI Machine Learning Repository, CC BY 4.0).
- **Data not included:** the fabric images, the Oslo tables and the Kaggle competition data. Those notebooks can be read with their saved outputs but will not run from this repository alone. Oslo trip data: [Oslo Bysykkel open data](https://oslobysykkel.no/en/open-data) (NLOD 2.0).
- **AI use:** I used AI tools, mainly Claude, in this work, including for writing code. Some folders have a more detailed note.
