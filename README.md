# Construction Project Schedule Risk Prediction Using an Artificial Neural Network (ANN)

## 1. Project Overview

Construction projects involve large financial commitments and complex schedules. Identifying projects that may face schedule-related problems early can help project managers focus their attention where it is needed.

In this project, an Artificial Neural Network (ANN) is developed to classify construction projects based on their schedule risk.

The project follows a complete supervised machine learning workflow, starting with data preparation and feature engineering, followed by baseline model development, ANN development, model training, evaluation, comparison, and interpretation of the results.

---

## 2. Business Problem

The main objective of this project is to identify construction projects that are more likely to have high schedule risk.

The model uses the following project-level features:

- `Total_Contract_Value`
- `Total_Action_Obligation`

The target variable is `High_Schedule_Risk`, which indicates whether a project falls into the high schedule-risk category.

The model output can be used as an early-warning indicator to help project management teams identify projects that may require closer monitoring or further investigation.

---

## 3. Dataset

The original dataset contains approximately **360,029 records and 61 variables**.

The data was processed to create project-level features that could be used for supervised classification.

The main feature-engineering steps included:

- Converting relevant date fields
- Handling missing extension values
- Creating `Max_Extension_Days`
- Creating `Modification_Count`
- Creating the `High_Schedule_Risk` target variable

A project was classified as high schedule risk when either of the following conditions was met:

- `Max_Extension_Days > 180`
- `Modification_Count >= 5`

After the project-level processing, the dataset contained approximately **64,123 projects**.

For ANN model development, a stratified sample of **4,000 observations** was used while preserving the class distribution:

- 3,403 low-risk observations
- 597 high-risk observations

---
## 4. Problem Formulation

This project is treated as a **supervised binary classification problem**.

### Input Features

1. `Total_Contract_Value`
2. `Total_Action_Obligation`

### Target Variable

`High_Schedule_Risk`

where:

- `0` = Low Schedule Risk
- `1` = High Schedule Risk

The objective is to predict the probability that a project belongs to the high-risk category.

---
## 5. Baseline Model

A **Decision Tree classifier** was first developed as the baseline model.

The purpose of the baseline model was to establish a reference point against which the ANN could be evaluated.

The Decision Tree achieved:

- Accuracy: **69.50%**
- High-Risk Recall: **78.99%**
- High-Risk F1-Score: **43.52%**
- ROC-AUC: **0.805**

The baseline results show why accuracy alone is not sufficient for this type of problem. Since the main objective is to identify high-risk projects, metrics such as recall and F1-score for the high-risk class are also important.

---
## 6. Data Preparation

The selected 4,000 observations were divided into training and testing datasets using an **80:20 split**.

A fixed `random_state=42` was used to make the experiment reproducible.

Stratified splitting was applied so that the proportion of low-risk and high-risk projects was maintained between the training and testing datasets.

The numerical input features were standardized using `StandardScaler`.

Standardization was used because the input variables can have substantially different numerical ranges, and scaling helps the ANN train more effectively.

The final test dataset contained **800 observations**.

---
## 7. ANN Architecture

The Artificial Neural Network was implemented using **TensorFlow and Keras**.

The network consists of an input layer, two hidden layers, and an output layer.

```text
Input Layer
     |
     v
Dense Layer: 16 neurons + ReLU
     |
     v
Dense Layer: 8 neurons + ReLU
     |
     v
Output Layer: 1 neuron + Sigmoid
```
## 8. Model Compilation and Training

The ANN was compiled using:

- **Optimizer:** Adam
- **Loss Function:** Binary Cross-Entropy
- **Training Metric:** Accuracy

The model was trained for **50 epochs** with a batch size of **32**.

A validation split of **20%** was used during training so that the model's performance could be monitored on data that was not directly used to update the model weights.

The training and validation curves were also examined to understand how the model performed during training and to check for signs of overfitting.

---
## 9. Model Evaluation

After training, the ANN was evaluated using the separate test dataset containing **800 observations**.

The final ANN achieved:

- **Test Accuracy:** 83.00%
- **Test Loss:** 0.410
- **ROC-AUC:** 0.812

The classification results at the default probability threshold of 0.50 were:

| Class | Precision | Recall | F1-Score |
|------|-----------|--------|----------|
| Low Risk | 0.92 | 0.87 | 0.90 |
| High Risk | 0.45 | 0.59 | 0.51 |

The model achieved approximately **58.8% recall for the high-risk class**.

The ROC-AUC of approximately **0.812** indicates that the model has useful ability to distinguish between low-risk and high-risk projects.

---
## 10. Confusion Matrix Analysis

The ANN confusion matrix at the 0.50 threshold was:

```text
                 Predicted
              Low Risk  High Risk

Actual
Low Risk          594        87

High Risk          49        70

```

## 11. Model Comparison

The ANN was compared with the Decision Tree baseline using the same test dataset.

| Model | Accuracy | High-Risk Recall | High-Risk F1 | ROC-AUC |
|------|----------|------------------|--------------|---------|
| Decision Tree | 69.50% | 78.99% | 43.52% | 0.805 |
| ANN | 83.00% | 58.82% | 50.72% | 0.812 |

The ANN achieved higher overall accuracy than the Decision Tree and a slightly higher ROC-AUC.

However, the Decision Tree achieved higher recall for the high-risk class.

This shows that there is a trade-off between overall classification performance and the ability to identify high-risk projects. Therefore, model selection should depend on the actual objective of the application rather than accuracy alone.

---
## 12. Classification Threshold Analysis

The ANN uses a probability threshold to convert its predicted probability into a final class.

The default threshold of **0.50** means that a project is classified as high risk when its predicted probability is 0.50 or higher.

Different thresholds were tested to understand their effect on the model's performance.

| Threshold | Accuracy | High-Risk Recall | High-Risk F1 |
|----------|----------|------------------|--------------|
| 0.50 | **83.00%** | 58.82% | **50.72%** |
| 0.45 | 81.63% | 61.34% | 49.83% |
| 0.40 | 81.13% | 63.03% | 49.83% |
| 0.35 | 78.88% | 66.39% | 48.32% |
| 0.30 | 76.63% | **69.75%** | 47.03% |

Lowering the threshold increases the recall of high-risk projects, but it also reduces overall accuracy.

The **0.50 threshold was retained as the final threshold** because it provided the highest High-Risk F1-score while also maintaining the highest overall accuracy among the tested thresholds.

In a real-world application, the threshold could be adjusted depending on how the organization wants to balance missed high-risk projects against additional risk warnings.

---

## 13. Business Interpretation

The results show how an ANN can be used as a decision-support tool for construction project schedule-risk classification.

The model can help project management teams identify projects that may require additional attention before schedule problems become more serious.

The ANN achieved stronger overall accuracy than the Decision Tree baseline and a slightly higher ROC-AUC. However, the Decision Tree was better at identifying the high-risk class based on recall.

This comparison shows that there is no single metric that should be used to judge the model. The appropriate model depends on the actual business objective.

For example, if management wants to minimize the number of high-risk projects that are missed, high-risk recall may be given greater importance. If the objective is to maintain stronger overall classification performance, the ANN provides a useful alternative.

The model should therefore be treated as an **early-warning and decision-support tool**, rather than a replacement for project management judgement.

---

## 14. Future Development

The current model provides a foundation for construction project schedule-risk prediction.

Future development could include additional project-management variables such as:

- Schedule performance indicators
- Cost and financial indicators
- Contract modifications
- Change orders
- Approval delays
- Contractor performance
- Project progress indicators
- Historical project performance

Including additional project information could give the model a more complete view of project risk.

Future work could also explore other ANN architectures, additional machine learning models, class weighting, and different classification thresholds to improve high-risk detection.

With a larger and more representative dataset, the approach could be developed into a broader construction project risk-monitoring system.

---

## 15. Conclusion

This project developed an Artificial Neural Network to classify construction projects according to their schedule risk.

The complete workflow included:

1. Data preparation
2. Feature engineering
3. Problem formulation
4. Decision Tree baseline development
5. Training and testing data preparation
6. ANN architecture design
7. Model training
8. Model evaluation
9. Confusion matrix analysis
10. Model comparison
11. Classification threshold analysis
12. Business interpretation

The final ANN achieved:

- **83.00% test accuracy**
- **58.82% high-risk recall**
- **50.72% high-risk F1-score**
- **0.812 ROC-AUC**

The Decision Tree achieved lower overall accuracy but higher recall for the high-risk class.

The results demonstrate that model evaluation should consider the actual objective of the application rather than relying on a single performance metric.

Overall, the project demonstrates how an Artificial Neural Network can be used as a decision-support mechanism for construction project risk monitoring and for identifying projects that may require additional management attention.