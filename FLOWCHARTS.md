# Project Flowcharts

## A. End-to-end engineering cycle

```mermaid
flowchart TD
    A[Problem definition: estimate house price] --> B[Collect housing dataset]
    B --> C[Validate columns and data types]
    C --> D[EDA: distributions, correlations, outliers]
    D --> E[Feature preparation]
    E --> F[Train-test split]
    F --> G[Preprocessing pipeline]
    G --> H[Train candidate regression models]
    H --> I[Evaluate: MAE, RMSE, R2]
    I --> J{Choose best model}
    J -->|Lowest RMSE with sensible R2| K[Use best model]
    K --> L[Streamlit prediction interface]
    L --> M[Monitor and retrain with new data]
```

## B. Prediction request flow

```mermaid
flowchart TD
    A[User opens web app] --> B[Enter area, rooms, age, location]
    B --> C[Validate input]
    C --> D{Input valid?}
    D -->|No| E[Show validation message]
    D -->|Yes| F[Pass row to fitted ML pipeline]
    F --> G[Impute and encode features]
    G --> H[Regression model predicts price]
    H --> I[Display estimated price]
```

## C. Model training flow

```mermaid
flowchart TD
    A[Prepared dataset] --> B[Separate X features and y target]
    B --> C[80% training / 20% test]
    C --> D[Fit preprocessing on training data]
    D --> E1[Ridge Regression]
    D --> E2[Random Forest]
    D --> E3[Gradient Boosting]
    E1 --> F[Evaluate on same test set]
    E2 --> F
    E3 --> F
    F --> G[Compare MAE, RMSE and R2]
    G --> H[Select lowest-RMSE model]
```
