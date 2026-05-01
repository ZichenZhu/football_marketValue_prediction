# Soccer Player Market Value Tier Prediction

This project predicts professional soccer players' market value tiers using tabular machine learning and graph neural network models. Instead of directly regressing market value, the task is framed as a five-class classification problem, where each player-season is assigned to a market-value bin.

The project compares traditional tabular baselines, neural-network baselines, and graph-based learning methods to evaluate whether club and teammate context provide additional predictive signal beyond individual player statistics.

## Project Motivation

Soccer player valuation is not determined by raw performance statistics alone. A player's value is shaped by age, position, minutes played, goals, assists, league context, club environment, and the quality of surrounding teammates.

This project explores the following question:

> Can relational team context improve market-value tier prediction compared with standard tabular models?

To answer this, the project benchmarks four model families:

1. **XGBoost** as a strong tabular baseline.
2. **MLP** as a neural tabular baseline.
3. **MLP + ClubID** to test whether explicit club identity improves prediction.
4. **Graph Neural Network (GraphSAGE)** to model teammate relationships through graph message passing.

## Dataset

The dataset is stored as:

```text
player_season_tier1.csv
```

Each row represents a player-season observation. Important fields include:

| Column | Description |
|---|---|
| `player_id` | Unique player identifier |
| `name` | Player name |
| `season` | Season of observation |
| `position` | Broad playing position |
| `sub_position` | More specific position role |
| `competition_name` | League or competition |
| `season_club_id` | Club identifier for that season |
| `appearances` | Number of appearances |
| `minutes_played` | Total minutes played |
| `minutes_per_game` | Average minutes per appearance |
| `goals` | Goals scored |
| `assists` | Assists recorded |
| `yellow_cards` | Yellow cards received |
| `red_cards` | Red cards received |
| `age` | Player age |
| `height_in_cm` | Player height |
| `foot` | Preferred foot |
| `country_of_citizenship` | Player nationality |
| `market_value_avg` | Average market value used to construct labels |

## Task Formulation

The prediction target is a five-class market-value tier label derived from `market_value_avg`.

Instead of randomly splitting the data, the project uses a temporal setup to better simulate a realistic forecasting problem. The models train on earlier seasons and are evaluated on future seasons.

| Split | Seasons |
|---|---|
| Training | 2012-13 to 2022-23 |
| Validation | 2023-24 |
| Test | 2024-25 |

The market-value bins are created using the training set distribution only, then applied to validation and test seasons. This avoids leaking future value distributions into the training process.

Approximate tier ranges used in the final evaluation:

| Bin | Market Value Range |
|---|---|
| Bin 0 | €25K-€1M |
| Bin 1 | €1M-€2.4M |
| Bin 2 | €2.4M-€4.8M |
| Bin 3 | €4.8M-€11.7M |
| Bin 4 | €11.7M+ |

## Models

### 1. XGBoost Baseline

The XGBoost model serves as the primary tree-based tabular baseline. It uses engineered numerical and categorical features to predict market-value tiers.

Main characteristics:

- Gradient-boosted decision trees.
- Handles nonlinear interactions between tabular features.
- Uses validation performance for early stopping.
- Provides a strong baseline for comparison against neural models.

Example configuration:

```python
xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    early_stopping_rounds=50
)
```

### 2. MLP Baseline

The MLP baseline treats each player-season independently. It combines normalized numerical features with embedding representations for categorical variables.

Main characteristics:

- Numerical feature normalization.
- Categorical embedding layers.
- Fully connected hidden layers.
- ReLU activations and dropout regularization.
- Five-class classification head.

This model tests whether a simple neural tabular architecture can improve over XGBoost.

### 3. MLP + ClubID

The MLP + ClubID model extends the baseline MLP by adding an explicit `season_club_id` embedding.

The purpose of this experiment is to test whether club identity alone captures meaningful contextual information. If a player's market value is partly shaped by their club environment, adding club identity should improve prediction over the plain MLP.

### 4. GraphSAGE GNN

The graph neural network represents each player-season as a node. Edges are created between players who were teammates in the same club and season.

```text
Node = player-season
Edge = two players played for the same club in the same season
```

The GNN uses GraphSAGE message passing to aggregate information from teammate nodes before predicting market-value tier.

Main characteristics:

- Player-season nodes.
- Teammate-based graph edges.
- GraphSAGE convolution layers.
- Numerical features and categorical embeddings.
- Classification head over five market-value tiers.

This model is designed to capture relational signals that tabular models may miss, such as club strength, teammate quality, and shared team environment.

## Feature Engineering

### Numerical Features

The models use player-level numerical features such as:

- Age
- Height
- Appearances
- Minutes played
- Minutes per game
- Goals
- Assists
- Yellow cards
- Red cards

Some model variants also include derived features such as `age_sq` to capture nonlinear aging effects.

### Categorical Features

Categorical variables are label-encoded and either passed directly to XGBoost or represented using embedding layers in neural models.

Examples include:

- Position
- Sub-position
- Preferred foot
- Country of citizenship
- Competition / league
- Club ID, in the MLP + ClubID variant

## Results

### Overall Test Performance

| Model | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| XGBoost | 0.482 | 0.462 |
| MLP | 0.494 | 0.474 |
| MLP + ClubID | 0.516 | 0.503 |
| GNN | **0.580** | **0.550** |

The GNN achieves the strongest overall result, outperforming the plain MLP by approximately 8.6 percentage points in test accuracy and 7.6 percentage points in macro-F1.

![Overall Test Performance Comparison](results/overall_test_performance.png)

### Per-Tier Accuracy

| Bin | Market Value Range | XGBoost | MLP | MLP + ClubID | GNN |
|---|---|---:|---:|---:|---:|
| Bin 0 | €25K-€1M | 0.683 | 0.734 | 0.680 | 0.669 |
| Bin 1 | €1M-€2.4M | 0.509 | 0.496 | 0.507 | 0.469 |
| Bin 2 | €2.4M-€4.8M | 0.270 | 0.272 | 0.350 | 0.397 |
| Bin 3 | €4.8M-€11.7M | 0.302 | 0.321 | 0.390 | 0.468 |
| Bin 4 | €11.7M+ | 0.635 | 0.646 | 0.640 | 0.785 |

![Per-Tier Accuracy Across Models](results/per_tier_accuracy.png)

### XGBoost vs. MLP Baseline Comparison

The first baseline comparison shows that the MLP slightly improves over XGBoost overall. However, the gain is modest, suggesting that player-level tabular features alone are not enough to fully capture the structure of market valuation.

![Tabular Baselines: XGBoost vs. MLP](results/xgboost_vs_mlp.png)

## Key Findings

### 1. The MLP slightly improves over XGBoost

The MLP baseline reaches 0.494 test accuracy compared with 0.482 for XGBoost. This suggests that embedding-based neural representations can help, but the improvement is limited when the model only sees each player-season independently.

### 2. Club identity provides useful context

Adding `season_club_id` improves accuracy from 0.494 to 0.516 and macro-F1 from 0.474 to 0.503. This supports the intuition that club context matters in soccer valuation. A player is not valued only by individual statistics, but also by the environment in which those statistics are produced.

### 3. The GNN performs best overall

The GraphSAGE model reaches 0.580 test accuracy and 0.550 macro-F1, outperforming all tabular and neural baselines. This suggests that teammate-based message passing captures richer contextual information than a single club-ID embedding.

### 4. The GNN is especially strong in higher-value tiers

The GNN performs particularly well in Bin 3 and Bin 4, reaching 0.468 and 0.785 per-tier accuracy respectively. This is important because higher-value players are often evaluated in relation to club strength, competition level, and peer quality. The graph structure appears to help the model recover some of this relational signal.

## Interpretation

The results suggest that soccer player market-value prediction has a relational component. Individual statistics such as minutes, goals, assists, and age are important, but they do not fully explain value.

The comparison between MLP, MLP + ClubID, and GNN is especially informative:

- The plain MLP models players as isolated observations.
- The MLP + ClubID model adds club-level identity.
- The GNN goes further by modeling the teammate network directly.

Because the GNN outperforms MLP + ClubID, the results suggest that graph message passing captures more than simple club membership. It may learn signals related to teammate quality, squad composition, and shared competitive environment.

## Repository Structure

```text
.
├── player_season_tier1.csv
├── XGBoost.ipynb
├── MLP_Baseline.ipynb
├── MLP_WithClubID.ipynb
├── GNN_Baseline.ipynb
├── results/
│   ├── overall_test_performance.png
│   ├── per_tier_accuracy.png
│   └── xgboost_vs_mlp.png
└── README.md
```

## How to Run

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost torch torch-geometric
```

Depending on your CUDA version and system environment, PyTorch Geometric may require a custom installation command. If the default installation fails, use the official PyTorch Geometric installation guide for the correct command.

### 2. Run the notebooks

Run the notebooks in the following order:

```text
XGBoost.ipynb
MLP_Baseline.ipynb
MLP_WithClubID.ipynb
GNN_Baseline.ipynb
```

Each notebook loads `player_season_tier1.csv`, prepares the temporal train/validation/test split, trains the corresponding model, and reports validation/test accuracy and macro-F1.

### 3. Save result figures

To display the result figures correctly on GitHub, save the charts under the following paths:

```text
results/overall_test_performance.png
results/per_tier_accuracy.png
results/xgboost_vs_mlp.png
```

The README image links assume this folder structure.

## Future Improvements

Possible extensions include:

- Predicting continuous market value through regression instead of tier classification.
- Adding previous-season market value as a lagged feature.
- Incorporating transfer history, contract length, injury history, and international appearances.
- Comparing teammate graphs with alternative graph definitions, such as feature-KNN graphs or transfer-network graphs.
- Testing temporal graph neural networks to model player development across seasons.
- Running systematic hyperparameter search over embedding size, hidden dimension, dropout, learning rate, and GraphSAGE depth.
- Evaluating calibration and confusion matrices to better understand which market-value tiers are most difficult to distinguish.

## Summary

This project benchmarks tabular and graph-based machine learning models for soccer player market-value tier prediction. The strongest result comes from the teammate-edge GraphSAGE model, which achieves 0.580 test accuracy and 0.550 macro-F1 on the 2024-25 test season.

The improvement over XGBoost, plain MLP, and MLP + ClubID suggests that relational team context provides meaningful predictive signal in player valuation.
