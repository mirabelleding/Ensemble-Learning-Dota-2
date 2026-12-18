# Ensemble Learning for Dota 2

## Overview

Dota 2 match outcome prediction using a heterogeneous stacking ensemble
combining deep neural networks, gradient boosting and logistic regression.

The project incorporates domain-specific feature engineering, gameplay
statistics, team composition modelling and Bayesian hyperparameter
optimization.

## Methodology

- **Feature Engineering:** Constructed features capturing lane dominance,
  resource efficiency, player positioning and relative team statistics.
- **Team Composition Modelling:** Estimated team strength using logistic
  regression over hero selections.
- **Neural Network Optimization:** Applied Bayesian optimization to network
  depth, hidden-layer dimensions, dropout rates and learning rates.
- **Gradient Boosting:** Implemented LightGBM to capture nonlinear
  relationships and feature interactions.
- **Ensemble Learning:** Combined model-generated probabilities through
  a logistic regression meta-model.

## Model Architecture

| Component | Implementation |
|---|---|
| Neural Network | Deep feedforward network with batch normalization, ReLU and dropout |
| Gradient Boosting | LightGBM |
| Meta-Model | Logistic Regression |
| Ensemble Strategy | Probability-based stacking |

The neural network and LightGBM independently estimate the probability
of a Radiant victory. Their predictions serve as inputs to the logistic
regression meta-model.

## Model Evaluation

Model performance is assessed using classification accuracy and ROC AUC.

The notebook preserves the original model development workflow.
The recorded validation results are preliminary, as the stacking and
feature estimation procedures require independent validation to establish
generalization performance.

## Model Development

- [Jupyter Notebook](artifact/model_development.ipynb)