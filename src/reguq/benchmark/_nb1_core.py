# mypy: ignore-errors
# ruff: noqa  (verbatim notebook-1 cells: kept as the notebook runs them, not linted)
"""Notebook 1 (Optuna AutoSampler tuning), v2.0: cells 4, 12, 13, 15 and 19, ported verbatim.

Only two lines differ from the notebook, both output folders (were Google Drive paths):
``model_save_dir`` -> ``MODEL_SAVE_DIR`` and ``output_dir`` -> ``OUTPUT_DIR``. ``optunahub`` is the
vendored stand-in (reguq._vendor.optunahub_shim), so the AutoSampler is the exact version the
notebook ran with and no download happens. ``reguq.benchmark.nb1`` sets the constants and calls
``hyperparameter_tuning_all``, ``get_best_models_and_predict`` and ``plot_best_scores``.
"""

MODEL_SAVE_DIR = "models"
OUTPUT_DIR = "."
TARGET_LABEL = "target"
feature_names: list = []

# ---- cell 4 (imports) ----
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ngboost
import gpboost
from scipy.stats import randint
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold  # FIX 1
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from gpboost import GPBoostRegressor
from ngboost import NGBRegressor
import optuna
from .._vendor import optunahub_shim as optunahub  # reguq: vendored AutoSampler (VENDORED.md)
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV
from interpret import show
from interpret.blackbox import LimeTabular, ShapKernel
from optuna.samplers import RandomSampler
import random
import time
from ngboost.distns import Normal
from ngboost.scores import LogScore
from scipy.stats import norm
from interpret import set_visualize_provider
from interpret.provider import InlineProvider
from interpret.glassbox import ExplainableBoostingRegressor
from interpret import show
import plotly.express as px
from io import BytesIO
from openpyxl import Workbook, load_workbook
import os
from openpyxl.drawing.image import Image as openpyxlImage
import warnings
import xlsxwriter
from openpyxl.drawing.image import Image
from pgbm.sklearn import HistGradientBoostingRegressor
import torch
from pgbm.torch import PGBM
import plotly.graph_objects as go
warnings.filterwarnings('ignore')
import pickle
import json
from pytorch_tabnet import TabNetRegressor

# ---- cell 12 ----
# FIX B1: helper was used in this notebook but never defined (NameError after the first model).
# Copied unchanged from the other notebooks of this project.
def _ensure_excel_file(path):
    import os
    import pandas as pd
    if not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        pd.DataFrame().to_excel(path)
    return path

import os

def _ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path

import os
def plot_best_scores(best_scores_ran, excel_file_path):
    # Extract the best pruner for each model based on RMSE and correlation coefficient
    best_rmse_scores = {}
    best_corr_coef_scores = {}

    for (model_name, pruner_name), scores in best_scores_ran.items():
        # Initialize if not already present
        if model_name not in best_rmse_scores:
            best_rmse_scores[model_name] = (scores['test_rmse'], pruner_name)
        if model_name not in best_corr_coef_scores:
            best_corr_coef_scores[model_name] = (scores['test_corr_coef'], pruner_name)

        # Update if better scores are found
        if scores['test_rmse'] < best_rmse_scores[model_name][0]:
            best_rmse_scores[model_name] = (scores['test_rmse'], pruner_name)
        if scores['test_corr_coef'] > best_corr_coef_scores[model_name][0]:
            best_corr_coef_scores[model_name] = (scores['test_corr_coef'], pruner_name)

    # Prepare data for plotting
    model_names_rmse = [f"{model} ({pruner})" for model, (rmse, pruner) in best_rmse_scores.items()]
    rmse_values = [rmse for rmse, _ in best_rmse_scores.values()]

    model_names_corr = [f"{model} ({pruner})" for model, (corr, pruner) in best_corr_coef_scores.items()]
    corr_values = [corr for corr, _ in best_corr_coef_scores.values()]

    # Plot RMSE
    plt.figure(figsize=(12, 6))
    bars_rmse = plt.bar(model_names_rmse, rmse_values, color='skyblue')

    # Highlight the best model
    best_rmse_index = np.argmin(rmse_values)
    bars_rmse[best_rmse_index].set_color('orange')

    # Annotate the bars with the RMSE scores
    for i, bar in enumerate(bars_rmse):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.05,
                 f'{rmse_values[i]:.5f}', ha='center', va='bottom', color='black')

    # Add labels and title for the RMSE bar chart
    plt.xlabel('Model (Pruner)')
    plt.ylabel('Test RMSE')
    plt.title('Best Test RMSE for Each Model')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    rmse_image_path = 'rmse_plot.png'
    _ensure_parent_dir(rmse_image_path)
    plt.savefig(_ensure_parent_dir(rmse_image_path))
    plt.close()

    # Plot Correlation Coefficient
    plt.figure(figsize=(12, 6))
    bars_corr = plt.bar(model_names_corr, corr_values, color='lightgreen')

    # Highlight the best model
    best_corr_index = np.argmax(corr_values)
    bars_corr[best_corr_index].set_color('orange')

    # Annotate the bars with the correlation coefficient scores
    for i, bar in enumerate(bars_corr):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.05,
                 f'{corr_values[i]:.5f}', ha='center', va='bottom', color='black')

    # Add labels and title for the correlation coefficient bar chart
    plt.xlabel('Model (Pruner)')
    plt.ylabel('Correlation Coefficient')
    plt.title('Best Correlation Coefficient for Each Model')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    corr_image_path = 'corr_plot.png'
    _ensure_parent_dir(corr_image_path)
    plt.savefig(_ensure_parent_dir(corr_image_path))
    plt.close()

    # Load the existing Excel file
    workbook = load_workbook(_ensure_excel_file(excel_file_path))

    # Create a new sheet for the plots
    sheet_name = 'Best Models Plots'
    if sheet_name in workbook.sheetnames:
        sheet = workbook[sheet_name]
    else:
        sheet = workbook.create_sheet(title=sheet_name)

    # Insert images into the new Excel sheet
    img_rmse = Image(rmse_image_path)
    img_corr = Image(corr_image_path)

    # Insert images
    sheet.add_image(img_rmse, 'A1')
    sheet.add_image(img_corr, 'A20')  # Adjust the position as needed

    # Save the workbook
    _ensure_parent_dir(excel_file_path)
    workbook.save(_ensure_parent_dir(excel_file_path))

    # Clean up the image files
    if os.path.exists(str(rmse_image_path)): os.remove(str(rmse_image_path))
    if os.path.exists(str(corr_image_path)): os.remove(str(corr_image_path))

# Example usage
# plot_best_scores(best_scores_ran, 'path_to_your_excel_file.xlsx')

# ---- cell 13 ----
import os

def _ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path

import os
def generate_interpretml_explanations_summary_pruners(
    results_dict, X_train, y_train, X_test, feature_names, instance_indices=None, excel_file_path=None
):
    if instance_indices is None:
        instance_indices = range(len(X_test))
    elif isinstance(instance_indices, int):
        instance_indices = [instance_indices]

    valid_indices = [idx for idx in instance_indices if 0 <= idx < len(X_test)]
    if not valid_indices:
        print("No valid instance indices provided.")
        return

    if isinstance(X_test, pd.DataFrame):
        instances_to_explain = X_test.iloc[valid_indices]
    else:
        instances_to_explain = X_test[valid_indices]

    best_model_pruners = {}
    for model_key, model_info in results_dict.items():
        if isinstance(model_key, tuple):
            model_name, pruner_name = model_key
        else:
            model_name = model_key
            pruner_name = None

        best_score = model_info.get('best_score')
        if best_score is None:
            print(f"No 'best_score' found for {model_key}. Skipping this combination.")
            continue

        if model_name not in best_model_pruners:
            best_model_pruners[model_name] = {
                'pruner_name': pruner_name,
                'model_info': model_info,
                'best_score': best_score
            }
        else:
            current_best_score = best_model_pruners[model_name]['best_score']
            if best_score < current_best_score:
                best_model_pruners[model_name] = {
                    'pruner_name': pruner_name,
                    'model_info': model_info,
                    'best_score': best_score
                }

    for model_name, info in best_model_pruners.items():
        pruner_name = info['pruner_name']
        model_info = info['model_info']
        best_params = dict(model_info['best_params'])  # don't mutate original!
        model_class = model_classes.get(model_name)

        if model_class is None:
            print(f"Model {model_name} is not supported or not available.")
            continue

        if model_name == 'CatBoost':
            best_params['verbose'] = 0

        # ------- Main model fit logic ---------
        if model_name == "TabNet":
            # TabNet: reshape y, fit, flatten pred for LIME/SHAP, etc.
            y_train_tabnet = np.array(y_train).reshape(-1, 1)
            try:
                model = model_class(**{k: v for k, v in best_params.items() if k != "verbose"})
            except TypeError:
                model = model_class()
            model.fit(np.array(X_train), y_train_tabnet, max_epochs=100, patience=10, batch_size=1024, eval_set=[(np.array(X_train), y_train_tabnet)])
            def predict_fn(data):
                preds = model.predict(np.array(data))
                # flatten for interpreters
                return preds.flatten()
        else:
            try:
                model = model_class(**best_params)
            except TypeError:
                model = model_class()
            model.fit(X_train, y_train)
            def predict_fn(data):
                return model.predict(data)

        if isinstance(X_train, pd.DataFrame):
            data_for_explainer = X_train.values
        else:
            data_for_explainer = X_train

        if isinstance(instances_to_explain, pd.DataFrame):
            data_for_explanation = instances_to_explain.values
        else:
            data_for_explanation = instances_to_explain

        # Generate LIME explanations
        lime_explainer = LimeTabular(
            predict_fn,
            data=data_for_explainer,
            feature_names=feature_names,
            random_state=1,
            mode='regression'
        )
        lime_explanation = lime_explainer.explain_local(data_for_explanation)

        feature_importances_lime = {}
        num_instances = len(valid_indices)
        for idx in range(num_instances):
            explanation = lime_explanation.data(idx)
            for feature_name, feature_score in zip(explanation['names'], explanation['scores']):
                feature_importances_lime[feature_name] = feature_importances_lime.get(feature_name, 0) + abs(feature_score)
        feature_importances_lime = {k: v / num_instances for k, v in feature_importances_lime.items()}
        feature_importances_lime = {k: round(v, 3) for k, v in feature_importances_lime.items()}

        # Generate SHAP explanations using ShapKernel
        try:
            shap_explainer = ShapKernel(predict_fn, data_for_explainer, feature_names=feature_names)
            shap_explanation = shap_explainer.explain_local(data_for_explanation)

            feature_importances_shap = {}
            for idx in range(num_instances):
                explanation = shap_explanation.data(idx)
                for feature_name, feature_score in zip(explanation['names'], explanation['scores']):
                    feature_importances_shap[feature_name] = feature_importances_shap.get(feature_name, 0) + abs(feature_score)

            feature_importances_shap = {k: v / num_instances for k, v in feature_importances_shap.items()}
            feature_importances_shap = {k: round(v, 3) for k, v in feature_importances_shap.items()}
        except Exception as e:
            print(f"Could not compute SHAP values for model {model_name}: {e}")
            feature_importances_shap = {}

        # Plot LIME and SHAP feature importances side by side
        fig, axes = plt.subplots(1, 2, figsize=(34, 36))

        # Plot LIME feature importances
        lime_importances_df = pd.DataFrame.from_dict(
            feature_importances_lime, orient='index', columns=['importance']
        )
        lime_importances_df.sort_values(by='importance', ascending=False, inplace=True)
        lime_importances_df.plot(kind='bar', legend=False, color='skyblue', ax=axes[0])
        axes[0].set_title(f"LIME Feature Importances for {model_name}")
        axes[0].set_ylabel("Average Absolute Importance Score")
        axes[0].set_xlabel("Features")
        axes[0].tick_params(axis='x', rotation=45)

        for p in axes[0].patches:
            height = p.get_height()
            axes[0].annotate(f'{height:.3f}',
                             (p.get_x() + p.get_width() / 2., height),
                             ha='center', va='bottom', fontsize=8)

        # Plot SHAP feature importances
        shap_importances_df = pd.DataFrame.from_dict(
            feature_importances_shap, orient='index', columns=['importance']
        )
        shap_importances_df.sort_values(by='importance', ascending=False, inplace=True)
        shap_importances_df.plot(kind='bar', legend=False, color='orange', ax=axes[1])
        axes[1].set_title(f"SHAP Feature Importances for {model_name}")
        axes[1].set_ylabel("Average Absolute SHAP Value")
        axes[1].set_xlabel("Features")
        axes[1].tick_params(axis='x', rotation=45)

        for p in axes[1].patches:
            height = p.get_height()
            axes[1].annotate(f'{height:.3f}',
                             (p.get_x() + p.get_width() / 2., height),
                             ha='center', va='bottom', fontsize=8)

        plt.tight_layout()

        # Save plots as images
        image_path = f'feature_importances_{model_name}.png'
        fig.savefig(_ensure_parent_dir(image_path))
        plt.close(fig)

        # Optionally insert images and scores into an Excel file
        if excel_file_path:
            workbook = load_workbook(_ensure_excel_file(excel_file_path))
            sheet_name = f'{model_name} Explanations'
            if sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
            else:
                sheet = workbook.create_sheet(title=sheet_name)

            # Insert images into the new Excel sheet
            img = Image(image_path)
            sheet.add_image(img, 'A1')

            # Create a new sheet for feature importance scores
            scores_sheet_name = f'{model_name} Scores'
            if scores_sheet_name in workbook.sheetnames:
                scores_sheet = workbook[scores_sheet_name]
            else:
                scores_sheet = workbook.create_sheet(title=scores_sheet_name)

            # Write LIME scores
            scores_sheet.append(['Feature', 'LIME Importance'])
            for feature, importance in feature_importances_lime.items():
                scores_sheet.append([feature, importance])

            # Write SHAP scores if available
            if feature_importances_shap:
                scores_sheet.append(['Feature', 'SHAP Importance'])
                for feature, importance in feature_importances_shap.items():
                    scores_sheet.append([feature, importance])

            # Save the workbook
            _ensure_parent_dir(excel_file_path)
            workbook.save(_ensure_parent_dir(excel_file_path))

            # Clean up the image file
            if os.path.exists(str(image_path)): os.remove(str(image_path))

# ---- cell 15 ----
import os

def _ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path

import os
import joblib

def mseloss_objective(yhat, y, sample_weight=None):
    if not torch.is_tensor(yhat):
        yhat = torch.from_numpy(np.array(yhat)).float()
    if not torch.is_tensor(y):
        y = torch.from_numpy(np.array(y)).float()
    gradient = yhat - y
    hessian = torch.ones_like(yhat)
    return gradient, hessian


def rmseloss_metric(yhat, y, sample_weight=None):
    if not torch.is_tensor(yhat):
        yhat = torch.from_numpy(np.array(yhat)).float()
    if not torch.is_tensor(y):
        y = torch.from_numpy(np.array(y)).float()
    loss = torch.sqrt(torch.mean((yhat - y) ** 2))
    return loss


def hyperparameter_tuning_all(X_train, y_train, X_test, y_test, excel_path):

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)

    # ================= NEW =================
    model_save_dir = MODEL_SAVE_DIR  # reguq: was "./drive/MyDrive/.../hyperparameter_tuning/models"
    os.makedirs(model_save_dir, exist_ok=True)
    best_rmse_tracker = {}
    # =======================================

    models = {
        'Random Forest': (RandomForestRegressor, {
            'n_estimators': [100, 200, 300, 500, 700],
            'criterion': ['squared_error', 'absolute_error', 'friedman_mse', 'poisson'],
            'max_depth': [None, 10, 20, 30, 40],
            'min_samples_split': [2, 5, 10, 0.01],
            'min_samples_leaf': [1, 3, 5, 0.01],
            'min_weight_fraction_leaf': [0.0, 0.01, 0.1, 0.2],
            'max_features': [1.0, 'sqrt', 'log2', 0.3, 0.5],
            'max_leaf_nodes': [None, 50, 100, 200],
            'min_impurity_decrease': [0.0, 0.01, 0.1, 0.2],
            'n_jobs': [-1],
            'random_state': [42],
            'verbose': [0],
            'warm_start': [False],
            'ccp_alpha': [0.0, 0.001, 0.01, 0.05, 0.1]
        }),
        'Gradient Boosting': (GradientBoostingRegressor, {
            'loss': ['squared_error', 'absolute_error', 'huber'],  # FIX 3: 'quantile' removed (point model must target the mean)
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'n_estimators': [100, 200, 300, 500, 700],
            'subsample': [1.0, 0.9, 0.7, 0.5],
            'criterion': ['friedman_mse', 'squared_error'],
            'min_samples_split': [2, 5, 10, 0.01],
            'min_samples_leaf': [1, 3, 5, 0.01],
            'min_weight_fraction_leaf': [0.0, 0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7, 10],
            'min_impurity_decrease': [0.0, 0.01, 0.1],
            'init': [None],
            'random_state': [42],
            'max_features': [None, 'sqrt', 'log2', 0.5],
            'alpha': [0.9, 0.5, 0.1],
            'verbose': [0],
            'max_leaf_nodes': [None, 10, 30, 50],
            'warm_start': [False],
            'validation_fraction': [0.1],
            'n_iter_no_change': [None, 10, 20],
            'tol': [1e-4, 1e-3],
            'ccp_alpha': [0.0, 0.001, 0.01]
        }),
        'XGBoost': (XGBRegressor, {
            'n_estimators': [100, 200, 300, 400, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.15],
            'max_depth': [3, 5, 7],
            'min_child_weight': [1, 3, 5],
            'gamma': [0, 0.1, 0.5, 1],
            'subsample': [0.5, 0.6, 0.7, 0.8, 0.9],
            'colsample_bytree': [0.5, 0.7, 0.9],
            'colsample_bylevel': [0.5, 0.7, 0.9],
            'reg_alpha': [0, 0.01, 0.1, 1],
            'reg_lambda': [0.1, 1, 5, 10],
            'objective': ['reg:squarederror'],
            'random_state': [42],
            'n_jobs': [-1]
        }),
        'LightGBM': (LGBMRegressor, {
            'n_estimators': [100, 200, 300, 400, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.15],
            'num_leaves': [15, 31, 63],
            'max_depth': [3, 5, 7, -1],
            'min_child_samples': [1, 5, 10, 20],
            'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.5, 0.7, 0.9, 1.0],
            'reg_alpha': [0, 0.01, 0.1, 1],
            'reg_lambda': [0, 0.1, 1, 10],
            'min_child_weight': [1e-5, 1e-3, 1e-2, 1e-1],
            'bagging_freq': [0, 1, 5],
            'objective': ['regression'],
            'random_state': [42],
            'n_jobs': [-1],
            'verbose': [-1]
        }),
        'GPBoost': (GPBoostRegressor, {
            'n_estimators': [100, 200, 300, 400, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.15],
            'max_depth': [3, 5, 7, -1],
            'num_leaves': [15, 31, 63],
            'min_child_samples': [1, 5, 10, 20],
            'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.5, 0.7, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 0.5, 1.0],
            'reg_lambda': [0, 0.1, 0.5, 1.0],
            'min_child_weight': [1e-5, 1e-3, 1e-2, 1e-1],
            'random_state': [42],
            'n_jobs': [-1],
            'verbose': [-1]
        }),
        'CatBoost': (CatBoostRegressor, {
            'iterations': [200, 500, 1000],
            'learning_rate': [0.01, 0.03, 0.05, 0.1],
            'depth': [4, 6, 8, 10],
            'l2_leaf_reg': [1, 3, 5, 7, 9],
            'border_count': [32, 64, 128],
            'min_data_in_leaf': [1, 5, 10, 20],
            'rsm': [0.6, 0.8, 1.0],
            'bagging_temperature': [0, 1, 10],
            'random_seed': [42],
            'verbose': [0]
        }),
        'NGBoost': (NGBRegressor, {
            'n_estimators': [200, 500, 1000],
            'learning_rate': [0.01, 0.03, 0.05, 0.1],
            'natural_gradient': [True, False],
            'minibatch_frac': [0.5, 0.7, 0.9, 1.0],
            'col_sample': [0.5, 0.7, 0.9, 1.0],
            'Dist': [Normal],
            'Score': [LogScore],
            'random_state': [42],
            'verbose': [0]
        }),
        'TabNet': (TabNetRegressor, {
            'n_d': [8, 16, 32, 64],
            'n_a': [8, 16, 32, 64],
            'n_steps': [3, 5, 7, 10],
            'gamma': [1.0, 1.3, 1.5, 2.0],
            'lambda_sparse': [1e-4, 1e-3, 1e-2],
            'optimizer_params': [{'lr': 2e-2}], # Fixed learning rate as recommended
            'mask_type': ['sparsemax', 'entmax'],
            'n_shared': [1, 2, 3],
            'n_independent': [1, 2, 3],
            'scheduler_params': [{"step_size": 10, "gamma": 0.9}],
            'scheduler_fn': [torch.optim.lr_scheduler.StepLR],
            'seed': [42],
            'verbose': [0]
        }),
        'HistGradientBoosting': (HistGradientBoostingRegressor, {
            'learning_rate': [0.01, 0.05, 0.1, 0.15],
            'max_iter': [100, 200, 300, 400, 500],
            'max_depth': [3, 5, 7, None],
            'min_samples_leaf': [5, 10, 20],
            'max_leaf_nodes': [15, 31, 63, None],
            'l2_regularization': [0.0, 0.1, 0.5, 1.0],
            'max_bins': [64, 128, 255],
            'early_stopping': [True, False],
            'validation_fraction': [0.1, 0.2],
            'n_iter_no_change': [5, 10, 15],
            'loss': ['squared_error'],
            'random_state': [42],
            'verbose': [0]
        }),
        'PGBM': (PGBM, {})
    }

    pruners = [
        optuna.pruners.MedianPruner(),
        optuna.pruners.NopPruner(),
        optuna.pruners.PatientPruner(optuna.pruners.MedianPruner(), patience=3),
        optuna.pruners.PercentilePruner(25.0),
        optuna.pruners.SuccessiveHalvingPruner(),
        optuna.pruners.HyperbandPruner(),
        optuna.pruners.ThresholdPruner(upper=float(np.var(y_train))),  # FIX 2: was lower=0.1 (pruned the BEST trials); now prunes trials worse than predicting the mean
        optuna.pruners.WilcoxonPruner()
    ]

    best_scores = {}
    predictions_df = pd.DataFrame({'Actual': y_test})
    timing_records = []
    pruning_records = []  # FIX 2: completed / pruned trial counts per model x pruner (new Excel sheet)

    # FIX 1: hyper-parameters are scored by 5-fold CV on the TRAINING data only.
    # The test set is used once, after tuning, to evaluate the chosen model.
    cv_splits = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X_train))

    def _fit_model(model_name, model_class, params, X_fit, y_fit):
        if model_name == 'PGBM':
            m = PGBM()
            m.train((X_fit, y_fit), objective=mseloss_objective, metric=rmseloss_metric, params=params)
        else:
            m = model_class(**params)
            if model_name == 'TabNet':
                m.fit(X_fit, y_fit.reshape(-1, 1))
            else:
                m.fit(X_fit, y_fit)
        return m

    def _predict(model_name, m, X):
        p = m.predict(X)
        if torch.is_tensor(p):
            p = p.detach().cpu().numpy()
        return np.asarray(p).ravel()

    # =========================================================
    # FIX B14 (speed only, approved 2026-11-22). The search, the 5-fold CV, the pruners and the choice of the
    # best model (lowest CV error) are unchanged.
    # (1) Each model keeps a table: parameter set -> its fold MSEs (and its full-training-set refit). A set that
    #     another pruner's study, or the same study, already scored is not trained again: the study receives the
    #     same fold values, so the pruners decide the same way and Optuna suggests the same next trials.
    #     On pile, 66% of completed trials repeated an already-scored parameter set.
    # (2) Models are tuned 2 at a time in separate processes (Kaggle CPU: 2 cores x 2 threads), longest first.
    #     Each model still runs its 8 pruner studies in order, each with its own seed-42 sampler. Logs and all
    #     outputs (Excel sheets, plots, best_params, saved models) are gathered in the original model order.
    # Was: 80 studies one after another on one core, re-training every repeated parameter set.
    # =========================================================
    import io, contextlib, logging, shutil
    N_TUNE_WORKERS = 2
    _LONGEST_FIRST = ['PGBM', 'NGBoost', 'TabNet']
    refit_cache_dir = os.path.join(model_save_dir, "_refit_cache")

    def _params_key(params):
        return repr(sorted(params.items(), key=lambda kv: kv[0]))

    def _cv_mse(trial, model_name, model_class, params, pruner_name, rmse_trial_history, fold_cache):
        cached = fold_cache.setdefault(_params_key(params), [])  # FIX B14: fold MSEs already computed for these params
        fold_mse = []
        for k, (tr_idx, va_idx) in enumerate(cv_splits):
            if k < len(cached):
                fold_mse.append(cached[k])
            else:
                m = _fit_model(model_name, model_class, params, X_train[tr_idx], y_train[tr_idx])
                fold_mse.append(mean_squared_error(y_train[va_idx], _predict(model_name, m, X_train[va_idx])))
                cached.append(fold_mse[-1])
            # FIX 2: report progress after every fold so the pruner can stop bad trials early.
            # WilcoxonPruner compares per-fold values; the others use the running mean.
            trial.report(fold_mse[-1] if pruner_name == 'WilcoxonPruner' else float(np.mean(fold_mse)), k)
            if trial.should_prune():
                rmse_trial_history[pruner_name].append(np.nan)
                raise optuna.TrialPruned()
        return float(np.mean(fold_mse))

    def _keep_if_best(model_name, model_class, params, pruner_name, rmse, best_rmse_tracker, refit_cache):
        # ===== SAVE BEST MODEL (best CV score), refit on the FULL training set =====
        if rmse < best_rmse_tracker[(model_name, pruner_name)]:
            best_rmse_tracker[(model_name, pruner_name)] = rmse
            save_path = os.path.join(model_save_dir, f"{model_name}_{pruner_name}_BEST.pkl")
            _ensure_parent_dir(save_path)
            key = _params_key(params)
            if key not in refit_cache:  # FIX B14: refit each parameter set once, then copy
                refit_cache[key] = os.path.join(refit_cache_dir, f"{model_name}_{len(refit_cache)}.pkl")
                joblib.dump(_fit_model(model_name, model_class, params, X_train, y_train), _ensure_parent_dir(refit_cache[key]))
            shutil.copyfile(refit_cache[key], save_path)

    def _tune_one_model(model_name, model_class, param_space):
        # FIX B14: one model, its 8 pruner studies; returns its outputs + its printed log
        import __main__  # in a worker process: make the notebook's PGBM loss functions findable by name,
        __main__.mseloss_objective = mseloss_objective  # so saved PGBM models can be pickled (and are loaded
        __main__.rmseloss_metric = rmseloss_metric      # back in the notebook exactly as before)
        best_scores_m, pred_cols, timing_m, pruning_m = {}, {}, [], []
        best_rmse_tracker, fold_cache, refit_cache = {}, {}, {}
        _buf = io.StringIO()
        _handler = logging.StreamHandler(_buf)
        _handler.setFormatter(logging.Formatter("[%(levelname)1.1s %(asctime)s] %(message)s"))
        optuna.logging.disable_default_handler()
        optuna.logging.get_logger("optuna").addHandler(_handler)
        try:
            with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):

                rmse_trial_history = {p.__class__.__name__: [] for p in pruners}

                for pruner in pruners:
                    pruner_name = pruner.__class__.__name__
                    print(f"Running Optuna for {model_name} with {pruner_name}...")
                    start_time = time.time()

                    best_rmse_tracker[(model_name, pruner_name)] = np.inf

                    sampler = optunahub.load_module("samplers/auto_sampler").AutoSampler(seed=42)  # FIX 2: seeded -> reproducible
                    study = optuna.create_study(direction='minimize', sampler=sampler, pruner=pruner)

                    if model_name == 'PGBM':

                        def pgbm_objective(trial):
                            params = {
                                    'n_estimators': trial.suggest_categorical('n_estimators', [100, 200, 300, 500]),
                                    'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.05, 0.1, 0.15]),
                                    'max_leaves': trial.suggest_int('max_leaves', 15, 63),
                                    'min_split_gain': trial.suggest_categorical('min_split_gain', [0.0, 0.1, 0.5, 1.0]),
                                    'reg_lambda': trial.suggest_categorical('reg_lambda', [0.1, 1.0, 5.0, 10.0]),
                                    'feature_fraction': trial.suggest_categorical('feature_fraction', [0.5, 0.7, 0.9, 1.0]),
                                    'bagging_fraction': trial.suggest_categorical('bagging_fraction', [0.5, 0.7, 0.9, 1.0]),
                                    'tree_correlation': trial.suggest_categorical('tree_correlation', [0.0, 0.1, 0.2, 0.3]),
                                    'min_data_in_leaf': trial.suggest_categorical('min_data_in_leaf', [3, 5, 10, 20]),
                                    'max_bin': trial.suggest_categorical('max_bin', [64, 128, 256]),
                                    'distribution': trial.suggest_categorical('distribution', ['normal', 'studentt', 'laplace']),
                                    'objective': 'mse',
                                    'metric': 'rmse',
                                    'random_state': 42,
                                    'verbose': 0
                                }

                            # FIX 1: CV on training data (was: fit on train, score on TEST)
                            mse = _cv_mse(trial, model_name, None, params, pruner_name, rmse_trial_history, fold_cache)
                            rmse = np.sqrt(mse)

                            rmse_trial_history[pruner_name].append(rmse)
                            _keep_if_best(model_name, None, params, pruner_name, rmse, best_rmse_tracker, refit_cache)

                            return mse

                        study.optimize(pgbm_objective, n_trials=50)

                    else:

                        def objective(trial):
                            params = {}
                            for key, values in param_space.items():
                                params[key] = trial.suggest_categorical(key, values)

                            # FIX 1: CV on training data (was: fit on train, score on TEST)
                            mse = _cv_mse(trial, model_name, model_class, params, pruner_name, rmse_trial_history, fold_cache)
                            rmse = np.sqrt(mse)

                            rmse_trial_history[pruner_name].append(rmse)
                            _keep_if_best(model_name, model_class, params, pruner_name, rmse, best_rmse_tracker, refit_cache)

                            return mse

                        study.optimize(objective, n_trials=50)

                    elapsed_time = time.time() - start_time

                    # FIX B13 (non-math): if the pruner stopped EVERY trial, no model was saved and the load below
                    # crashed (FileNotFoundError). Record the pair as "all trials pruned" and skip it; each model
                    # still has NopPruner (never prunes), so the other notebooks always find params for it.
                    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
                        print(f"  {model_name} / {pruner_name}: all {len(study.trials)} trials pruned - pair skipped")
                        pruning_m.append({
                            'Model': model_name, 'Pruner': pruner_name,
                            'Trials': len(study.trials), 'Completed': 0, 'Pruned': len(study.trials),
                            'Pruned_%': 100.0, 'Best_CV_RMSE': np.nan, 'Test_RMSE': np.nan,
                            'Tuning_Time_Seconds': round(elapsed_time, 1),
                        })
                        timing_m.append({'Model': model_name, 'Pruner': pruner_name, 'Tuning_Time_Seconds': elapsed_time})
                        continue

                    # Load frozen model (NO RETRAIN)
                    best_model = joblib.load(
                        os.path.join(model_save_dir, f"{model_name}_{pruner_name}_BEST.pkl")
                    )

                    y_pred = _predict(model_name, best_model, X_test)  # test set used ONCE, here

                    mse = mean_squared_error(y_test, y_pred)
                    rmse = np.sqrt(mse)
                    corr_coef = np.corrcoef(y_test, y_pred)[0, 1]


                    pred_cols[f'{model_name}_{pruner_name}_Predicted'] = y_pred

                    # FIX 2: pruning statistics for the new Excel sheet
                    n_complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
                    n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
                    pruning_m.append({
                        'Model': model_name, 'Pruner': pruner_name,
                        'Trials': len(study.trials), 'Completed': n_complete, 'Pruned': n_pruned,
                        'Pruned_%': round(100.0 * n_pruned / max(len(study.trials), 1), 1),
                        'Best_CV_RMSE': float(np.sqrt(study.best_value)),
                        'Test_RMSE': float(rmse),
                        'Tuning_Time_Seconds': round(elapsed_time, 1),
                    })

                    best_scores_m[(model_name, pruner_name)] = {
                        'best_score': study.best_value,  # FIX 1: CV MSE on train (was TEST MSE)
                        'cv_rmse': float(np.sqrt(study.best_value)),
                        'best_params': study.best_params,
                        'test_mse': mse,
                        'test_rmse': rmse,
                        'test_corr_coef': corr_coef,
                        'pruner': pruner_name
                    }

                    timing_m.append({
                        'Model': model_name,
                        'Pruner': pruner_name,
                        'Tuning_Time_Seconds': elapsed_time
                    })
        finally:
            optuna.logging.get_logger("optuna").removeHandler(_handler)
            optuna.logging.enable_default_handler()
        return {'log': _buf.getvalue(), 'rmse_trial_history': rmse_trial_history, 'best_scores': best_scores_m,
                'pred_cols': pred_cols, 'timing': timing_m, 'pruning': pruning_m}

    _order = sorted(models, key=lambda m: _LONGEST_FIRST.index(m) if m in _LONGEST_FIRST else len(_LONGEST_FIRST))
    optunahub.load_module("samplers/auto_sampler")  # download once, before the workers start
    if N_TUNE_WORKERS > 1:
        from joblib import Parallel, delayed
        try:
            from joblib import parallel_config
            _ctx = parallel_config(backend="loky", inner_max_num_threads=max(1, (os.cpu_count() or 2) // N_TUNE_WORKERS))
        except ImportError:
            _ctx = contextlib.nullcontext()
        print(f"Tuning {len(_order)} models, {N_TUNE_WORKERS} at a time (logs are printed per model when it finishes)...")
        with _ctx:
            _outs = Parallel(n_jobs=N_TUNE_WORKERS, backend="loky", batch_size=1)(
                delayed(_tune_one_model)(m, *models[m]) for m in _order)
        _results = dict(zip(_order, _outs))
    else:
        _results = {m: _tune_one_model(m, *models[m]) for m in _order}

    for model_name in models:  # FIX B14: gathered in the ORIGINAL model order
        _r = _results[model_name]
        print(_r['log'], end='')
        best_scores.update(_r['best_scores'])
        for _col, _vals in _r['pred_cols'].items():
            predictions_df[_col] = _vals
        timing_records.extend(_r['timing'])
        pruning_records.extend(_r['pruning'])
        rmse_trial_history = _r['rmse_trial_history']

        # RMSE plots & Excel writing (UNCHANGED)
        rmse_df = pd.DataFrame(rmse_trial_history)
        rmse_df.insert(0, "Trial", np.arange(1, len(rmse_df) + 1))

        if not os.path.exists(excel_path):
            pd.DataFrame().to_excel(excel_path)
        with pd.ExcelWriter(_ensure_parent_dir(_ensure_excel_file(excel_path)), engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
            writer
            rmse_df.to_excel(writer, sheet_name=f"RMSE_Trials_{model_name}", index=False)
        # ================= SAVE RMSE PLOT =================
        plot_dir = os.path.dirname(excel_path)
        plot_path = os.path.join(plot_dir, f"RMSE_Trials_{model_name}.png")

        plt.figure(figsize=(10, 6))
        for pruner_name, values in rmse_trial_history.items():
            if len(values) > 0:   # <-- important safety check
                plt.plot(values, label=pruner_name, linewidth=2)

        plt.title(f"RMSE Variation Over Trials\n{model_name}")
        plt.xlabel("Trial Number")
        plt.ylabel("RMSE")
        plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        plt.tight_layout()

        _ensure_parent_dir(plot_path)
        plt.savefig(_ensure_parent_dir(plot_path), dpi=100, bbox_inches="tight")
        plt.close()

        # ================= INSERT PLOT INTO EXCEL =================
        wb = load_workbook(_ensure_excel_file(excel_path))
        ws = wb[f"RMSE_Trials_{model_name}"]

        img = Image(plot_path)
        img.anchor = "J2"
        ws.add_image(img)

        _ensure_parent_dir(excel_path)
        wb.save(_ensure_parent_dir(excel_path))

    timing_df = pd.DataFrame(timing_records)

    if not os.path.exists(excel_path):
        pd.DataFrame().to_excel(excel_path)
    with pd.ExcelWriter(_ensure_parent_dir(_ensure_excel_file(excel_path)), engine='openpyxl', mode='a') as writer:
        writer
        predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
        writer
        timing_df.to_excel(writer, sheet_name='Tuning_Time', index=False)
        pd.DataFrame(pruning_records).to_excel(writer, sheet_name='Pruning_Summary', index=False)  # FIX 2

    return best_scores



# ---- cell 19 ----
import os

def _ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path

import os
def get_best_models_and_predict(best_scores_autosampler, X_train, y_train, X_test, y_test, file_path):
    # Convert input data to NumPy arrays
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)

    # Mapping for model creation based on dictionary keys
    model_mapping = {
        'Random Forest': RandomForestRegressor,
        'Gradient Boosting': GradientBoostingRegressor,
        'XGBoost': XGBRegressor,
        'LightGBM': LGBMRegressor,
        'CatBoost': CatBoostRegressor,
        'GPBoost': GPBoostRegressor,
        'NGBoost': NGBRegressor,
        'TabNet': TabNetRegressor,
        'HistGradientBoosting': HistGradientBoostingRegressor,
        'PGBM': PGBM  # PGBM is handled separately
    }

    # Dictionary to store the best model for each type
    best_models = {}

    # Iterate over the dictionary to find the best pruner for each model type
    for (model_name, pruner), params in best_scores_autosampler.items():
        current_score = params.get('best_score', np.inf)  # FIX 1: pick by CV score (was test_mse)
        if model_name not in best_models or current_score < best_models[model_name]['score']:
            best_models[model_name] = {
                'score': current_score,
                'params': params['best_params'],
                'pruner': pruner
            }

    # Prepare a DataFrame to store predictions
    df = pd.read_csv(file_path)

    # Iterate over the best models to train and predict
    for model_name, model_info in best_models.items():
        best_params = model_info['params']
        model_class = model_mapping.get(model_name)

        if model_class is None:
            print(f"Model {model_name} is not supported or not available.")
            continue

        # Handle specific parameters or settings for model if needed
        if model_name == 'CatBoost':
            best_params.pop('verbose', None)  # Remove 'verbose' for CatBoost

        # Create an instance of the best model with the best parameters
        if model_name == 'PGBM':
            model = model_class()
            model.train((X_train, y_train), objective=mseloss_objective, metric=rmseloss_metric, params=best_params)
            predictions = model.predict(X_test)
        elif model_name == 'TabNet':
            model = model_class(**best_params)
            model.fit(X_train, y_train.reshape(-1, 1))
            predictions = model.predict(X_test)
            predictions = predictions.ravel()
        else:
            model = model_class(**best_params)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

        # Add predictions to the DataFrame
        df[f'{model_name} Predictions'] = predictions

        # Plot actual vs. predicted
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, predictions, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', color='red', lw=2)
        plt.xlabel(f"Actual {TARGET_LABEL}")
        plt.ylabel(f"Predicted {TARGET_LABEL}")
        plt.title(f"Actual vs. Predicted Values ({model_name})")
        plt.grid(True)
        plt.tight_layout()

        # Save the plot temporarily
        plot_path = f'temp_plot_{model_name}.png'
        _ensure_parent_dir(plot_path)
        plt.savefig(_ensure_parent_dir(plot_path))
        plt.close()

    # ✅ NEW OUTPUT DIRECTORY
    output_dir = OUTPUT_DIR  # reguq: was "./drive/MyDrive/.../hyperparameter_tuning/"
    os.makedirs(output_dir, exist_ok=True)

    output_excel_path = os.path.join(
        output_dir,
        os.path.basename(file_path).replace('.csv', '_results.xlsx')
    )

    # Save predictions and plots to Excel
    with pd.ExcelWriter(_ensure_parent_dir(output_excel_path), engine='xlsxwriter') as writer:
        # Write data to Excel
        writer
        df.to_excel(writer, sheet_name='data', index=False)

        # Get the xlsxwriter objects
        workbook = writer.book

        # Insert each plot into a separate worksheet
        for model_name in best_models.keys():
            short_model_name = ''.join([word[0] for word in model_name.split()])
            sheet_name = f'{short_model_name}_Plot'

            worksheet = workbook.add_worksheet(sheet_name)
            writer.sheets[sheet_name] = worksheet
            plot_path = f'temp_plot_{model_name}.png'
            worksheet.insert_image('A1', plot_path)

    # Clean up temporary plot files
    for model_name in best_models.keys():
        if os.path.exists(str(f'temp_plot_{model_name}.png')): os.remove(str(f'temp_plot_{model_name}.png'))

    return df, best_models


# ---- cell 21 (model_classes only; the call is made by reguq.benchmark.nb1) ----
# FIX B10 (non-math): `model_classes` was used by generate_interpretml_explanations_summary_pruners but never
# defined in this notebook (NameError in the last cell, also in v1.2). Same mapping as in the other notebooks.
model_classes = {
    'Random Forest': RandomForestRegressor,
    'Gradient Boosting': GradientBoostingRegressor,
    'XGBoost': XGBRegressor,
    'LightGBM': LGBMRegressor,
    'GPBoost': GPBoostRegressor,
    'CatBoost': CatBoostRegressor,
    'HistGradientBoosting': HistGradientBoostingRegressor,
    'TabNet': TabNetRegressor,
    'NGBoost': NGBRegressor
}
