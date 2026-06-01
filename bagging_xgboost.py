import sys
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import shap
import random
from sklearn.base import ClassifierMixin
from sklearn.base import BaseEstimator
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample

import xgboost as xgb
from utils import *

class BaggingXGBoost(BaseEstimator,ClassifierMixin):

    def __init__(self,n_forests=20,n_bootstrap=5,n_estimator = 400, learning_rate = 0.3, colsample_bytree = 0.9 , nlim=3, gamma=0, max_depth = 6,
                 min_child_weight = 1, subsample = 0.7, sampling_method="uniform", eval_metric="logloss", reg_alpha=0, reg_lambda=1, seed=None):

        """
        Initialize a BaggingXGBoost ensemble estimator.

        Parameters
        ----------
        n_forests : int, optional
            Number of XGBoost fitting iterations (default 40).
        n_bootstrap : int, optional
            Number of bootstrap sub-samples drawn per iteration (default 10).
        n_estimator : int, optional
            Number of trees per XGBoost model (default 400).
        learning_rate : float, optional
            Learning rate for each XGBoost model (default 0.01).
        subsample : float, optional
            Fraction of training samples used per tree (default 0.7).
        colsample_bytree : float, optional
            Fraction of features sampled per tree (default 0.9).
        nlim : int, optional
            Maximum number of resampling attempts to achieve full class stratification per bootstrap sample (default 3).
        seed : int or None, optional
            Random seed for reproducibility. If None, results may vary across runs (default None).

        Attributes
        ----------
        models : list of list
            Fitted XGBoost models of shape (n_forests, n_bootstrap), populated after calling fit().
        samples : list
            Bootstrap samples used during training, populated after calling fit().
        importances : dict
            Aggregated feature importances per metric (weight, gain, cover, shap, cv), populated after calling generateImportances().
        individual_measures : dict
            Per-model feature importances per metric, populated after calling generateImportances().
        averages : None or dict
            Averaged importances across all models, populated after calling generateImportances().
        """
        
        self.n_forests = n_forests
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self.n_estimator = n_estimator
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.sampling_method = sampling_method
        self.eval_metric = eval_metric
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda

        self.nlim = nlim

        self.samples = []
        self.models = []    

        self.importances = {'weight': [], 'gain': [], 'cover': [], 'shap': [], 'cv' : []}
        self.individual_measures =  {'weight': [], 'gain': [], 'cover': [], 'shap': [], 'cv' : []}
        self.averages = None
        return

    def __repr__(self):
        return "BaggingXGBoost"

    def __str__(self):
        return "BaggingXGBoost(S{})".format(self.seed)

    def fit(self, X, y):

        """
        Train an ensemble of XGBoost models using bagging.

        For each of the n_forests iterations, n_bootstrap sub-samples are drawn from the training data and an XGBoost model is 
        fitted on each, allowing for reproducibility via an optional seed.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (explanatory variables).
        y : pd.Series or pd.DataFrame
            Target variable (not encoded).

        Returns
        -------
        self : BaggingXGBoost
            Fitted estimator. Fitted models are stored in self.models as a list of lists of shape (n_forests, n_bootstrap).

        Raises
        ------
        SampleError
            If a bootstrap sample containing all classes cannot be obtained within nlim attempts.

        """
        le = LabelEncoder()
        y_encoded = pd.DataFrame(le.fit_transform(y))
        n_classes = len(np.unique(y_encoded))
        if self.seed is not None:
            random.seed(self.seed)

        seeds = random.sample(range(1, 10000000), self.n_forests)

        for i in range (self.n_forests):
            if self.seed is not None:
                random.seed(seeds[i])
            seed_iteration = random.sample(range(1, 10000000), self.n_bootstrap)
            models_bootstrap = []
            samples_bootstrap = []
        
            for j in range (self.n_bootstrap):
                iter = 0
                incorrectlyStratified = True
                while incorrectlyStratified:
                    X_boot, y_boot = resample(X, y_encoded, replace=True,
                                              n_samples=len(X), random_state=seed_iteration[j] + iter)  
                    iter += 1 
                    if (len(np.unique(y_boot)) == n_classes):
                        incorrectlyStratified = False
                    if iter >= self.nlim:
                        raise SampleError("Not enough class, the model could not determine stratifications containing each class. Try with a larger sample.")   

                model = xgb.XGBClassifier(random_state=seeds[i], 
                                          eval_metric=self.eval_metric,  
                                          n_estimators=self.n_estimator,
                                          learning_rate=self.learning_rate,
                                          subsample=self.subsample,
                                          colsample_bytree=self.colsample_bytree,
                                          max_depth=self.max_depth,
                                          min_child_weight=self.min_child_weight,
                                          sampling_method=self.sampling_method,
                                          reg_alpha=self.reg_alpha,
                                          gamma=self.gamma,
                                          reg_lambda=self.reg_lambda)

                samples_bootstrap.append((X_boot, y_boot))
                model = model.fit(X_boot, y_boot)
                models_bootstrap.append(model)

            self.samples.append(samples_bootstrap)
            self.models.append(models_bootstrap)
        return self

    def predict(self,X):
        """
        Predict class labels for the input data.
        For each forest iteration, predictions are averaged across all bootstrap models, then a final prediction is obtained by rounding the mean across all iterations.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix to predict on. Must have the same columns as the training data.

        Returns
        -------
        y_pred : np.ndarray of int
            Predicted class labels of shape (n_samples,).

        Raises
        ------
        EmptyListError
            If the model has not been fitted yet (self.models is empty).
        """
        preds = []
        if (self.models == []):
            raise EmptyListError("Error during prediction: This model does not appear to have any fitted predictors.")
        for i in range (len(self.models)):
            subpreds = list(map(lambda x : x.predict(X), self.models[i]))
            preds.append(np.mean(subpreds, axis = 0).astype(int))
        y_pred = np.round(np.mean(preds, axis=0)).astype(int)
        return y_pred
    
    def predict_proba(self, X):
        probas = np.array([model.predict_proba(X) for model in self.models])
        return probas.mean(axis=0)

    def generateImportances(self, X):

        """
        Compute and aggregate feature importances across all fitted models.

        For each forest iteration and each bootstrap model, computes XGBoost built-in importances (weight, gain, cover) and SHAP values. 
        Results are averaged across bootstrap models per iteration, then aggregated across all iterations into self.averages.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix used to compute SHAP values. Should be the same data (or a representative sample) as used during training.

        Returns
        -------
        None
            Results are stored in-place in self.importances, self.individual_measures, and self.averages.

        Raises
        ------
        EmptyListError
            If self.models is empty (model has not been fitted).
        """
        n = len(self.models)
        N = len(self.models[0])

        if n == 0:
            raise EmptyListError("The list of trained models is empty.")

        shap_mean=[]
        ev_mean = []
        for i in range (n): 
            imp_weight_bootstrap = []
            imp_gain_bootstrap = []
            imp_cover_bootstrap = []
            imp_shap_bootstrap = []
            imp_ev_bootstrap = []
            for j in range (N):
                booster = self.models[i][j].get_booster()

                explainer = shap.TreeExplainer(booster)
                shap_values = explainer.shap_values(X)
                expected_value = explainer.expected_value

                imp_weight_bootstrap.append(booster.get_score(importance_type='weight'))
                imp_gain_bootstrap.append(booster.get_score(importance_type='gain'))
                imp_cover_bootstrap.append(booster.get_score(importance_type='cover'))
                imp_shap_bootstrap.append(shap_values)
                imp_ev_bootstrap.append(expected_value)

            self.importances['weight'].append(mean_array(imp_weight_bootstrap))
            self.importances['gain'].append(mean_array(imp_gain_bootstrap))
            self.importances['cover'].append(mean_array(imp_cover_bootstrap))

            shap_mean.append((np.mean(imp_shap_bootstrap, axis=0)))
            ev_mean.append((np.mean(imp_ev_bootstrap, axis=0)))

            self.individual_measures['cover'].append(imp_cover_bootstrap)
            self.individual_measures['gain'].append(imp_gain_bootstrap)
            self.individual_measures['weight'].append(imp_weight_bootstrap)
            self.individual_measures['shap'].append(imp_shap_bootstrap)

        self.averages = {metric: pd.DataFrame(run).fillna(0).mean(axis=0) for metric, run in self.importances.items()}
        self.averages.update({'shap' : np.mean(shap_mean, axis = 0)})
        self.averages.update({'expected_value' : np.mean(ev_mean, axis = 0)})
        self.importances.update({'shap' : shap_mean})
        self.importances.update({'expected_value' : np.mean(ev_mean, axis = 0)})
        return 
    
    def shap_values(self,X):
        if (self.importances['shap'] == []):
            self.generateImportances(X)
        return np.array(self.importances['shap']).mean(axis=0)

    def plotImportances(self, X, to_plot = "all"):
        """
        Plot feature importances for one or all metrics.

        For each selected metric, two plots are produced:
        - A scatter plot showing per-iteration importances across all bootstrap models, sorted by mean importance in descending order.
        - A bar plot showing the averaged importance across all iterations.
        For SHAP, a summary plot is generated via shap.summary_plot.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix used to align importance values with column names and to render the SHAP summary plot.
        to_plot : str, optional
            Metric to plot. Must be one of 'weight', 'gain', 'cover', or 'shap'.
            If 'all', all available metrics are plotted (default 'all').

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If to_plot is not a valid key in self.importances or self.averages.

        """
        X_columns = X.columns
        if to_plot != "all":
            importances = {'{}'.format(to_plot) : self.importances['{}'.format(to_plot)]}
            avg_importance = {'{}'.format(to_plot) : self.averages['{}'.format(to_plot)]}
        else :
            importances = self.importances
            avg_importance = self.averages

        for metrique, it in importances.items():
            if metrique == "shap":
                continue
            df_list = [pd.Series(imp).reindex(X_columns).fillna(0) for imp in it]
            df = pd.concat(df_list, axis=1).T 

            mean_importance = df.mean(axis=0)
            sorted_columns = mean_importance.sort_values(ascending=False).index
            df = df[sorted_columns] 

            ind = np.arange(len(sorted_columns))

            plt.figure(figsize=(12, 4))

            for i in range(df.shape[0]):
                plt.scatter(ind, df.iloc[i], color='blue', alpha=0.3, s=20)

            plt.xticks(ind, sorted_columns, rotation=90)
            plt.title("{} Importance: Sorted Scatter Plot".format(metrique.capitalize()))
            plt.tight_layout()
            plt.show()

        for metrique, avg in avg_importance.items():
            if metrique == "shap":
                shap.summary_plot(avg, X)
                continue
            plt.figure(figsize=(10, 4))
            sorted_avg = avg.reindex(X_columns).fillna(0).sort_values(ascending=False)
            sns.barplot(x=sorted_avg.index, y=sorted_avg.values, color='b')
            plt.title("{} Importance: Average".format(metrique.capitalize()))
            plt.xticks(rotation=90)
            plt.tight_layout()
            plt.show()
        return