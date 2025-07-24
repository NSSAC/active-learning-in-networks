import pandas as pd
from utils import turn_to_ndarray
import numpy as np
from sklearn.svm import OneClassSVM, SVC
from sklearn.ensemble import RandomForestClassifier, IsolationForest
import scipy as sc
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neighbors import LocalOutlierFactor
"""
This will make higher scores more likely to be anomlaies
"""
def direct_softmax(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    if X_test.ndim > 1 & X_test.shape[1] != 1:
        raise ValueError(f"Direct softmax scoring expects a single score per sample. Given test samples have {X_test.shape[1]} features")
    if return_model_only:
        return sc.special.softmax
    y_prob = sc.special.softmax(X_test[X_test.columns[0]])
    y_pred = X_test[X_test.columns[0]]>0.5
    return y_prob, y_pred
"""
This will make lower scores more likely to be anomlaies
"""
def direct_softmax_inv(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    if X_test.ndim > 1 & X_test.shape[1] != 1:
        raise ValueError(f"Direct softmax scoring expects a single score per sample. Given test samples have {X_test.shape[1]} features")
    if return_model_only:
        return sc.special.softmax
    y_prob = 1 - sc.special.softmax(X_test[X_test.columns[0]])
    y_pred = X_test[X_test.columns[0]]>0.5
    return y_prob, y_pred
"""
## Machine learning methods
These are machine learning methods. We train a model using the training data
and then ask it to classify the test data
"""

"""
RandomForest
"""
def RF(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False, ):
    model = RandomForestClassifier(random_state=random_state)
    if return_model_only:
        return model

    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred

def XGB_std(X_train, X_test, y_train, y_test, std_columns, cat_cols, random_state=None, class_weight=False, return_model_only=False, **xgb_params):
    """
    XGBoost classifier with standardization preprocessing
    
    Parameters:
    -----------
    **xgb_params : dict
        Any XGBClassifier parameters you want to control
        Common ones include:
        - n_estimators: number of boosting rounds (default 100)
        - max_depth: maximum tree depth (default 6)
        - learning_rate: step size shrinkage (default 0.3)
        - subsample: fraction of samples per tree (default 1.0)
        - colsample_bytree: fraction of features per tree (default 1.0)
        - reg_alpha: L1 regularization (default 0)
        - reg_lambda: L2 regularization (default 1)
        - gamma: minimum split loss (default 0)
        - min_child_weight: minimum sum of instance weight in child (default 1)
        - objective: 'binary:logistic' for binary classification (default)
        - eval_metric: 'logloss', 'auc', 'error' etc.
        - tree_method: 'auto', 'exact', 'approx', 'hist', 'gpu_hist'
        - gpu_id: GPU device id (if using GPU acceleration)
        - random_state: for reproducibility
    """
    from xgboost import XGBClassifier
    
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
    )
    
    xgb_params = {
    # Core parameters
    'objective': 'binary:logistic',
    'eval_metric': 'aucpr',           # Better than AUC for imbalanced data
    
    # Learning parameters (tuned for fraud detection)
    'learning_rate': 0.05,            # Lower for better generalization
    'max_depth': 8,                   # Capture complex fraud patterns
    'n_estimators': 500,              # With early stopping
    
    # Imbalance handling (MOST CRITICAL)
#    'scale_pos_weight': scale_pos_weight,
    
    # Overfitting prevention
    'subsample': 0.8,                 # Row sampling
    'colsample_bytree': 0.8,          # Feature sampling
    'reg_alpha': 0.01,                # L1 regularization
    'reg_lambda': 0.1,                # L2 regularization
    
    # Performance optimization
    'tree_method': 'hist',            # Fast training
    'n_jobs': -1,                     # Use all cores
    }
    if class_weight:
        # Calculate proper class weights (CRITICAL for imbalanced data)
        fraud_ratio = len(y_train[y_train==1]) / len(y_train[y_train==0])
        scale_pos_weight = 1 / fraud_ratio  # Typically 50-700 for fraud data
        xgb_params['scale_pos_weight'] = scale_pos_weight
    if random_state is not None:
        xgb_params['random_state'] = random_state
    if len(cat_cols) > 0:
        xgb_params['enable_categorical'] = True

    # Set default parameters if not provided
    default_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'n_estimators': 100
    }
    
    # Merge defaults with user-provided parameters (user params take precedence)
    final_params = {**default_params, **xgb_params}
    
    pipe = Pipeline([
        ('preprocessor', column_transformer),
        ('classifier', XGBClassifier(**final_params))
    ])

    if return_model_only:
        return pipe

    X_train = pd.DataFrame(X_train)
    X_test = pd.DataFrame(X_test)
    for df in [X_train, X_test]:
        df = df.astype({df.columns[col]:'category' for col in cat_cols})
    
    # Fit the pipeline
    pipe.fit(X_train, np.ravel(y_train))
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    
    return y_prob, y_pred
"""
RandomForest std
"""
def RF_std(X_train, X_test, y_train, y_test, std_columns, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
)
    pipe = Pipeline([
        ('preprocessor', column_transformer),
        ('classifier', RandomForestClassifier(random_state=random_state))
    ])
    if return_model_only:
        return pipe

    """
    # Fit the pipeline to your data
    """
    pipe.fit(X_train, np.ravel(y_train))
    y_pred = pipe.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = pipe.predict_proba(X_test)[:,1]
    return y_prob, y_pred

def lof_std(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    """
    Train an Isolation Forest model on the training data and use it for anomaly detection
    """
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_cols)],
        remainder='passthrough'
)

    X_train_scaled = column_transformer.fit_transform(X_train) 
    X_test_scaled = column_transformer.transform(X_test) 
    model = LocalOutlierFactor(contamination='auto')
    y_pred = model.fit_predict(np.concatenate([X_train_scaled, X_test_scaled],axis = 0))
    y_pred = np.where(y_pred == -1, 1, 0)[X_train_scaled.shape[0]:]

    #y_scores = model.decision_function(X_test_scaled)
    y_scores = model.negative_outlier_factor_[X_train_scaled.shape[0]:]
    y_scores = MinMaxScaler().fit_transform(y_scores.reshape(-1,1))

    return y_scores, y_pred

def isolation_forest_method_std(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    """
    Train an Isolation Forest model on the training data and use it for anomaly detection
    """
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_cols)],
        remainder='passthrough'
)

    X_train_scaled = column_transformer.fit_transform(X_train) 
    X_test_scaled = column_transformer.transform(X_test) 
    contamination = float(turn_to_ndarray(y_train).mean()) # Proportion of anomalies in the training data

    model = IsolationForest(contamination=contamination)
    if return_model_only:
        return model
    model.fit(np.concatenate([X_train_scaled, X_test_scaled],axis = 0))

    y_scores = model.decision_function(X_test_scaled)
    y_pred = model.predict(X_test_scaled)
    y_pred = np.where(y_pred == -1, 1, 0)

    return y_scores, y_pred


def isolation_forest_method(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    """
    Train an Isolation Forest model on the training data and use it for anomaly detection
    """
    contamination = float(turn_to_ndarray(y_train).mean()) # Proportion of anomalies in the training data
    
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_cols)],
        remainder='passthrough'
    )
    
    pipe = Pipeline([
        ('preprocessor', column_transformer),
        ('outlier_detector', IsolationForest(contamination=contamination))
    ])
    if return_model_only:
        return pipe
    
    # Concatenate and fit on both train and test data (preserving your original logic)
    X_combined = np.concatenate([X_train, X_test], axis=0)
    pipe.fit(X_combined)
    
    # Get predictions and scores on test data
    y_scores = pipe.decision_function(X_test)
    y_pred = pipe.predict(X_test)
    y_pred = np.where(y_pred == -1, 1, 0)
    
    return y_scores, y_pred
def isolation_forest_method_old(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    """
    Train an Isolation Forest model on the training data and use it for anomaly detection
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train) 
    X_test_scaled = scaler.transform(X_test) 

    contamination = float(turn_to_ndarray(y_train).mean()) # Proportion of anomalies in the training data

    model = IsolationForest(contamination=contamination)
    model.fit(np.concatenate([X_train_scaled, X_test_scaled],axis = 0))

    y_scores = model.decision_function(X_test_scaled)
    y_pred = model.predict(X_test_scaled)
    y_pred = np.where(y_pred == -1, 1, 0)

    return y_scores, y_pred

"""
O-SVM
"""
def OSVM(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    model = OneClassSVM()

    if return_model_only:
        return model

    model = model.fit(np.concatenate([X_train, X_test], axis=0))
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.score_samples(X_test)
    return y_prob, y_pred
"""
O-SVM_std
"""
def OSVM_std(X_train, X_test, y_train, y_test, std_columns, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    """
    # Create a pipeline
    """
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
)
    pipe = Pipeline([
        ('preprocessor', column_transformer),
        ('classifier', OneClassSVM())
    ])
    if return_model_only:
        return pipe

    """
    # Fit the pipeline to your data
    """
    pipe.fit(np.concatenate([X_train, X_test], axis=0))
    y_pred = pipe.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = pipe.score_samples(X_test)
    return y_prob, y_pred
"""
SVM
"""
def SVM(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    model = SVC(probability=True)

    if return_model_only:
        return model

    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
SVM_std
"""
def SVM_std(X_train, X_test, y_train, y_test, std_columns, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    """
    # Create a pipeline
    """
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
)
    pipe = Pipeline([
        ('scaler', column_transformer ),
        ('classifier', SVC(probability=True))
    ])

    if return_model_only:
        return pipe

    """
    # Fit the pipeline to your data
    """
    pipe.fit(X_train, np.ravel(y_train))
    y_pred = pipe.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = pipe.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
Logistic regression
"""
def LR(X_train, X_test, y_train, y_test, std_cols, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    model = LogisticRegression()
    if return_model_only:
        return model

    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
Logistic regression, but first the features are standardized
"""
def LR_std(X_train, X_test, y_train, y_test, std_columns, cat_cols, random_state=None, class_weight=False, return_model_only=False):
    """
    # Create a pipeline
    """
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
)
    pipe = Pipeline([
        ('scaler', column_transformer),
        ('classifier', LogisticRegression())
    ])

    if return_model_only:
        return pipe

    """
    # Fit the pipeline to your data
    """
    pipe.fit(X_train, np.ravel(y_train))
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:,1]
    return np.ravel(y_prob), y_pred
from pygod.detector import CoLA, GAE
from functools import partial
methods = {
        'LR': LR,
        'LR_std': LR_std,
        'SVM': SVM,
        'SVM_std': SVM_std,
        'RF': RF,
        'RF_std': RF_std,
        'isolation_forest': isolation_forest_method,
        'isolation_forest_std': isolation_forest_method_std,
        'lof_std': lof_std,
        'ranking': direct_softmax,
        'OSVM': OSVM,
        'OSVM_std': OSVM_std,
        'reverse_ranking': direct_softmax_inv,
        'CoLA': partial(CoLA),
        'GAE': partial(GAE),
        'GAE_s': partial(GAE, recon_s=True),
        'XGB_std': XGB_std,
        }
