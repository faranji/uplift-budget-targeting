"""
The uplift methods with TUNABLE settings (used by steps 07 and 08).

This file is NOT run by itself. For every method it provides
  - build(name, settings, log_positions): a function  f(x_fit, y_fit, t_fit, x_new) -> score
    that learns from the customers (x_fit, y_fit, t_fit) and gives every customer in x_new a score
    (estimated uplift: higher = contact first)
  - suggest(trial, name): the settings Optuna may try for that method (the "search space")
The methods are the same as in step 06; step 06 uses the library defaults, steps 07 and 08 search
for better settings.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline

from uplift_utils import SEED, gradient_boosting, linear_prep, logistic

try:
    from causalml.inference.tree import UpliftRandomForestClassifier
    CAUSALML_ERROR = None
except Exception as error:  # a missing package, or a version / compiled-extension problem inside causalml
    UpliftRandomForestClassifier = None
    CAUSALML_ERROR = error

LINEAR_METHODS = ["two_model_lr", "s_learner_lr", "x_learner_lr", "class_transform_lr"]
BOOSTING_METHODS = ["two_model_gb", "s_learner_gb", "x_learner_gb", "class_transform_gb"]
FOREST_METHODS = ["uplift_forest"] if UpliftRandomForestClassifier is not None else []
ALL_METHODS = LINEAR_METHODS + BOOSTING_METHODS + FOREST_METHODS


def family(name):
    """'linear', 'boosting' or 'forest': decides how many settings are tried and how long it takes."""
    return "linear" if name.endswith("_lr") else "forest" if name == "uplift_forest" else "boosting"


# ----------------------------------------------------------------------------------------
# Search spaces: what Optuna may try
# ----------------------------------------------------------------------------------------
def suggest(trial, name):
    if family(name) == "linear":
        settings = {"C": trial.suggest_float("C", 1e-4, 10.0, log=True)}  # strength of the regularization
        if name == "x_learner_lr":
            settings["alpha"] = trial.suggest_float("alpha", 1.0, 1000.0, log=True)  # Ridge strength (stage 2)
        return settings
    if family(name) == "boosting":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_iter": trial.suggest_int("max_iter", 50, 300),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 31),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 50, 1000, log=True),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True)}
    return {"max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 100, 1000, log=True)}


# ----------------------------------------------------------------------------------------
# The methods
# ----------------------------------------------------------------------------------------
def boosted(settings):
    # early_stopping=False: the number of trees (max_iter) is chosen by the search, not by the library
    return lambda: gradient_boosting(**settings, early_stopping=False)


def boosted_regressor(settings):
    return lambda: HistGradientBoostingRegressor(**settings, early_stopping=False, random_state=SEED)


def two_model(make_model):
    def run(x_fit, y_fit, t_fit, x_new):
        model_t = make_model().fit(x_fit[t_fit == 1], y_fit[t_fit == 1])
        model_c = make_model().fit(x_fit[t_fit == 0], y_fit[t_fit == 0])
        return model_t.predict_proba(x_new)[:, 1] - model_c.predict_proba(x_new)[:, 1]
    return run


def s_learner_gb(make_model):
    def run(x_fit, y_fit, t_fit, x_new):
        model = make_model().fit(np.column_stack([x_fit, t_fit]), y_fit)
        ones, zeros = np.ones((len(x_new), 1)), np.zeros((len(x_new), 1))
        return model.predict_proba(np.hstack([x_new, ones]))[:, 1] - model.predict_proba(np.hstack([x_new, zeros]))[:, 1]
    return run


def s_learner_lr(settings, log_positions):
    def run(x_fit, y_fit, t_fit, x_new):
        # "treatment x variable" columns let the effect depend on the customer (see step 06)
        prep = linear_prep(log_positions).fit(x_fit)
        z_fit, z_new = prep.transform(x_fit), prep.transform(x_new)
        design = np.hstack([z_fit, t_fit[:, None], z_fit * t_fit[:, None]])
        model = LogisticRegression(C=settings["C"], max_iter=1000).fit(design, y_fit)
        ones, zeros = np.ones((len(z_new), 1)), np.zeros((len(z_new), 1))
        return (model.predict_proba(np.hstack([z_new, ones, z_new]))[:, 1]
                - model.predict_proba(np.hstack([z_new, zeros, z_new * 0]))[:, 1])
    return run


def class_transform(make_model):
    def run(x_fit, y_fit, t_fit, x_new):
        z = t_fit * y_fit + (1 - t_fit) * (1 - y_fit)  # 1 = "treated and bought" or "control and did not buy"
        return 2 * make_model().fit(x_fit, z).predict_proba(x_new)[:, 1] - 1
    return run


def x_learner(make_classifier, make_regressor):
    def run(x_fit, y_fit, t_fit, x_new):
        treated, control = t_fit == 1, t_fit == 0
        mu_t = make_classifier().fit(x_fit[treated], y_fit[treated])
        mu_c = make_classifier().fit(x_fit[control], y_fit[control])
        effect_treated = y_fit[treated] - mu_c.predict_proba(x_fit[treated])[:, 1]
        effect_control = mu_t.predict_proba(x_fit[control])[:, 1] - y_fit[control]
        tau_t = make_regressor().fit(x_fit[treated], effect_treated)
        tau_c = make_regressor().fit(x_fit[control], effect_control)
        g = t_fit.mean()
        return g * tau_c.predict(x_new) + (1 - g) * tau_t.predict(x_new)
    return run


def uplift_forest(settings):
    def run(x_fit, y_fit, t_fit, x_new):
        imputer = SimpleImputer(strategy="median").fit(x_fit)  # this forest cannot take missing values
        forest = UpliftRandomForestClassifier(n_estimators=100, max_depth=settings["max_depth"],
                                              min_samples_leaf=settings["min_samples_leaf"],
                                              min_samples_treatment=100, evaluationFunction="KL",
                                              control_name="control", random_state=SEED, n_jobs=-1)
        forest.fit(imputer.transform(x_fit), treatment=np.where(t_fit == 1, "treatment", "control"), y=y_fit)
        return np.asarray(forest.predict(imputer.transform(x_new))).reshape(len(x_new), -1)[:, 0]
    return run


def build(name, settings, log_positions):
    """The scoring function of one method with the given settings."""
    if name == "two_model_lr":
        return two_model(lambda: logistic(log_positions, settings["C"]))
    if name == "s_learner_lr":
        return s_learner_lr(settings, log_positions)
    if name == "class_transform_lr":
        return class_transform(lambda: logistic(log_positions, settings["C"]))
    if name == "x_learner_lr":
        return x_learner(lambda: logistic(log_positions, settings["C"]),
                         lambda: make_pipeline(linear_prep(log_positions), Ridge(alpha=settings["alpha"])))
    if name == "two_model_gb":
        return two_model(boosted(settings))
    if name == "s_learner_gb":
        return s_learner_gb(boosted(settings))
    if name == "class_transform_gb":
        return class_transform(boosted(settings))
    if name == "x_learner_gb":
        return x_learner(boosted(settings), boosted_regressor(settings))
    if name == "uplift_forest":
        return uplift_forest(settings)
    raise ValueError(f"unknown method {name}")
