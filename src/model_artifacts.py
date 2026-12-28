from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from audio_features import feature_dimensions


MODEL_NAMES = {
    "logistic_regression": "逻辑回归",
    "extra_trees": "ExtraTrees",
    "hist_gradient_boosting": "直方图梯度提升树",
    "linear_svm": "线性 SVM",
}


def make_estimator(model_name: str) -> Any:
    if model_name == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42,
            ),
        )
    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=120,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42,
        )
    if model_name == "linear_svm":
        return make_pipeline(
            StandardScaler(),
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                dual="auto",
                max_iter=10_000,
                random_state=42,
            ),
        )
    raise ValueError(f"未知模型：{model_name}")


def _finite_1d(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1)


def decision_scores(estimator: Any, features: np.ndarray) -> np.ndarray:
    """把不同分类器的输出统一成可校准的 1 维分数。

    有 ``predict_proba`` 的分类器先取正类概率再转 logit；LinearSVC 直接使用
    决策函数的间隔。这样 Platt 校准只需要学习一个一维缩放关系。
    """
    if hasattr(estimator, "predict_proba"):
        probability = np.asarray(estimator.predict_proba(features))[:, 1]
        clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped))
    if hasattr(estimator, "decision_function"):
        return _finite_1d(estimator.decision_function(features))
    raise TypeError("分类器必须提供 predict_proba 或 decision_function")


def raw_probabilities(estimator: Any, features: np.ndarray) -> np.ndarray:
    """不经过额外校准的模型输出；SVM 间隔用 sigmoid 压到 0–1。"""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(features))[:, 1]
    scores = decision_scores(estimator, features)
    return 1.0 / (1.0 + np.exp(-np.clip(scores, -40, 40)))


@dataclass
class ScoreCalibrator:
    """单特征 Platt 校准；小样本时比等渗回归稳一些。"""

    model: LogisticRegression | None = None
    constant_probability: float | None = None

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "ScoreCalibrator":
        labels = np.asarray(labels, dtype=np.int64)
        if len(np.unique(labels)) < 2:
            self.constant_probability = float(labels.mean()) if len(labels) else 0.5
            self.model = None
            return self
        self.model = LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
        )
        self.model.fit(_finite_1d(scores).reshape(-1, 1), labels)
        self.constant_probability = None
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        if self.model is None:
            value = 0.5 if self.constant_probability is None else self.constant_probability
            return np.full(len(np.asarray(scores).reshape(-1)), value, dtype=np.float64)
        return self.model.predict_proba(_finite_1d(scores).reshape(-1, 1))[:, 1]


@dataclass
class ModelArtifact:
    estimator: Any
    feature_mode: str = "mfcc"
    threshold: float = 0.5
    merge_gap: float = 0.4
    window_seconds: float = 0.5
    hop_seconds: float = 0.25
    calibrator: ScoreCalibrator | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def dimensions(self) -> int:
        return feature_dimensions(self.feature_mode)

    def _check_dimensions(self, features: np.ndarray) -> None:
        if features.ndim != 2:
            raise ValueError("特征必须是二维矩阵")
        if features.shape[1] != self.dimensions:
            raise ValueError(
                f"模型需要 {self.dimensions} 维特征（{self.feature_mode}），"
                f"实际收到 {features.shape[1]} 维"
            )

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        self._check_dimensions(features)
        if self.calibrator is not None:
            return self.calibrator.predict_proba(decision_scores(self.estimator, features))
        return raw_probabilities(self.estimator, features)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)


def load_artifact(path: str | Path) -> ModelArtifact:
    loaded = joblib.load(path)
    if isinstance(loaded, ModelArtifact):
        return loaded
    if isinstance(loaded, dict) and "estimator" in loaded:
        return ModelArtifact(**loaded)
    # 兼容旧版本直接保存的 scikit-learn Pipeline。
    return ModelArtifact(estimator=loaded, metadata={"legacy_model": True})


def model_name(model_name: str) -> str:
    return MODEL_NAMES.get(model_name, model_name)
