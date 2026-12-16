
# src/predictor.py

import os
import sys
import traceback

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# ПУТИ И ИМПОРТЫ
# ---------------------------------------------------------

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from config import feature_order, russian_name
except ImportError:
    feature_order = []

    def russian_name(x):
        return x


# ---------------------------------------------------------
# НАСТРОЙКИ ПРОФИЛЕЙ УНИВЕРСИТЕТОВ
# ---------------------------------------------------------

DGSU_BASE_RANK = 58.0
DONNTU_BASE_RANK = 273.0

# Эталонные показатели ДГТУ.
# Используются, если main.py не передал baseline.
DGSU_BASELINE = {
    'egescore_avg': 64.13,
    'egescore_min': 45.26,
    'niokr_total': 636449.5,
    'scopus_publications': 0,
    'olympiad_winners': 0,
    'foreign_students_share': 8.53,
    'avg_salary_grads': 82740,
    'grants_per_100_npr': 1.53,
    'foreign_edu_income': 155646.5
}

# Вес показателей.
# Чем больше вес, тем сильнее показатель влияет на изменение места.
FEATURE_WEIGHTS = {
    'egescore_avg': 0.15,
    'egescore_min': 0.05,
    'niokr_total': 0.15,
    'scopus_publications': 0.15,
    'risc_publications': 0.10,
    'risc_citations': 0.10,
    'avg_salary_grads': 0.10,
    'foreign_students_share': 0.05,
    'olympiad_winners': 0.05,
    'grants_per_100_npr': 0.05,
    'foreign_edu_income': 0.05
}

# Масштабы для показателей, которые могут иметь нулевое значение.
# Они не дают делить на ноль и чрезмерно увеличивать влияние показателя.
FEATURE_SCALES = {
    'egescore_avg': 10,
    'egescore_min': 10,
    'niokr_total': 100000,
    'scopus_publications': 50,
    'risc_publications': 50,
    'risc_citations': 100,
    'avg_salary_grads': 50000,
    'foreign_students_share': 5,
    'olympiad_winners': 5,
    'grants_per_100_npr': 2,
    'foreign_edu_income': 50000
}


# ---------------------------------------------------------
# ОСНОВНОЙ КЛАСС
# ---------------------------------------------------------

class RAPredictor:

    def __init__(self, model_type='best'):
        """Загрузка обученной модели, scaler и информации о модели."""

        print("\n=== ИНИЦИАЛИЗАЦИЯ RAPredictor ===")
        print("Корень проекта:", PROJECT_ROOT)

        possible_paths = [
            os.path.join(PROJECT_ROOT, "models"),
            os.path.join(CURRENT_DIR, "models"),
            os.path.join(os.getcwd(), "models"),
            "/app/models"
        ]

        model_path = None

        # Ищем папку, в которой присутствуют все три файла.
        required_files = [
            "scaler.pkl",
            "xgb_model.pkl",
            "model_info.pkl"
        ]

        for path in possible_paths:
            if os.path.isdir(path):
                if all(
                    os.path.isfile(os.path.join(path, file))
                    for file in required_files
                ):
                    model_path = path
                    break

        if model_path is None:
            raise FileNotFoundError(
                "Не найдена папка models со всеми необходимыми файлами: "
                "scaler.pkl, xgb_model.pkl, model_info.pkl"
            )

        self.model_path = os.path.abspath(model_path)

        print("Папка моделей:", self.model_path)

        try:
            scaler_path = os.path.join(
                self.model_path, "scaler.pkl"
            )

            model_path_file = os.path.join(
                self.model_path, "xgb_model.pkl"
            )

            info_path = os.path.join(
                self.model_path, "model_info.pkl"
            )

            self.scaler = joblib.load(scaler_path)
            print("Scaler загружен")

            self.model = joblib.load(model_path_file)
            print("XGBoost модель загружена")

            self.model_info = joblib.load(info_path)
            print("Информация о модели загружена")

            self.feature_order = self.model_info.get(
                'feature_order',
                feature_order
            )

            if not self.feature_order:
                raise ValueError(
                    "Не удалось получить feature_order из config.py "
                    "или model_info.pkl"
                )

            print(
                f"Количество признаков: {len(self.feature_order)}"
            )

        except Exception as e:
            st.error(f"Ошибка загрузки модели: {e}")
            st.error(traceback.format_exc())
            raise

    # -----------------------------------------------------
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # -----------------------------------------------------

    @staticmethod
    def _to_baseline_dict(baseline):
        """Преобразует исходные показатели в словарь."""

        if baseline is None:
            return None

        if isinstance(baseline, pd.DataFrame):
            if baseline.empty:
                return None

            return baseline.iloc[0].to_dict()

        if isinstance(baseline, pd.Series):
            return baseline.to_dict()

        if isinstance(baseline, dict):
            return baseline.copy()

        return None

    def _detect_profile(self, df, profile=None):
        """Определяет выбранный профиль университета."""

        if profile:
            return str(profile).lower()

        # Проверяем состояние приложения.
        try:
            profile = st.session_state.get(
                "university_profile"
            )

            if profile:
                return str(profile).lower()

            if st.session_state.get("_force_dgsu", False):
                return "dgsu"

            if st.session_state.get("_force_donntu", False):
                return "donntu"

        except Exception:
            pass

        # Проверяем название университета.
        if 'university_name' in df.columns:
            name = str(
                df['university_name'].iloc[0]
            ).lower()

            if 'дгту' in name or 'dstu' in name:
                return "dgsu"

            if 'доннту' in name or 'donntu' in name:
                return "donntu"

        return None

    # -----------------------------------------------------
    # РАСЧЕТ ПРОГНОЗА ДЛЯ ДГТУ И ДОННТУ
    # -----------------------------------------------------

    def _profile_predict_rank(
        self,
        df,
        baseline,
        base_rank
    ):
        """
        Рассчитывает место относительно исходных показателей.

        Если показатели улучшаются, номер места уменьшается.
        Если показатели ухудшаются, номер места увеличивается.

        Максимальное изменение относительно базового места:
        20 позиций.
        """

        baseline = self._to_baseline_dict(baseline)

        if baseline is None:
            raise ValueError(
                "Не переданы исходные показатели университета."
            )

        total_change = 0.0
        total_weight = 0.0

        for feature, weight in FEATURE_WEIGHTS.items():

            if feature not in df.columns:
                continue

            if feature not in baseline:
                continue

            try:
                old_value = float(baseline[feature])
                new_value = float(df[feature].iloc[0])

            except (TypeError, ValueError):
                continue

            if not np.isfinite(old_value) or not np.isfinite(new_value):
                continue

            # Масштаб для защиты от деления на ноль.
            scale = FEATURE_SCALES.get(feature, 1.0)

            # Нормализованное изменение показателя.
            denominator = abs(old_value) + scale

            if denominator == 0:
                continue

            change = (new_value - old_value) / denominator

            # Ограничиваем влияние отдельного показателя.
            change = max(-1.0, min(1.0, change))

            total_change += change * weight
            total_weight += weight

        if total_weight == 0:
            return float(base_rank)

        average_change = total_change / total_weight

        # Ограничиваем общее влияние изменений.
        average_change = max(
            -1.0,
            min(1.0, average_change)
        )

        # Улучшение показателей уменьшает номер места.
        rank_change = average_change * 20

        predicted_rank = base_rank - rank_change

        predicted_rank = max(
            1.0,
            min(1000.0, predicted_rank)
        )

        return round(predicted_rank, 1)

    def _dgsu_predict_rank(self, df, baseline=None):
        """Специальный прогноз ДГТУ."""

        if baseline is None:
            baseline = DGSU_BASELINE

        return self._profile_predict_rank(
            df=df,
            baseline=baseline,
            base_rank=DGSU_BASE_RANK
        )

    def _donntu_predict_rank(self, df, baseline=None):
        """Специальный прогноз ДонНТУ."""

        if baseline is None:
            raise ValueError(
                "Для ДонНТУ не переданы исходные показатели. "
                "Добавь DONNTU_DATA.copy() в university_base_data "
                "при загрузке университета в main.py."
            )

        return self._profile_predict_rank(
            df=df,
            baseline=baseline,
            base_rank=DONNTU_BASE_RANK
        )

    # -----------------------------------------------------
    # ОСНОВНОЙ ПРОГНОЗ
    # -----------------------------------------------------

    def predict_rank(
        self,
        df: pd.DataFrame,
        baseline=None,
        profile=None
    ) -> float:
        """
        Прогнозирует место университета.

        ДГТУ: базовое место 58.
        ДонНТУ: базовое место 250.
        Остальные университеты: прогноз XGBoost.
        """

        try:
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)

            if df.empty:
                raise ValueError(
                    "Передан пустой набор данных."
                )

            current_profile = self._detect_profile(
                df,
                profile
            )

            # Получаем исходные показатели из session_state,
            # если они не переданы напрямую.
            if baseline is None:
                try:
                    baseline = st.session_state.get(
                        "university_base_data"
                    )
                except Exception:
                    baseline = None

            # ДГТУ.
            if current_profile in (
                "dgsu",
                "дгту",
                "dstu"
            ):
                return self._dgsu_predict_rank(
                    df,
                    baseline
                )

            # ДонНТУ.
            if current_profile in (
                "donntu",
                "доннту"
            ):
                return self._donntu_predict_rank(
                    df,
                    baseline
                )

            # -------------------------------------------------
            # ОБЫЧНЫЙ ПРОГНОЗ XGBOOST
            # -------------------------------------------------

            missing = set(self.feature_order) - set(df.columns)

            if missing:
                raise ValueError(
                    f"Отсутствуют признаки: {sorted(missing)}"
                )

            df_ordered = df[self.feature_order].copy()

            df_ordered = df_ordered.apply(
                pd.to_numeric,
                errors='coerce'
            )

            if df_ordered.isnull().any().any():
                raise ValueError(
                    "В данных есть пустые или нечисловые значения."
                )

            scaled_df = self.scaler.transform(df_ordered)

            pred_score = float(
                self.model.predict(scaled_df)[0]
            )

            # Преобразование балла в место.
            if pred_score >= 95:
                pred_rank = 1 + (100 - pred_score) * 0.25

            elif pred_score >= 90:
                pred_rank = 5 + (95 - pred_score) * 1.0

            elif pred_score >= 85:
                pred_rank = 10 + (90 - pred_score) * 2.0

            elif pred_score >= 75:
                pred_rank = 20 + (85 - pred_score) * 3.0

            elif pred_score >= 70:
                pred_rank = 50 + (80 - pred_score) * 5.0

            elif pred_score >= 60:
                pred_rank = 100 + (70 - pred_score) * 10.0

            else:
                pred_rank = 200 + (60 - pred_score) * 10.0

            return round(
                max(1, min(1000, pred_rank)),
                1
            )

        except Exception as e:
            st.error(f"Ошибка предсказания: {e}")
            print(traceback.format_exc())
            return 100.0

    # -----------------------------------------------------
    # РЕКОМЕНДАЦИИ ПО УЛУЧШЕНИЮ
    # -----------------------------------------------------

    def suggest_improvement(
        self,
        df: pd.DataFrame,
        desired_top: int,
        current_rank: float = None,
        allowed_features: list = None
    ):
        """Формирует рекомендации по улучшению показателей."""

        if current_rank is None:
            current_rank = self.predict_rank(df)

        if current_rank <= desired_top:
            return [], current_rank

        current_profile = self._detect_profile(df)

        recommendations = []

        # Для ДГТУ и ДонНТУ используем общие рекомендации.
        if current_profile in (
            "dgsu", "дгту", "dstu",
            "donntu", "доннту"
        ):

            baseline = self._to_baseline_dict(
                st.session_state.get(
                    "university_base_data"
                )
            )

            if baseline is None and current_profile in (
                "dgsu", "дгту", "dstu"
            ):
                baseline = DGSU_BASELINE

            if baseline is None:
                return [], current_rank

            for feature, weight in FEATURE_WEIGHTS.items():

                if allowed_features and feature not in allowed_features:
                    continue

                if feature not in df.columns:
                    continue

                if feature not in baseline:
                    continue

                try:
                    current_value = float(
                        df[feature].iloc[0]
                    )

                    base_value = float(
                        baseline[feature]
                    )

                except (TypeError, ValueError):
                    continue

                # Не рекомендуем ухудшать показатель.
                target_value = (
                    current_value * 1.15
                    if current_value > 0
                    else FEATURE_SCALES.get(feature, 1.0)
                )

                if target_value > current_value:
                    recommendations.append((
                        feature,
                        current_value,
                        round(target_value, 2),
                        weight
                    ))

            recommendations.sort(
                key=lambda item: item[3],
                reverse=True
            )

            recommendations = [
                (feature, current, target, weight)
                for feature, current, target, weight
                in recommendations[:5]
            ]

            # Это ориентировочная оценка, а не гарантированный прогноз.
            improved_rank = max(
                1,
                current_rank - min(
                    20,
                    (current_rank - desired_top) * 0.5
                )
            )

            return recommendations, round(improved_rank, 1)

        # Обычные рекомендации для остальных университетов.
        if allowed_features is None:
            allowed_features = [
                'scopus_publications',
                'niokr_total'
            ]

        for feature in allowed_features:

            if feature not in df.columns:
                continue

            try:
                current_value = float(
                    df[feature].iloc[0]
                )
            except (TypeError, ValueError):
                continue

            recommendations.append((
                feature,
                current_value,
                round(current_value * 1.5, 2)
            ))

        improved_rank = max(
            1,
            round(current_rank * 0.85, 1)
        )

        return recommendations[:3], improved_rank
