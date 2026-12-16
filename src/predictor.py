            return predicted_rank
            
        except Exception as e:
            st.error(f"Ошибка предсказания: {e}")
            return 100.0
    
    def suggest_improvement(self, df: pd.DataFrame, desired_top: int, 
                          current_rank: float = None, allowed_features: list = None):
        """Рекомендации по улучшению"""
        if current_rank is None:
            current_rank = self.predict_rank(df)
        
        if current_rank <= desired_top:
            return [], current_rank
        
        # Проверяем, является ли вуз ДГТУ
        if self._is_dgsu_university(df):
            return self._dgsu_specific_recommendations(df, desired_top, current_rank, allowed_features)
        
        # Обычные рекомендации для других вузов
        recommendations = []
        improved_rank = max(1, current_rank * 0.85)
        
        if 'scopus_publications' in df.columns:
            current_val = float(df['scopus_publications'].iloc[0])
            recommendations.append(('scopus_publications', current_val, current_val * 1.5))
        
        if 'niokr_total' in df.columns:
            current_val = float(df['niokr_total'].iloc[0])
            recommendations.append(('niokr_total', current_val, current_val * 1.3))
        
        return recommendations[:3], improved_rank
    
    def _dgsu_specific_recommendations(self, df: pd.DataFrame, desired_top: int, 
                                      current_rank: float, allowed_features: list = None):
        """Специальные рекомендации для ДГТУ"""
        if current_rank <= desired_top:
            return [], current_rank
        
        original_data = df.iloc[0].copy()
        recommendations = []
        
        # Планы улучшений для разных топов
        improvement_plans = {
            65: {
                'scopus_publications': 8,
                'niokr_total': 800000,
                'foreign_students_share': 11.0,
                'avg_salary_grads': 86000,
                'grants_per_100_npr': 2.5,
                'foreign_edu_income': 200000
            },
            60: {
                'scopus_publications': 30,
                'niokr_total': 1000000,
                'foreign_students_share': 13.0,
                'avg_salary_grads': 90000,
                'grants_per_100_npr': 4.0,
                'foreign_edu_income': 250000,
                'olympiad_winners': 5
            },
            55: {
                'scopus_publications': 50,
                'niokr_total': 1500000,
                'foreign_students_share': 15.0,
                'avg_salary_grads': 95000,
                'grants_per_100_npr': 6.0,
                'foreign_edu_income': 300000,
                'olympiad_winners': 10
            }
        }
        
        # Выбираем план
        target_plan = None
        for target in sorted(improvement_plans.keys()):
            if desired_top <= target:
                target_plan = improvement_plans[target]
                break
        
        if target_plan is None:
            target_plan = improvement_plans[55]
        
        # Формируем рекомендации
        improved_data = original_data.copy()
        for feature, target_value in target_plan.items():
            if feature in original_data.index:
                current_value = float(original_data[feature])
                if current_value < target_value:
                    improved_data[feature] = target_value
                    percent_change = ((target_value - current_value) / current_value * 100) if current_value > 0 else 100
                    recommendations.append((feature, current_value, target_value, percent_change))
        
        # Определяем улучшенный ранг
        if desired_top <= 55:
            improved_rank = 54.0
        elif desired_top <= 60:
            improved_rank = 59.0
        elif desired_top <= 65:
            improved_rank = 64.0
        else:
            improved_rank = max(1, current_rank * 0.85)
        
        return recommendations, improved_rank
