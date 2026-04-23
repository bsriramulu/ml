# =============================================
# src/visualizer.py
#
# RESPONSIBILITY: Creates all charts and plots.
#
# Charts produced:
# 1. Feature Importance Bar Chart
# 2. Learning Curve (The Error Mountain!)
# 3. Predicted vs Actual Scatter Plot
# 4. Residuals Distribution Plot
# =============================================

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
import pandas as pd
import logging
import os

logger = logging.getLogger(__name__)


class Visualizer:
    """
    Handles all visualization and plot generation.

    Attributes
    ----------
    config : dict - The 'outputs.plots' section from config.yaml
    """

    def __init__(self, config: dict):
        """
        Parameters
        ----------
        config : dict - Plot configuration (DPI, style, paths)
        """
        self.config = config

        # Apply the global plot style from config
        # seaborn-whitegrid gives clean, professional charts
        try:
            plt.style.use(config.get('style', 'seaborn-v0_8-whitegrid'))
        except OSError:
            plt.style.use('ggplot')

        logger.info("Visualizer initialized.")

    def plot_feature_importance(
        self,
        model,
        feature_names: list
    ) -> None:
        """
        Creates a horizontal bar chart of feature importances.

        Feature importance tells us which input variables had the 
        biggest impact on reducing prediction error across all trees.

        Parameters
        ----------
        model         : XGBRegressor - Trained XGBoost model
        feature_names : list         - Names of the feature columns
        """
        filepath = self.config['feature_importance']

        # Extract importance scores from the trained model
        importance_scores = model.feature_importances_

        # Combine into a sorted DataFrame
        importance_df = pd.DataFrame({
            'Feature'   : feature_names,
            'Importance': importance_scores
        }).sort_values('Importance', ascending=True)  # ascending for horizontal bar

        fig, ax = plt.subplots(figsize=(10, 6))

        # Color palette: gradient from light to dark blue
        colors = plt.cm.Blues(
            np.linspace(0.4, 0.9, len(importance_df))
        )

        bars = ax.barh(
            importance_df['Feature'],
            importance_df['Importance'],
            color=colors,
            edgecolor='black',
            height=0.6
        )

        # Add value labels at the end of each bar
        for bar, val in zip(bars, importance_df['Importance']):
            ax.text(
                bar.get_width() + 0.005,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}',
                va='center',
                fontsize=10,
                fontweight='bold'
            )

        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_ylabel('Feature',          fontsize=12)
        ax.set_title(
            'XGBoost Feature Importance\n'
            'Which factors drive house prices the most?',
            fontsize=14, fontweight='bold'
        )

        plt.tight_layout()
        self._save(fig, filepath)

    def plot_learning_curve(self, evals_result: dict) -> None:
        """
        Plots training and test RMSE per boosting round.

        This is the "Error Mountain Descent" visualization!
        Watch the error decrease as more trees are added.

        Parameters
        ----------
        evals_result : dict - Output of model.evals_result()
                              Contains RMSE per round for both
                              training and test sets
        """
        filepath = self.config['learning_curve']

        # Extract error progression from each round
        train_rmse  = evals_result['validation_0']['rmse']
        test_rmse   = evals_result['validation_1']['rmse']
        rounds      = range(1, len(train_rmse) + 1)

        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot training error (blue solid line)
        ax.plot(rounds, train_rmse,
                label='Training Error (RMSE)',
                color='steelblue',
                linewidth=2)

        # Plot test error (red dashed line)
        ax.plot(rounds, test_rmse,
                label='Testing Error (RMSE)',
                color='crimson',
                linewidth=2,
                linestyle='--')

        # Mark the point of lowest test error (the valley!)
        best_round = np.argmin(test_rmse)
        best_rmse  = min(test_rmse)

        ax.axvline(x=best_round + 1, color='green',
                   linestyle=':', linewidth=1.5,
                   label=f'Best Round = #{best_round + 1}')

        ax.annotate(
            f'Lowest Error\n${best_rmse:,.0f}',
            xy=(best_round + 1, best_rmse),
            xytext=(best_round + 20, best_rmse + 10000),
            arrowprops=dict(arrowstyle='->', color='green'),
            fontsize=10, color='darkgreen'
        )

        ax.set_xlabel('Number of Trees (Boosting Rounds)', fontsize=12)
        ax.set_ylabel('RMSE Error ($)',                    fontsize=12)
        ax.set_title(
            'XGBoost Learning Curve\n'
            'The Error Mountain Being Descended with Each Tree!',
            fontsize=14, fontweight='bold'
        )
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        self._save(fig, filepath)

    def plot_prediction_vs_actual(
        self,
        y_actual: pd.Series,
        y_predicted: np.ndarray
    ) -> None:
        """
        Scatter plot comparing predicted prices to actual prices.

        A perfect model would show all points on the diagonal line.
        Points above/below the line show over/under predictions.

        Parameters
        ----------
        y_actual    : pd.Series  - True house prices
        y_predicted : np.ndarray - Model predicted prices
        """
        filepath = self.config['prediction_vs_actual']

        fig, ax = plt.subplots(figsize=(10, 8))

        # Scatter plot of actual vs predicted
        ax.scatter(
            y_actual, y_predicted,
            alpha=0.5, color='steelblue',
            edgecolors='white', s=60,
            label='Predictions'
        )

        # Draw the "perfect prediction" diagonal line
        # If a point lands ON this line, prediction = actual
        min_val = min(y_actual.min(), y_predicted.min())
        max_val = max(y_actual.max(), y_predicted.max())
        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            'r--', linewidth=2,
            label='Perfect Prediction Line'
        )

        ax.set_xlabel('Actual Price ($)',    fontsize=12)
        ax.set_ylabel('Predicted Price ($)', fontsize=12)
        ax.set_title(
            'Predicted vs Actual House Prices\n'
            'Closer to the diagonal = Better predictions',
            fontsize=14, fontweight='bold'
        )
        ax.legend(fontsize=11)

        # Format axes as currency
        ax.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f'${x:,.0f}')
        )
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f'${x:,.0f}')
        )

        plt.tight_layout()
        self._save(fig, filepath)

    def plot_residuals(
        self,
        y_actual: pd.Series,
        y_predicted: np.ndarray
    ) -> None:
        """
        Plots the distribution of prediction errors (residuals).

        Residuals = Actual - Predicted
        A good model should have residuals:
        - Centered around 0 (no systematic bias)
        - Normally distributed (like a bell curve)
        - No obvious pattern (random errors)

        Parameters
        ----------
        y_actual    : pd.Series  - True house prices
        y_predicted : np.ndarray - Model predicted prices
        """
        filepath  = self.config['residuals']
        residuals = y_actual.values - y_predicted

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # --- Left Plot: Residual Distribution (Histogram) ---
        axes[0].hist(
            residuals, bins=30,
            color='steelblue', edgecolor='black', alpha=0.8
        )
        axes[0].axvline(x=0, color='red', linestyle='--',
                        linewidth=2, label='Zero Error Line')
        axes[0].set_xlabel('Prediction Error ($)', fontsize=12)
        axes[0].set_ylabel('Count of Houses',      fontsize=12)
        axes[0].set_title(
            'Distribution of Prediction Errors\n'
            'Should look like a bell curve centered at 0',
            fontsize=12, fontweight='bold'
        )
        axes[0].legend()

        # --- Right Plot: Residuals vs Predicted Values ---
        axes[1].scatter(
            y_predicted, residuals,
            alpha=0.5, color='steelblue',
            edgecolors='white', s=60
        )
        axes[1].axhline(y=0, color='red', linestyle='--',
                        linewidth=2, label='Zero Error Line')
        axes[1].set_xlabel('Predicted Price ($)', fontsize=12)
        axes[1].set_ylabel('Residual Error ($)',  fontsize=12)
        axes[1].set_title(
            'Residuals vs Predicted Prices\n'
            'Should show random scatter (no pattern)',
            fontsize=12, fontweight='bold'
        )
        axes[1].legend()

        plt.suptitle(
            'Residual Analysis',
            fontsize=14, fontweight='bold', y=1.02
        )
        plt.tight_layout()
        self._save(fig, filepath)

    def _save(self, fig, filepath: str) -> None:
        """
        Private helper method to save any figure to disk.

        Parameters
        ----------
        fig      : matplotlib.Figure - The figure to save
        filepath : str               - Where to save the plot
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        fig.savefig(filepath, dpi=self.config['dpi'], bbox_inches='tight')
        plt.close(fig)  # Close to free memory
        logger.info(f"Plot saved to: {filepath}")
