"""Display saved HS-DT and C4 findings. No training occurs."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / 'docs'

def main():
    for title, filename, columns in [
        ('Expert forecasts', 'expert_comparison.csv', ['model', 'sequence_R2', 'lead24_R2']),
        ('C4 vs. its HS-DT baseline', 'c4_components.csv',
         ['model', 'sequence_R2', 'lead24_R2', 'sequence_MSE_m2']),
        ('Full-day R2 gain and 95% confidence interval', 'c4_paired_sequence.csv',
         ['region', 'delta_R2', 'ci_low', 'ci_high', 'positive_seeds']),
    ]:
        print('\n' + title)
        scores = pd.read_csv(ROOT / 'results/main_findings' / filename)
        print(scores[columns].to_string(index=False, float_format='{:.6f}'.format))
    scale = pd.read_csv(ROOT / 'results/controls/scale_scores_by_seed.csv')
    scale = scale.groupby(['region', 'scale'])[['CRPS', 'NLL', 'coverage_95', 'width_95']].mean()
    print('\nC4 forecast spread (five-run averages)')
    print(scale.to_string())
    print('\nEnsemble comparisons are in docs/results/controls/.')

if __name__ == '__main__':
    main()
