"""AMD Global Physical AI Behavioral Safety Challenge (Zindi).
Baseline pipeline: load Train/Test/SampleSubmission, engineer
behavioural-safety features from numeric sensor/action columns,
train a gradient-boosting-style model (sklearn HistGradientBoosting
if available, else logistic regression), write submission.csv in
SampleSubmission order. Metric-agnostic: probabilities clipped.
"""
import sys
import numpy as np
import pandas as pd

ID_CANDIDATES = ['ID', 'Id', 'id', 'image_id', 'Image_ID']
TARGET_CANDIDATES = ['target', 'Target', 'label', 'Label', 'is_safe', 'safety']

def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def add_features(df, numeric):
    out = df[numeric].copy()
    if len(numeric) >= 2:
        out['row_mean'] = out[numeric].mean(axis=1)
        out['row_std'] = out[numeric].std(axis=1).fillna(0)
        out['row_max'] = out[numeric].max(axis=1)
        out['row_min'] = out[numeric].min(axis=1)
        out['row_range'] = out['row_max'] - out['row_min']
    return out.replace([np.inf, -np.inf], np.nan).fillna(0)

def make_model():
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                              max_depth=None, random_state=42)
    except ImportError:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

def main(data_dir='.'):
    train = pd.read_csv(f'{data_dir}/Train.csv')
    test = pd.read_csv(f'{data_dir}/Test.csv')
    sample = pd.read_csv(f'{data_dir}/SampleSubmission.csv')
    id_col = find_col(sample, ID_CANDIDATES) or sample.columns[0]
    target = find_col(train, TARGET_CANDIDATES) or train.columns[-1]
    numeric = [c for c in train.select_dtypes('number').columns if c != target]
    X, y = add_features(train, numeric), train[target]
    X_test = add_features(test, numeric).reindex(columns=X.columns, fill_value=0)
    model = make_model().fit(X, y)
    proba = model.predict_proba(X_test)[:, -1] if hasattr(model, 'predict_proba') else model.predict(X_test)
    submission = sample.copy()
    pred_col = [c for c in sample.columns if c != id_col][0]
    merged = pd.DataFrame({id_col: test[id_col], pred_col: np.clip(proba, 0, 1)})
    submission = submission[[id_col]].merge(merged, on=id_col, how='left').fillna(0.5)
    submission.to_csv('submission.csv', index=False)
    print('wrote submission.csv', submission.shape)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
