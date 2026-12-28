"""Latih 3 model (GridSearchCV), pilih terbaik dari recall macro CV. Jalankan: python train_model.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DIR = Path(__file__).parent
df = pd.read_csv(DIR / 'Data' / 'motor.csv')
X, y = df.drop(columns='kerusakan'), df['kerusakan']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)


def pipe(clf):
    return Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()), ('clf', clf)])


kandidat = {
    'Logistic Regression': (pipe(LogisticRegression(max_iter=3000, class_weight='balanced')), {'clf__C': [.1, 1, 10]}),
    'Random Forest': (pipe(RandomForestClassifier(random_state=42, class_weight='balanced')),
                      {'clf__n_estimators': [100, 200], 'clf__max_depth': [None, 10], 'clf__min_samples_leaf': [1, 4]}),
    'SVM (RBF)': (pipe(SVC(class_weight='balanced')), {'clf__C': [.5, 5], 'clf__gamma': ['scale', .05]}),
}
hasil, metrik = {}, {}
for nama, (est, grid) in kandidat.items():
    gs = GridSearchCV(est, grid, cv=cv, scoring='recall_macro', n_jobs=-1).fit(X_tr, y_tr)
    p = gs.predict(X_te)
    hasil[nama] = gs.best_estimator_
    metrik[nama] = {'cv_recall': gs.best_score_, 'akurasi': accuracy_score(y_te, p),
                    'precision': precision_score(y_te, p, average='macro'),
                    'recall': recall_score(y_te, p, average='macro'), 'f1': f1_score(y_te, p, average='macro')}
    print(nama, {k: round(v, 3) for k, v in metrik[nama].items()})

terbaik = max(metrik, key=lambda n: metrik[n]['cv_recall'])
model = hasil[terbaik]
joblib.dump(model, DIR / 'model_motor.pkl')
info = {'terbaik': terbaik, 'metrik': metrik, 'n_data': len(df), 'kelas': model.classes_.tolist(),
        'confusion': confusion_matrix(y_te, model.predict(X_te), labels=model.classes_).tolist()}
(DIR / 'metrik.json').write_text(json.dumps(info, indent=2))
print('Model terbaik:', terbaik)
