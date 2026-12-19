"""EmailModel: TF-IDF (word + char) text features hstacked with scaled header features -> logistic regression.
Lives in its own module so pickles load from any entry point."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

from threats.email_threats.features import CONTEXT, STRUCT, structured, text_of


class EmailModel:
    """Picklable model: text vectorizers + scaler + logistic regression, with a malicious threshold and explanations."""

    # Champion: C_reg=0.5 without sender context. EmailModel(C_reg=0.05, use_context=True) is the experiment in
    # threats/email_threats/select_config.py: far fewer false positives on unseen legitimate mail, but it trusts
    # authenticated partners and so misses polished vendor-compromise email. Kept off by choice (see threats/README.md).
    def __init__(self, C_reg=0.5, struct_weight=3.0, use_context=False):
        self.text = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000, sublinear_tf=True))])
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C_reg, max_iter=3000, class_weight="balanced")
        self.threshold = 0.5
        self.struct_weight = struct_weight
        self.struct_cols = STRUCT if use_context else [c for c in STRUCT if c not in CONTEXT]

    def _X(self, df, fit=False):
        T = self.text.fit_transform(text_of(df)) if fit else self.text.transform(text_of(df))
        S = structured(df)[self.struct_cols].to_numpy()
        S = self.scaler.fit_transform(S) if fit else self.scaler.transform(S)
        return sparse.hstack([T, sparse.csr_matrix(S * self.struct_weight)]).tocsr()

    def fit(self, df, y):
        self.clf.fit(self._X(df, fit=True), y)
        return self

    def predict_proba(self, df):
        return self.clf.predict_proba(self._X(df))

    def p_malicious(self, df):
        return 1 - self.predict_proba(df)[:, list(self.clf.classes_).index("benign")]

    def predict(self, df):
        P = self.predict_proba(df)
        cls = np.array(self.clf.classes_)
        b = list(cls).index("benign")
        mal = 1 - P[:, b] >= self.threshold
        P2 = P.copy(); P2[:, b] = -1
        return np.where(mal, cls[P2.argmax(1)], "benign")

    def explain(self, df_row, top=6):
        """Top features pushing this email toward its predicted class (coef * standardised value, so header features are
        relative to the average email), for the analyst."""
        X = self._X(df_row)
        k = list(self.clf.classes_).index(self.predict(df_row)[0])
        contrib = X.multiply(self.clf.coef_[k]).toarray()[0]
        names = list(self.text.get_feature_names_out()) + [f"hdr:{s}" for s in self.struct_cols]
        idx = np.argsort(contrib)[::-1][:top]
        return [(names[i], round(float(contrib[i]), 3)) for i in idx if contrib[i] > 0]
