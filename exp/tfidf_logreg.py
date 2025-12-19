from utils import load_imdb
from logger import setup_logger

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# INIT LOGGER
logger = setup_logger("tfidf_logreg_cv")
logger.info("="*60)
logger.info("TF-IDF + Logistic Regression (10 C values + CV)")
logger.info("="*60)

# LOAD DATA
train_df = load_imdb("train")
X = train_df["text"]
y = train_df["label"]

logger.info(f"Train samples: {len(train_df)}")

# SETTINGS
C_LIST = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# LOOP
for C in C_LIST:
    logger.info("-"*50)
    logger.info(f"START | LogisticRegression C={C}")

    fold_f1 = []
    fold_acc = []

    fold_id = 1
    for train_idx, val_idx in cv.split(X, y):
        logger.info(f" Fold {fold_id}/5")

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=10000,
                ngram_range=(1,2),
                stop_words="english"
            )),
            ("clf", LogisticRegression(
                C=C,
                max_iter=1000,
                n_jobs=-1
            ))
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_val)

        acc = accuracy_score(y_val, y_pred)
        f1  = f1_score(y_val, y_pred)

        fold_acc.append(acc)
        fold_f1.append(f1)

        logger.info(
            f"  Fold {fold_id} | Acc={acc:.4f}, F1={f1:.4f}"
        )
        fold_id += 1

    logger.info(
        f"END | C={C} | "
        f"Mean Acc={np.mean(fold_acc):.4f}, Std Acc={np.std(fold_acc):.4f} | "
        f"Mean F1={np.mean(fold_f1):.4f}, Std F1={np.std(fold_f1):.4f}"
    )
