from utils import load_imdb
from logger import setup_logger

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# INIT LOGGER
logger = setup_logger("tfidf_rf_cv")
logger.info("="*60)
logger.info("TF-IDF + Random Forest (Hyperparameter loop + CV)")
logger.info("="*60)

# LOAD DATA
train_df = load_imdb("train")
X = train_df["text"]
y = train_df["label"]

logger.info(f"Train samples: {len(train_df)}")

# SETTINGS
N_ESTIMATORS_LIST = [100, 200]
MAX_DEPTH_LIST = [None, 20, 40]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# LOOP
for n_estimators in N_ESTIMATORS_LIST:
    for max_depth in MAX_DEPTH_LIST:
        logger.info("-"*50)
        logger.info(
            f"START | RandomForest n_estimators={n_estimators}, max_depth={max_depth}"
        )

        fold_acc, fold_f1 = [], []

        for fold_id, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
            logger.info(f" Fold {fold_id}/5")

            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            pipeline = Pipeline([
                ("tfidf", TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    stop_words="english"
                )),
                ("clf", RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    n_jobs=-1,
                    random_state=42
                ))
            ])

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_val)

            acc = accuracy_score(y_val, y_pred)
            f1  = f1_score(y_val, y_pred)

            fold_acc.append(acc)
            fold_f1.append(f1)

            logger.info(f"  Fold {fold_id} | Acc={acc:.4f}, F1={f1:.4f}")

        logger.info(
            f"END | RF n={n_estimators}, depth={max_depth} | "
            f"Mean Acc={np.mean(fold_acc):.4f} ± {np.std(fold_acc):.4f} | "
            f"Mean F1={np.mean(fold_f1):.4f} ± {np.std(fold_f1):.4f}"
        )
