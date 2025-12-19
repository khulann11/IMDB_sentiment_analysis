from utils import load_imdb
from utils_w2v import W2V
from logger import setup_logger

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# INIT LOGGER
logger = setup_logger("w2v_skipgram_randomforest_cv")
logger.info("="*60)
logger.info("Word2Vec Skip-gram + RandomForest (CV)")
logger.info("="*60)

# LOAD DATA
train_df = load_imdb("train")
X = train_df["text"]
y = train_df["label"]

logger.info(f"Train samples: {len(train_df)}")

# SETTINGS
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logger.info("-"*50)
logger.info("START | W2V Skip-gram + RandomForest")

fold_acc = []
fold_f1  = []

fold_id = 1
for train_idx, val_idx in cv.split(X, y):
    logger.info(f" Fold {fold_id}/5")

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    pipeline = Pipeline([
        ("w2v", W2V(sg=1)),   # ✅ Skip-gram
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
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
    fold_id += 1

logger.info(
    f"END | "
    f"Mean Acc={np.mean(fold_acc):.4f}, Std Acc={np.std(fold_acc):.4f} | "
    f"Mean F1={np.mean(fold_f1):.4f}, Std F1={np.std(fold_f1):.4f}"
)
