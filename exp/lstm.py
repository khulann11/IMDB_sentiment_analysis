import warnings
warnings.filterwarnings("ignore")

from utils import load_imdb
from logger import setup_logger

import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


logger = setup_logger("lstm")
logger.info("Starting LSTM experiment")


train_df = load_imdb("train")
test_df  = load_imdb("test")

X_train_texts = train_df["text"].tolist()
y_train = train_df["label"].values
X_test_texts = test_df["text"].tolist()
y_test = test_df["label"].values

logger.info(f"Train size: {len(X_train_texts)}, Test size: {len(X_test_texts)}")


vocab_size = 20000
max_len = 300

tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train_texts)

X_train_seq = tokenizer.texts_to_sequences(X_train_texts)
X_test_seq  = tokenizer.texts_to_sequences(X_test_texts)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding="post")
X_test_pad  = pad_sequences(X_test_seq,  maxlen=max_len, padding="post")

logger.info("Tokenization and padding completed")

embedding_dims = [100, 200]      # 2
lstm_units = [64, 128]           # 2
dropouts = [0.2]                 # 1
learning_rates = [1e-3, 5e-4]    # 2

# 2×2×1×2 = 8 (~10) 
for emb_dim in embedding_dims:
    for units in lstm_units:
        for dr in dropouts:
            for lr in learning_rates:

                logger.info(
                    f"Training LSTM | emb_dim={emb_dim}, units={units}, "
                    f"dropout={dr}, lr={lr}"
                )

                model = Sequential([
                    Embedding(
                        input_dim=vocab_size,
                        output_dim=emb_dim,
                        input_length=max_len,
                        mask_zero=True          # padding mask 
                    ),
                    LSTM(units),
                    Dropout(dr),
                    Dense(1, activation="sigmoid")
                ])

                model.compile(
                    optimizer=Adam(learning_rate=lr),
                    loss="binary_crossentropy",
                    metrics=["accuracy"]
                )

                es = EarlyStopping(
                    monitor="val_loss",
                    patience=1,
                    restore_best_weights=True
                )

                history = model.fit(
                    X_train_pad, y_train,
                    validation_split=0.1,
                    epochs=3,
                    batch_size=64,
                    callbacks=[es],
                    verbose=0
                )

                loss, acc = model.evaluate(X_test_pad, y_test, verbose=0)

                logger.info(
                    f"RESULT | emb_dim={emb_dim}, units={units}, "
                    f"lr={lr} => Accuracy={acc:.4f}"
                )
