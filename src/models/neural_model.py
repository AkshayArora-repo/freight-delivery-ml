"""
Neural network model with entity embeddings for freight delivery prediction.

Uses learned embeddings for high-cardinality categorical features (carrier, route, store)
similar to how word embeddings work in NLP. Demonstrates the V3 exploration approach
from the case study.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, mean_absolute_error

from src.features.pipeline import FEATURE_COLUMNS, TARGET_CLASSIFICATION, TARGET_REGRESSION


# Categorical features that get embeddings
EMBEDDING_FEATURES = ["carrier_id", "store_id", "supplier_id"]
# Continuous features
CONTINUOUS_FEATURES = [c for c in FEATURE_COLUMNS if c not in EMBEDDING_FEATURES]


class FreightEmbeddingNet(nn.Module):
    """Neural network with entity embeddings for categorical features."""

    def __init__(
        self,
        embedding_dims: dict[str, tuple[int, int]],
        n_continuous: int,
        task: str = "classification",
        hidden_dims: list[int] = [128, 64, 32],
        dropout: float = 0.3,
    ):
        super().__init__()
        self.task = task

        # Embedding layers for each categorical feature
        self.embeddings = nn.ModuleDict({
            name: nn.Embedding(num_classes, emb_dim)
            for name, (num_classes, emb_dim) in embedding_dims.items()
        })

        total_emb_dim = sum(dim for _, dim in embedding_dims.values())
        input_dim = total_emb_dim + n_continuous

        # MLP layers
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output = nn.Linear(prev_dim, 1)

    def forward(self, x_cat: dict[str, torch.Tensor], x_cont: torch.Tensor) -> torch.Tensor:
        emb_outputs = [self.embeddings[name](x_cat[name]) for name in self.embeddings]
        x = torch.cat(emb_outputs + [x_cont], dim=1)
        x = self.mlp(x)
        x = self.output(x)

        if self.task == "classification":
            x = torch.sigmoid(x)
        return x.squeeze(1)


class FreightNeuralModel:
    """Wrapper for training and inference with the embedding network."""

    def __init__(
        self,
        task: str = "classification",
        hidden_dims: list[int] = [128, 64, 32],
        embedding_dim: int = 8,
        lr: float = 0.001,
        epochs: int = 20,
        batch_size: int = 1024,
        dropout: float = 0.3,
    ):
        self.task = task
        self.name = f"NeuralNet_{task}"
        self.hidden_dims = hidden_dims
        self.embedding_dim = embedding_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.model = None
        self.label_encoders = {}
        self.embedding_dims = {}
        self.continuous_cols = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _prepare_data(self, df: pd.DataFrame, fit_encoders: bool = False):
        """Prepare categorical and continuous tensors."""
        cat_tensors = {}
        for col in EMBEDDING_FEATURES:
            if col not in df.columns:
                continue
            if fit_encoders:
                le = LabelEncoder()
                encoded = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                n_classes = len(le.classes_)
                emb_dim = min(self.embedding_dim, (n_classes + 1) // 2)
                self.embedding_dims[col] = (n_classes, emb_dim)
            else:
                le = self.label_encoders[col]
                # Handle unseen categories
                known = set(le.classes_)
                encoded = df[col].astype(str).map(
                    lambda x, le=le, known=known: le.transform([x])[0] if x in known else 0
                ).values

            cat_tensors[col] = torch.tensor(encoded, dtype=torch.long)

        self.continuous_cols = [c for c in CONTINUOUS_FEATURES if c in df.columns]
        cont_data = df[self.continuous_cols].fillna(0).values.astype(np.float32)

        if fit_encoders:
            self.cont_mean = cont_data.mean(axis=0)
            self.cont_std = cont_data.std(axis=0) + 1e-8

        cont_data = (cont_data - self.cont_mean) / self.cont_std
        cont_tensor = torch.tensor(cont_data, dtype=torch.float32)

        return cat_tensors, cont_tensor

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> "FreightNeuralModel":
        """Train the neural network."""
        target_col = TARGET_CLASSIFICATION if self.task == "classification" else TARGET_REGRESSION

        cat_train, cont_train = self._prepare_data(train_df, fit_encoders=True)
        y_train = torch.tensor(train_df[target_col].values, dtype=torch.float32)

        self.model = FreightEmbeddingNet(
            embedding_dims=self.embedding_dims,
            n_continuous=len(self.continuous_cols),
            task=self.task,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        if self.task == "classification":
            criterion = nn.BCELoss()
        else:
            criterion = nn.MSELoss()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

        # Create DataLoader
        n = len(y_train)
        indices = torch.arange(n)

        for epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(n)
            epoch_loss = 0
            n_batches = 0

            for i in range(0, n, self.batch_size):
                batch_idx = perm[i:i + self.batch_size]
                batch_cat = {k: v[batch_idx].to(self.device) for k, v in cat_train.items()}
                batch_cont = cont_train[batch_idx].to(self.device)
                batch_y = y_train[batch_idx].to(self.device)

                optimizer.zero_grad()
                pred = self.model(batch_cat, batch_cont)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / n_batches
            scheduler.step(avg_loss)

            if val_df is not None and (epoch + 1) % 5 == 0:
                val_metrics = self._evaluate(val_df)
                print(f"Epoch {epoch+1}/{self.epochs} — loss: {avg_loss:.4f} — val: {val_metrics}")

        return self

    def _evaluate(self, df: pd.DataFrame) -> str:
        target_col = TARGET_CLASSIFICATION if self.task == "classification" else TARGET_REGRESSION
        y = df[target_col].values
        pred = self.predict_proba(df) if self.task == "classification" else self.predict(df)

        if self.task == "classification":
            auc = roc_auc_score(y, pred)
            return f"AUC={auc:.4f}"
        else:
            mae = mean_absolute_error(y, pred)
            return f"MAE={mae:.2f}min"

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict on-time probability."""
        assert self.task == "classification"
        self.model.eval()
        cat, cont = self._prepare_data(df, fit_encoders=False)

        with torch.no_grad():
            cat_dev = {k: v.to(self.device) for k, v in cat.items()}
            cont_dev = cont.to(self.device)
            # Batch prediction to avoid OOM
            preds = []
            for i in range(0, len(cont), self.batch_size):
                batch_cat = {k: v[i:i+self.batch_size] for k, v in cat_dev.items()}
                batch_cont = cont_dev[i:i+self.batch_size]
                pred = self.model(batch_cat, batch_cont)
                preds.append(pred.cpu().numpy())

        return np.concatenate(preds)

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary label or delay minutes."""
        if self.task == "classification":
            return (self.predict_proba(df) >= threshold).astype(int)
        else:
            self.model.eval()
            cat, cont = self._prepare_data(df, fit_encoders=False)
            with torch.no_grad():
                cat_dev = {k: v.to(self.device) for k, v in cat.items()}
                pred = self.model(cat_dev, cont.to(self.device))
            return pred.cpu().numpy()

    def get_embeddings(self, feature_name: str) -> pd.DataFrame:
        """Extract learned embeddings for a categorical feature — useful for analysis."""
        assert feature_name in self.label_encoders
        le = self.label_encoders[feature_name]
        emb_layer = self.model.embeddings[feature_name]
        weights = emb_layer.weight.detach().cpu().numpy()

        return pd.DataFrame(
            weights,
            index=le.classes_,
            columns=[f"emb_{i}" for i in range(weights.shape[1])],
        )
