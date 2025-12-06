import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from typing import List, Tuple, Dict, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import Dataset, DataLoader, TensorDataset
from copy import deepcopy

class DNNClassifier:
    def __init__(self,
                 hidden_layers: List[int] = [128, 64, 32],
                 dropout_rate: float = 0.3,
                 learning_rate: float = 0.001,
                 epochs: int = 50,
                 batch_size: int = 64,
                 patience: int = 10,
                 save_path: Optional[str] = None,
                 verbose: bool = True,
                 device: Optional[str] = None):
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.save_path = save_path
        self.verbose = verbose
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = StandardScaler()
        self.model = None
        self.num_classes = None
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        self._best_model_state = None
        self._X_val = None
        self._y_val = None

    def _build_model(self, input_dim: int, num_classes: int) -> nn.Module:
        layers = []
        prev_dim = input_dim
        for hidden_dim in self.hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            prev_dim = hidden_dim
        net = nn.Sequential(*layers)
        if num_classes == 2:
            output = nn.Linear(prev_dim, 1)
            self._is_binary = True
        else:
            output = nn.Linear(prev_dim, num_classes)
            self._is_binary = False
        class Wrapper(nn.Module):
            def __init__(self, hidden: nn.Sequential, output: nn.Linear, is_binary: bool):
                super().__init__()
                self.hidden = hidden
                self.output = output
                self.is_binary = is_binary
            def forward(self, x):
                x = self.hidden(x)
                x = self.output(x)
                return x
        return Wrapper(net, output, num_classes == 2)

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> None:
        """Train the model with optional validation data for early stopping."""
        input_dim = X.shape[1]
        num_classes = int(len(np.unique(y)))
        self.num_classes = num_classes
        self.model = self._build_model(input_dim, num_classes).to(self.device)

        # Fit scaler and transform training data
        X_scaled = self.scaler.fit_transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        
        if num_classes == 2:
            y_tensor = torch.FloatTensor(y.reshape(-1, 1))
            criterion = nn.BCEWithLogitsLoss()
        else:
            y_tensor = torch.LongTensor(y)
            criterion = nn.CrossEntropyLoss()

        dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

        # Prepare validation data if provided
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            X_val_tensor = torch.FloatTensor(X_val_scaled)
            if num_classes == 2:
                y_val_tensor = torch.FloatTensor(y_val.reshape(-1, 1))
            else:
                y_val_tensor = torch.LongTensor(y_val)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        # Training loop with early stopping
        best_val_loss = float('inf')
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None

        if self.verbose:
            print(f"Starting DNN training on device: {self.device}")
            print(f"Architecture: {input_dim} -> {' -> '.join(map(str, self.hidden_layers))} -> {num_classes}")
            print(f"Total epochs: {self.epochs}, Batch size: {self.batch_size}, LR: {self.learning_rate}")
            if val_loader is not None:
                print(f"Early stopping enabled with patience: {self.patience}\n")

        for epoch in range(self.epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                if num_classes == 2:
                    preds = (torch.sigmoid(logits) >= 0.5).float()
                else:
                    preds = torch.argmax(logits, dim=1).unsqueeze(1)
                train_correct += (preds == batch_y).sum().item()
                train_total += batch_y.size(0)
            
            avg_train_loss = train_loss / len(train_loader)
            train_acc = train_correct / train_total
            self.history['train_loss'].append(avg_train_loss)
            self.history['train_acc'].append(train_acc)
            
            # Validation phase
            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device)
                        batch_y = batch_y.to(self.device)
                        logits = self.model(batch_X)
                        loss = criterion(logits, batch_y)
                        val_loss += loss.item()
                        
                        if num_classes == 2:
                            preds = (torch.sigmoid(logits) >= 0.5).float()
                        else:
                            preds = torch.argmax(logits, dim=1).unsqueeze(1)
                        val_correct += (preds == batch_y).sum().item()
                        val_total += batch_y.size(0)
                
                avg_val_loss = val_loss / len(val_loader)
                val_acc = val_correct / val_total
                self.history['val_loss'].append(avg_val_loss)
                self.history['val_acc'].append(val_acc)
                
                scheduler.step(avg_val_loss)
                
                # Print progress
                if self.verbose:
                    print(f"Epoch [{epoch+1:3d}/{self.epochs}] | "
                          f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                          f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f} | "
                          f"Patience: {patience_counter}/{self.patience}")
                
                # Early stopping based on best validation accuracy
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    # Should be deep copy of the model state dictionary
                    best_model_state = deepcopy(self.model.state_dict())
                    # best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1
                
                if patience_counter >= self.patience:
                    if self.verbose:
                        print(f"\nEarly stopping triggered at epoch {epoch+1}")
                        print(f"Best validation accuracy: {best_val_acc:.4f} (val_loss: {best_val_loss:.4f})")
                    break
            else:
                # No validation, save last model state
                best_model_state = deepcopy(self.model.state_dict())
                # best_model_state = self.model.state_dict().copy()
                if self.verbose:
                    print(f"Epoch [{epoch+1:3d}/{self.epochs}] | "
                          f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
        
        # Load best model and save state
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            self._best_model_state = best_model_state
            if self.verbose:
                print(f"\nTraining completed. Best model loaded.")
        
        # Save model if path provided
        if self.save_path:
            os.makedirs(os.path.dirname(self.save_path) if os.path.dirname(self.save_path) else '.', exist_ok=True)
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'scaler': self.scaler,
                'num_classes': self.num_classes,
                'hidden_layers': self.hidden_layers,
                'dropout_rate': self.dropout_rate,
                'history': self.history
            }, self.save_path)
            if self.verbose:
                print(f"Model saved to: {self.save_path}\n")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Ensure best model is loaded before prediction
        if self._best_model_state is not None:
            self.model.load_state_dict(self._best_model_state)
        
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        with torch.no_grad():
            logits = self.model(X_tensor)
        if self.num_classes == 2:
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            return (probs >= 0.5).astype(int)
        else:
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            return preds
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for input samples."""
        # Ensure best model is loaded before prediction
        if self._best_model_state is not None:
            self.model.load_state_dict(self._best_model_state)
        
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        with torch.no_grad():
            logits = self.model(X_tensor)
        
        if self.num_classes == 2:
            # Binary classification: return probabilities for [class 0, class 1]
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            return np.column_stack([1 - probs, probs])
        else:
            # Multi-class: apply softmax to get probabilities
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            return probs


class DNNRegressor:
    """Deep Neural Network for regression tasks."""
    
    def __init__(self,
                 hidden_layers: List[int] = [128, 64, 32],
                 dropout_rate: float = 0.3,
                 learning_rate: float = 0.001,
                 epochs: int = 50,
                 batch_size: int = 64,
                 patience: int = 10,
                 save_path: Optional[str] = None,
                 verbose: bool = True,
                 device: Optional[str] = None):
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.save_path = save_path
        self.verbose = verbose
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = StandardScaler()
        self.model = None
        self.history = {'train_loss': [], 'val_loss': []}
        self._best_model_state = None
        self._X_val = None
        self._y_val = None

    def _build_model(self, input_dim: int) -> nn.Module:
        """Build regression model architecture."""
        layers = []
        prev_dim = input_dim
        for hidden_dim in self.hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer for regression (single value)
        layers.append(nn.Linear(prev_dim, 1))
        return nn.Sequential(*layers)

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> None:
        """Train the regression model with optional validation data for early stopping."""
        input_dim = X.shape[1]
        self.model = self._build_model(input_dim).to(self.device)

        # Fit scaler and transform training data
        X_scaled = self.scaler.fit_transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        y_tensor = torch.FloatTensor(y.reshape(-1, 1))

        dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # MSE loss for regression
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

        # Prepare validation data if provided
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            X_val_tensor = torch.FloatTensor(X_val_scaled)
            y_val_tensor = torch.FloatTensor(y_val.reshape(-1, 1))
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        # Training loop with early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        if self.verbose:
            print(f"Starting DNN Regression training on device: {self.device}")
            print(f"Architecture: {input_dim} -> {' -> '.join(map(str, self.hidden_layers))} -> 1 (regression)")
            print(f"Total epochs: {self.epochs}, Batch size: {self.batch_size}, LR: {self.learning_rate}")
            if val_loader is not None:
                print(f"Early stopping enabled with patience: {self.patience}\n")

        for epoch in range(self.epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            self.history['train_loss'].append(avg_train_loss)
            
            # Validation phase
            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device)
                        batch_y = batch_y.to(self.device)
                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                
                avg_val_loss = val_loss / len(val_loader)
                self.history['val_loss'].append(avg_val_loss)
                
                scheduler.step(avg_val_loss)
                
                # Print progress
                if self.verbose:
                    print(f"Epoch [{epoch+1:3d}/{self.epochs}] | "
                          f"Train Loss: {avg_train_loss:.4f} | "
                          f"Val Loss: {avg_val_loss:.4f} | "
                          f"Patience: {patience_counter}/{self.patience}")
                
                # Early stopping
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1
                
                if patience_counter >= self.patience:
                    if self.verbose:
                        print(f"\nEarly stopping triggered at epoch {epoch+1}")
                        print(f"Best validation loss: {best_val_loss:.4f}")
                    break
            else:
                # No validation, save last model state
                best_model_state = self.model.state_dict().copy()
                if self.verbose:
                    print(f"Epoch [{epoch+1:3d}/{self.epochs}] | "
                          f"Train Loss: {avg_train_loss:.4f}")
        
        # Load best model and save state
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            self._best_model_state = best_model_state
            if self.verbose:
                print(f"\nTraining completed. Best model loaded.")
        
        # Save model if path provided
        if self.save_path:
            os.makedirs(os.path.dirname(self.save_path) if os.path.dirname(self.save_path) else '.', exist_ok=True)
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'scaler': self.scaler,
                'hidden_layers': self.hidden_layers,
                'dropout_rate': self.dropout_rate,
                'history': self.history
            }, self.save_path)
            if self.verbose:
                print(f"Model saved to: {self.save_path}\n")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous values."""
        # Ensure best model is loaded before prediction
        if self._best_model_state is not None:
            self.model.load_state_dict(self._best_model_state)
        
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_tensor)
        return outputs.cpu().numpy().flatten()