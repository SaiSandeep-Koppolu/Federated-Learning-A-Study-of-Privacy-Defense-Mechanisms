import copy
import time
import warnings
import torch
import numpy as np
import torch.nn as nn
from opacus import PrivacyEngine
from SMCProtocol import ShamirSMC
from opacus.validators import ModuleValidator
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

warnings.filterwarnings('ignore', message='Full backward hook is firing')
warnings.filterwarnings('ignore', message='Secure RNG turned off')

"""Functions for the weights as one flat vector"""

def GetFlatWeights(model) -> np.ndarray:
    return torch.cat([p.detach().cpu().flatten() for p in model.parameters()]).numpy().astype(np.float64)


def SetFlatWeights(model, flat: np.ndarray) -> None:
    offset = 0
    for p in model.parameters():
        n = p.numel()
        chunk = torch.from_numpy(flat[offset:offset + n].copy()).view_as(p)
        p.data.copy_(chunk.to(device=p.device, dtype=p.dtype))
        offset += n


""" Evaluation """

def Evaluate(model, X: torch.Tensor, y: torch.Tensor, threshold: float = 0.5) -> dict:
    model.eval()
    probs = model.Get_Predicted_Probabilities(X.to(DEVICE)).squeeze(1).cpu().numpy()
    labels = y.cpu().numpy().astype(int)
    preds = (probs >= threshold).astype(int)
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = float('nan')
    return {
        'auc':       auc,
        'f1':        f1_score(labels, preds, zero_division=0),
        'recall':    recall_score(labels, preds, zero_division=0),
        'precision': precision_score(labels, preds, zero_division=0),
        'accuracy':  accuracy_score(labels, preds),
    }


""" Client: owns its data, a local model copy and a persistent optimizer """

class Client:

    def __init__(self, cid, X_train, y_train, X_test, y_test, template_model, batch_size, lr):
        self.cid     = cid
        self.X_train = X_train.to(DEVICE)
        self.y_train = y_train.to(DEVICE)
        self.X_test  = X_test.to(DEVICE)
        self.y_test  = y_test.to(DEVICE)
        self.n       = len(self.X_train)

        self.model     = copy.deepcopy(template_model).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loader    = DataLoader(TensorDataset(self.X_train, self.y_train),
                                    batch_size=batch_size, shuffle=True)

        pos = float(self.y_train.sum().item())
        neg = float(self.n - pos)
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], device=DEVICE))

        self.privacy_engine   = None
        self.noise_multiplier = None
        self.max_grad_norm    = None

    def MakePrivate(self, target_epsilon, delta, total_epochs, max_grad_norm):
        self.privacy_engine = PrivacyEngine(accountant='rdp')
        self.model, self.optimizer, self.loader = self.privacy_engine.make_private_with_epsilon(
            module=self.model,
            optimizer=self.optimizer,
            data_loader=self.loader,
            target_epsilon=target_epsilon,
            target_delta=delta,
            epochs=total_epochs,
            max_grad_norm=max_grad_norm,
        )
        self.noise_multiplier = self.optimizer.noise_multiplier
        self.max_grad_norm    = max_grad_norm

    def Epsilon(self, delta):
        return None if self.privacy_engine is None else self.privacy_engine.get_epsilon(delta)

    def LocalTrain(self, global_flat: np.ndarray, epochs: int):
        SetFlatWeights(self.model, global_flat)
        self.model.train()

        total, count = 0.0, 0
        for _ in range(epochs):
            for xb, yb in self.loader:
                self.optimizer.zero_grad()
                loss = self.loss_fn(self.model(xb).squeeze(1), yb)
                loss.backward()
                self.optimizer.step()
                if len(xb) > 0:
                    total += loss.item() * len(xb)
                    count += len(xb)

        return GetFlatWeights(self.model), total / max(count, 1)


""" 1) Baseline Federated Learning """

class FedLearning:
    name = 'fl'

    def __init__(self, client_data, global_model, rounds=20, local_epochs=3,
                 batch_size=256, lr=1e-3, log=print):
        """client_data: list of (X_train, y_train, X_test, y_test) tensors, one entry per client."""
        self.global_model = global_model.to(DEVICE)
        self.rounds       = rounds
        self.local_epochs = local_epochs
        self.log          = log

        self.clients = [Client(cid, *data, global_model, batch_size, lr)
                        for cid, data in enumerate(client_data)]
        self.sizes      = [c.n for c in self.clients]
        self.X_test_all = torch.cat([c.X_test for c in self.clients])
        self.y_test_all = torch.cat([c.y_test for c in self.clients])

        self.last_updates = None
        self.last_global  = None
        self.history      = []

        self.Setup()

    def Setup(self):
        pass

    def Aggregate(self, updates):
        """Weighted FedAvg: sum_i (n_i / N) * w_i  (client sizes treated as public)."""
        total = float(sum(self.sizes))
        agg = np.sum([w * (n / total) for w, n in zip(updates, self.sizes)], axis=0)
        return agg, {}

    def RoundInfo(self):
        return {}

    def ParameterCount(self):
        return sum(p.numel() for p in self.global_model.parameters())

    def CommunicationCost(self):
        params = self.ParameterCount()
        upload = params * 4 / 2 ** 20
        return {
            'params':               params,
            'upload_per_client_mb': upload,
            'comm_per_round_mb':    upload * len(self.clients),
            'smc_reconstruct_mb':   0.0,
        }

    def Run(self):
        history = []
        for r in range(1, self.rounds + 1):
            global_flat = GetFlatWeights(self.global_model)

            t0 = time.perf_counter()
            updates, losses = [], []
            for c in self.clients:
                w, loss = c.LocalTrain(global_flat, self.local_epochs)
                updates.append(w)
                losses.append(loss)
            train_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            new_flat, agg_info = self.Aggregate(updates)
            agg_time = time.perf_counter() - t0
            SetFlatWeights(self.global_model, new_flat)

            self.last_updates = updates
            self.last_global  = global_flat

            row = {
                'round':      r,
                'train_loss': float(np.average(losses, weights=self.sizes)),
                'train_time': train_time,
                'agg_time':   agg_time,
            }
            row.update(Evaluate(self.global_model, self.X_test_all, self.y_test_all))
            for c in self.clients:
                m = Evaluate(self.global_model, c.X_test, c.y_test)
                row[f'auc_client{c.cid}'] = m['auc']
                row[f'f1_client{c.cid}']  = m['f1']
            row.update(agg_info)
            row.update(self.RoundInfo())

            history.append(row)
            self.log(f"[{self.name} round {r:02d}] loss={row['train_loss']:.4f}  auc={row['auc']:.4f}  "
                     f"f1={row['f1']:.4f}  recall={row['recall']:.4f}  agg={agg_time:.2f}s"
                     + (f"  eps_max={row['epsilon_max']:.2f}" if 'epsilon_max' in row else "")
                     + (f"  smc_diff={row['smc_max_diff']:.2e}" if 'smc_max_diff' in row else ""))
        self.history = history
        return history


""" 2) Federated Learning with local DP-SGD (Opacus) """

class DPFedLearning(FedLearning):
    name = 'dp'

    def __init__(self, *args, target_epsilon=5.0, delta=1e-5, max_grad_norm=1.0, **kwargs):
        self.target_epsilon = target_epsilon
        self.delta          = delta
        self.max_grad_norm  = max_grad_norm
        super().__init__(*args, **kwargs)

    def Setup(self):
        ModuleValidator.validate(self.global_model, strict=True)

        total_epochs = self.rounds * self.local_epochs
        for c in self.clients:
            c.MakePrivate(self.target_epsilon, self.delta, total_epochs, self.max_grad_norm)
            self.log(f"client {c.cid}: noise_multiplier={c.noise_multiplier:.3f} "
                     f"(target eps={self.target_epsilon}, delta={self.delta}, clip={self.max_grad_norm})")

    def RoundInfo(self):
        return {'epsilon_max': max(c.Epsilon(self.delta) for c in self.clients)}


""" 3) DP-SGD on every client + secure aggregation with Shamir secret sharing """

class DPSMCFedLearning(DPFedLearning):
    name = 'dpsmc'

    def __init__(self, *args, n_parties=4, threshold=3, verify=True, **kwargs):
        self.smc              = ShamirSMC(n_parties=n_parties, threshold=threshold)
        self.verify           = verify
        self.last_share_tuples = None
        super().__init__(*args, **kwargs)

    def Aggregate(self, updates):
        total  = float(sum(self.sizes))
        scaled = [w * (n / total) for w, n in zip(updates, self.sizes)]

        t0 = time.perf_counter()
        share_tuples = [self.smc.create_shares(w) for w in scaled]
        t1 = time.perf_counter()
        sum_shares, shape, _ = self.smc.aggregate_shares(share_tuples)
        t2 = time.perf_counter()
        secure = self.smc.reconstruct(sum_shares, shape, n_clients=1)
        t3 = time.perf_counter()

        self.last_share_tuples = share_tuples

        info = {
            'smc_share_s':       t1 - t0,
            'smc_sum_s':         t2 - t1,
            'smc_reconstruct_s': t3 - t2,
        }
        if self.verify:
            info['smc_max_diff'] = float(np.max(np.abs(secure - np.sum(scaled, axis=0))))
        return secure, info

    def CommunicationCost(self):
        params = self.ParameterCount()
        upload = self.smc.n * params * 8 / 2 ** 20
        return {
            'params':               params,
            'upload_per_client_mb': upload,
            'comm_per_round_mb':    upload * len(self.clients),
            'smc_reconstruct_mb':   self.smc.t * params * 8 / 2 ** 20,
        }