import copy
import time
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from scipy.optimize import linear_sum_assignment

from FedLearning import DEVICE


""" Schema of the tabular record: which columns are numeric, binary or one-hot, plus public population statistics """

@dataclass
class FeatureSpec:
    names:           list
    groups:          list
    binary:          list
    numeric:         list
    mean:            np.ndarray
    scale:           np.ndarray
    group_majority:  np.ndarray
    binary_majority: np.ndarray
    label_majority:  float

    @classmethod
    def Build(cls, names, onehot_groups, binary_cols, reference_X, reference_y):
        index   = {n: i for i, n in enumerate(names)}
        groups  = [[index[c] for c in cols] for cols in onehot_groups.values()]
        binary  = [index[c] for c in binary_cols]
        used    = set(i for g in groups for i in g) | set(binary)
        numeric = [i for i in range(len(names)) if i not in used]

        ref   = np.asarray(reference_X, dtype=np.float64)
        scale = ref.std(axis=0)
        scale[scale < 1e-8] = 1.0

        return cls(
            names=list(names),
            groups=groups,
            binary=binary,
            numeric=numeric,
            mean=ref.mean(axis=0),
            scale=scale,
            group_majority=np.array([int(np.argmax(ref[:, g].mean(axis=0))) for g in groups]),
            binary_majority=np.array([int(ref[:, i].mean() >= 0.5) for i in binary]),
            label_majority=float(np.asarray(reference_y).mean() >= 0.5),
        )


""" Loss and gradient helpers (same weighted BCE that the clients train with) """

def BCELoss(z, y, pos_weight):
    return pos_weight * y * F.softplus(-z) + (1.0 - y) * F.softplus(z)


def FlatGrad(grads):
    return torch.cat([g.flatten() for g in grads])


def PerSampleGradients(model, X, y, pos_weight):
    params = list(model.parameters())
    rows = []
    for b in range(X.shape[0]):
        z    = model(X[b:b + 1]).squeeze(1)
        loss = BCELoss(z, y[b:b + 1], pos_weight[b:b + 1]).sum()
        rows.append(FlatGrad(torch.autograd.grad(loss, params)))
    return torch.stack(rows)


""" What leaves a client for one batch: the plain mean gradient, or the DP-SGD step of Opacus (clip per sample, add Gaussian noise to the sum) """

def ClientMessage(model, X, y, pos_weight, dp, clip=None, noise_multiplier=None):
    grads = PerSampleGradients(model, X, y, pos_weight)
    if not dp:
        return grads.mean(dim=0)
    norms = grads.norm(dim=1, keepdim=True)
    grads = grads * torch.clamp(clip / (norms + 1e-12), max=1.0)
    noise = noise_multiplier * clip * torch.randn(grads.shape[1], device=grads.device)
    return (grads.sum(dim=0) + noise) / X.shape[0]


""" Gradient matching: optimise dummy records and soft labels until their gradient points the same way as the intercepted one """

def InvertGradient(model, target, pos_weights, sample_weights, spec, steps, lr, restarts, label_hint):
    params    = list(model.parameters())
    batch     = sample_weights.shape[0]
    dim       = len(spec.names)
    clamp_idx = torch.tensor(sum(spec.groups, []) + spec.binary, dtype=torch.long, device=DEVICE)
    best      = None

    for _ in range(restarts):
        x = torch.randn(batch, dim, device=DEVICE, requires_grad=True)
        start = 0.0 if label_hint is None else (4.0 if label_hint else -4.0)
        lab = torch.full((batch,), start, device=DEVICE, requires_grad=True)

        optimizer = torch.optim.Adam([x, lab], lr=lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[max(1, int(steps * 0.5)), max(2, int(steps * 0.8))], gamma=0.3)

        objective = None
        for _ in range(steps):
            optimizer.zero_grad()
            z     = model(x).squeeze(1)
            loss  = (BCELoss(z, torch.sigmoid(lab), pos_weights) * sample_weights).sum()
            grads = torch.autograd.grad(loss, params, create_graph=True)
            objective = 1.0 - F.cosine_similarity(FlatGrad(grads), target, dim=0, eps=1e-12)
            objective.backward(inputs=[x, lab])
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                x[:, clamp_idx] = x[:, clamp_idx].clamp(0.0, 1.0)

        value = objective.item()
        if best is None or value < best[0]:
            best = (value, x.detach().clone(), torch.sigmoid(lab).detach().clone())
    return best


""" Scoring of a reconstruction against the true records """

def DecodeRows(spec, X):
    numeric = X[:, spec.numeric]
    groups  = np.stack([X[:, g].argmax(axis=1) for g in spec.groups], axis=1)
    binary  = (X[:, spec.binary] >= 0.5).astype(int)
    return numeric, groups, binary


def ScoreReconstruction(spec, rec_x, rec_p, true_x, true_y):
    rn, rg, rb = DecodeRows(spec, rec_x)
    tn, tg, tb = DecodeRows(spec, true_x)
    scale = spec.scale[spec.numeric]
    n     = len(rec_x)

    cost = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            numeric_err = (((rn[i] - tn[j]) / scale) ** 2).mean()
            cat_err     = np.concatenate([rg[i] != tg[j], rb[i] != tb[j]]).mean()
            cost[i, j]  = numeric_err + cat_err
    rows, cols = linear_sum_assignment(cost)

    nmse, cat_acc, label_acc = [], [], []
    for i, j in zip(rows, cols):
        nmse.append((((rn[i] - tn[j]) / scale) ** 2).mean())
        cat_acc.append(1.0 - np.concatenate([rg[i] != tg[j], rb[i] != tb[j]]).mean())
        label_acc.append(float((rec_p[i] >= 0.5) == (true_y[j] >= 0.5)))
    return {'nmse': float(np.mean(nmse)), 'cat_acc': float(np.mean(cat_acc)), 'label_acc': float(np.mean(label_acc))}


def PriorScore(spec, true_x, true_y):
    tn, tg, tb = DecodeRows(spec, true_x)
    scale = spec.scale[spec.numeric]
    nmse  = (((spec.mean[spec.numeric] - tn) / scale) ** 2).mean()
    cat   = np.concatenate([tg == spec.group_majority, tb == spec.binary_majority], axis=1).mean()
    label = (true_y >= 0.5).astype(float)
    return {
        'nmse':      float(nmse),
        'cat_acc':   float(cat),
        'label_acc': float((label == spec.label_majority).mean()),
    }


""" Attack driver: builds the message the interceptor sees in each scenario and inverts it """

class GradientInversionAttack:

    def __init__(self, spec, batch=1, trials=6, steps=800, lr=0.05, restarts=2, seed=0):
        self.spec     = spec
        self.batch    = batch
        self.trials   = trials
        self.steps    = steps
        self.lr       = lr
        self.restarts = restarts
        self.seed     = seed

    def _Batch(self, client, rng):
        idx = rng.choice(client.n, min(self.batch, client.n), replace=False)
        idx = torch.from_numpy(idx).to(DEVICE)
        return client.X_train[idx], client.y_train[idx]

    def _Message(self, model, client, x, y, dp):
        pw = client.loss_fn.pos_weight.expand(len(x))
        return ClientMessage(model, x, y, pw, dp, client.max_grad_norm, client.noise_multiplier)

    def _Invert(self, model, target, pos_weights, sample_weights, hint):
        _, x_rec, p_rec = InvertGradient(
            model, target, pos_weights, sample_weights, self.spec, self.steps, self.lr, self.restarts, hint)
        return x_rec.cpu().numpy(), p_rec.cpu().numpy()

    def _Mean(self, records, prefix):
        return {f'{prefix}_{k}': float(np.mean([r[k] for r in records])) for k in records[0]}

    def Run(self, fl):
        start   = time.perf_counter()
        model   = copy.deepcopy(fl.global_model).to(DEVICE)
        rng     = np.random.RandomState(self.seed)
        clients = fl.clients
        total   = float(sum(fl.sizes))
        weights = [c.n / total for c in clients]

        main, prior, shares_rec, shares_prior = [], [], [], []

        for trial in range(self.trials):
            batches = [self._Batch(c, rng) for c in clients]
            cid     = trial % len(clients)

            if fl.name in ('fl', 'dp'):
                c    = clients[cid]
                x, y = batches[cid]
                msg  = self._Message(model, c, x, y, fl.name == 'dp')
                pw   = c.loss_fn.pos_weight.expand(len(x))
                sw   = torch.full((len(x),), 1.0 / len(x), device=DEVICE)
                hint = bool(msg[-1].item() < 0) if len(x) == 1 else None
                x_rec, p_rec = self._Invert(model, msg, pw, sw, hint)
                main.append(ScoreReconstruction(self.spec, x_rec, p_rec, x.cpu().numpy(), y.cpu().numpy()))
                prior.append(PriorScore(self.spec, x.cpu().numpy(), y.cpu().numpy()))
                continue

            msgs    = [self._Message(model, c, x, y, True) for c, (x, y) in zip(clients, batches)]
            agg     = sum(w * m for w, m in zip(weights, msgs))
            union_x = torch.cat([b[0] for b in batches])
            union_y = torch.cat([b[1] for b in batches])
            pw      = torch.cat([c.loss_fn.pos_weight.expand(len(b[0])) for c, b in zip(clients, batches)])
            sw      = torch.cat([torch.full((len(b[0]),), w / len(b[0]), device=DEVICE)
                                 for w, b in zip(weights, batches)])
            x_rec, p_rec = self._Invert(model, agg, pw, sw, None)
            main.append(ScoreReconstruction(self.spec, x_rec, p_rec, union_x.cpu().numpy(), union_y.cpu().numpy()))
            prior.append(PriorScore(self.spec, union_x.cpu().numpy(), union_y.cpu().numpy()))

            c    = clients[cid]
            x, y = batches[cid]
            scaled = (weights[cid] * msgs[cid]).detach().cpu().numpy().astype(np.float64)
            shares, shape = fl.smc.create_shares(scaled)
            garbage = fl.smc.adversarial_reconstruct(shares, shape, list(range(fl.smc.t - 1)))
            target  = torch.from_numpy(garbage).float().to(DEVICE)
            pw      = c.loss_fn.pos_weight.expand(len(x))
            sw      = torch.full((len(x),), 1.0 / len(x), device=DEVICE)
            x_rec, p_rec = self._Invert(model, target, pw, sw, None)
            shares_rec.append(ScoreReconstruction(self.spec, x_rec, p_rec, x.cpu().numpy(), y.cpu().numpy()))
            shares_prior.append(PriorScore(self.spec, x.cpu().numpy(), y.cpu().numpy()))

        out = {
            'gia_view':   'aggregate' if fl.name == 'dpsmc' else 'client_update',
            'gia_batch':  self.batch,
            'gia_trials': self.trials,
        }
        out.update(self._Mean(main, 'gia'))
        out.update(self._Mean(prior, 'gia_prior'))
        if shares_rec:
            out.update(self._Mean(shares_rec, 'gia_shares'))
            out.update(self._Mean(shares_prior, 'gia_shares_prior'))
        out['gia_time_s'] = time.perf_counter() - start
        return out