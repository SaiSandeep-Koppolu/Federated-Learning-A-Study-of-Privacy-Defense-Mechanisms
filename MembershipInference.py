import copy
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from FedLearning import DEVICE, SetFlatWeights


""" Loss-based membership inference with class-calibrated scores (attacker knows the true label and holds reference non-members) """

class MembershipInferenceAttack:

    def __init__(self, seed=0, calibration_fraction=0.5):
        self.seed                 = seed
        self.calibration_fraction = calibration_fraction

    def _Losses(self, model, X, y):
        model.eval()
        with torch.no_grad():
            z    = model(torch.from_numpy(X).to(DEVICE)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(z, torch.from_numpy(y).to(DEVICE), reduction='none')
        return np.nan_to_num(loss.cpu().numpy().astype(np.float64), nan=1e30, posinf=1e30, neginf=0.0)

    def Attack(self, model, X_in, y_in, X_out, y_out):
        rng = np.random.RandomState(self.seed)
        m   = min(len(X_in), len(X_out))
        i_in  = rng.choice(len(X_in), m, replace=False)
        i_out = rng.choice(len(X_out), m, replace=False)

        loss_in,  lab_in  = self._Losses(model, X_in[i_in], y_in[i_in]),   y_in[i_in].astype(int)
        loss_out, lab_out = self._Losses(model, X_out[i_out], y_out[i_out]), y_out[i_out].astype(int)

        cut    = int(m * self.calibration_fraction)
        p_in   = rng.permutation(m)
        p_out  = rng.permutation(m)
        cal_in, ev_in   = p_in[:cut],  p_in[cut:]
        cal_out, ev_out = p_out[:cut], p_out[cut:]

        mu, sd = {}, {}
        for k in (0, 1):
            ref = loss_out[cal_out][lab_out[cal_out] == k]
            if len(ref) > 1 and ref.std() > 1e-12:
                mu[k], sd[k] = ref.mean(), ref.std()
            else:
                mu[k], sd[k] = loss_out[cal_out].mean(), 1.0

        def Score(loss, lab):
            mean = np.where(lab == 1, mu[1], mu[0])
            std  = np.where(lab == 1, sd[1], sd[0])
            return -(loss - mean) / std

        s_cal = np.concatenate([Score(loss_in[cal_in], lab_in[cal_in]), Score(loss_out[cal_out], lab_out[cal_out])])
        m_cal = np.concatenate([np.ones(len(cal_in)), np.zeros(len(cal_out))])
        fpr, tpr, thr = roc_curve(m_cal, s_cal)
        threshold = thr[int(np.argmax(tpr - fpr))]

        s_ev = np.concatenate([Score(loss_in[ev_in], lab_in[ev_in]), Score(loss_out[ev_out], lab_out[ev_out])])
        m_ev = np.concatenate([np.ones(len(ev_in)), np.zeros(len(ev_out))])
        pred = s_ev >= threshold

        tpr_e = float(pred[m_ev == 1].mean())
        fpr_e = float(pred[m_ev == 0].mean())
        fpr_c, tpr_c, _ = roc_curve(m_ev, s_ev)

        return {
            'auc':     float(roc_auc_score(m_ev, s_ev)),
            'acc':     (tpr_e + (1.0 - fpr_e)) / 2.0,
            'adv':     tpr_e - fpr_e,
            'tpr_1fpr': float(np.interp(0.01, fpr_c, tpr_c)),
            'n_eval':  int(len(m_ev)),
        }

    def _Mean(self, records, prefix):
        return {f'{prefix}_{k}': float(np.mean([r[k] for r in records])) for k in records[0]}

    def _Local(self, fl, i):
        model = copy.deepcopy(fl.global_model).to(DEVICE)
        SetFlatWeights(model, fl.last_updates[i])
        return model

    def _FromShares(self, fl, i):
        shares, shape = fl.last_share_tuples[i]
        garbage = fl.smc.adversarial_reconstruct(shares, shape, list(range(fl.smc.t - 1)))
        model = copy.deepcopy(fl.global_model).to(DEVICE)
        SetFlatWeights(model, garbage)
        return model

    def Run(self, fl):
        clients = fl.clients
        arrays  = lambda t: t.cpu().numpy()
        X_in    = arrays(torch.cat([c.X_train for c in clients]))
        y_in    = arrays(torch.cat([c.y_train for c in clients]))
        X_out   = arrays(torch.cat([c.X_test for c in clients]))
        y_out   = arrays(torch.cat([c.y_test for c in clients]))

        out = {}
        out.update({f'mia_global_{k}': v for k, v in self.Attack(fl.global_model, X_in, y_in, X_out, y_out).items()})

        records = []
        for i, c in enumerate(clients):
            model = self._FromShares(fl, i) if fl.name == 'dpsmc' else self._Local(fl, i)
            r = self.Attack(model, arrays(c.X_train), arrays(c.y_train), arrays(c.X_test), arrays(c.y_test))
            records.append(r)

        prefix = 'mia_shares' if fl.name == 'dpsmc' else 'mia_client'
        out.update(self._Mean(records, prefix))
        for i, r in enumerate(records):
            out[f'{prefix}_auc_client{i}'] = r['auc']
        return out