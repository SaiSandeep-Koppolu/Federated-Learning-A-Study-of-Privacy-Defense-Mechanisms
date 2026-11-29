import os
import time
import random
import argparse
import multiprocessing

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from DataPreprocessing import PreProcessor
from NeuralNetwork import NNModel1, NNModel2, NNModel3
from FedLearning import FedLearning, DPFedLearning, DPSMCFedLearning
from GradientInversion import FeatureSpec, GradientInversionAttack
from MembershipInference import MembershipInferenceAttack
from Profiler import ResourceMeter
from Results import LoadRuns, DoneKeys, RunKey, AppendRun, Summarise

load_dotenv()
SEED        = int(os.getenv('SEED', 42))
DATASETPATH = os.getenv('DATASETPATH', 'Dataset/bank-additional-full.csv')
RESULTSPATH = os.getenv('RESULTSPATH', 'Results')
RESULTSFILE = 'results.csv'
RUNSFILE    = 'runs.csv'

BINARY_COLUMNS = ['default', 'housing', 'loan']
NNModels = {1: NNModel1, 2: NNModel2, 3: NNModel3}
Methods  = {'fl': FedLearning, 'dp': DPFedLearning, 'dpsmc': DPSMCFedLearning}


def SetSeeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def Num(value) -> float:
    return float('nan') if value is None else float(value)


""" Data: split every client into train / test, stratified on the label """

def BuildClientData(client_frames, test_size: float):
    data = []
    for cid, df in enumerate(client_frames):
        X = df.drop(columns=['y']).values.astype(np.float32)
        y = df['y'].values.astype(np.float32)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
        data.append((X_tr, y_tr, X_te, y_te))
        print(f"client {cid}: train={len(y_tr):>6}  test={len(y_te):>5}  positive rate={y.mean():.3f}")
    return data


""" One run: utility, privacy budget, time, memory, communication """

def BuildRow(cfg, fl, history, meter, setup_s):
    last  = history[-1]
    noise = [c.noise_multiplier for c in fl.clients if c.noise_multiplier is not None]

    row = {
        'scenario':             cfg['method'],
        'model':                cfg['model'],
        'seed':                 cfg['seed'],
        'clients':              len(fl.clients),
        'rounds':               cfg['rounds'],
        'local_epochs':         cfg['local_epochs'],
        'batch_size':           cfg['batch_size'],
        'lr':                   cfg['lr'],
        'epsilon_target':       Num(cfg['epsilon']),
        'epsilon_spent':        Num(last.get('epsilon_max')),
        'delta':                Num(cfg['delta']) if cfg['method'] != 'fl' else float('nan'),
        'max_grad_norm':        Num(cfg['clip']),
        'noise_multiplier_min': min(noise) if noise else float('nan'),
        'noise_multiplier_max': max(noise) if noise else float('nan'),
        'train_loss':           last['train_loss'],
        'auc':                  last['auc'],
        'f1':                   last['f1'],
        'recall':               last['recall'],
        'precision':            last['precision'],
        'accuracy':             last['accuracy'],
    }
    for c in fl.clients:
        row[f'auc_client{c.cid}'] = last[f'auc_client{c.cid}']
        row[f'f1_client{c.cid}']  = last[f'f1_client{c.cid}']

    row['setup_s'] = setup_s
    row['train_s'] = sum(h['train_time'] for h in history)
    row['agg_s']   = sum(h['agg_time'] for h in history)
    row['run_s']   = meter.wall_s
    row['cpu_s']   = meter.cpu_s
    for key in ('smc_share_s', 'smc_sum_s', 'smc_reconstruct_s'):
        row[key] = sum(h.get(key, 0.0) for h in history)
    diffs = [h['smc_max_diff'] for h in history if 'smc_max_diff' in h]
    row['smc_max_diff'] = max(diffs) if diffs else float('nan')

    row.update(meter.Report())
    row.update(fl.CommunicationCost())
    return row


""" Worker: one run in a fresh process so time and memory belong to that run only """

def RunConfiguration(payload):
    cfg = payload['config']
    SetSeeds(cfg['seed'])

    client_data = [tuple(torch.from_numpy(a) for a in d) for d in payload['client_data']]
    model = NNModels[cfg['model']](payload['input_dim'])
    model.load_state_dict({k: torch.from_numpy(v) for k, v in payload['init_state'].items()})

    kwargs = dict(rounds=cfg['rounds'], local_epochs=cfg['local_epochs'],
                  batch_size=cfg['batch_size'], lr=cfg['lr'])
    if cfg['method'] != 'fl':
        kwargs.update(target_epsilon=cfg['epsilon'], delta=cfg['delta'], max_grad_norm=cfg['clip'])
    if cfg['method'] == 'dpsmc':
        kwargs.update(n_parties=cfg['n_parties'], threshold=cfg['threshold'], verify=True)

    print(f"\n=== NNModel{cfg['model']}  {cfg['method']}  eps={cfg['epsilon']}  clip={cfg['clip']}  seed={cfg['seed']} ===")
    meter = ResourceMeter()
    with meter:
        t0 = time.perf_counter()
        fl = Methods[cfg['method']](client_data, model, **kwargs)
        setup_s = time.perf_counter() - t0
        history = fl.Run()

    row = BuildRow(cfg, fl, history, meter, setup_s)

    if not cfg['skip_attacks']:
        t0 = time.perf_counter()
        gia = GradientInversionAttack(payload['spec'], batch=cfg['attack_batch'], trials=cfg['attack_trials'],
                                      steps=cfg['attack_steps'], lr=cfg['attack_lr'],
                                      restarts=cfg['attack_restarts'], seed=cfg['seed'])
        row.update(gia.Run(fl))
        row.update(MembershipInferenceAttack(seed=cfg['seed']).Run(fl))
        row['attack_steps']    = cfg['attack_steps']
        row['attack_restarts'] = cfg['attack_restarts']
        row['attack_s']        = time.perf_counter() - t0
    return row


def PlannedKey(args, item, seed):
    private = item['method'] != 'fl'
    attacks = not args.skip_attacks
    return RunKey({
        'model':           item['model'],
        'scenario':        item['method'],
        'epsilon_target':  item['epsilon'],
        'max_grad_norm':   item['clip'],
        'delta':           args.delta if private else None,
        'clients':         args.clients,
        'rounds':          args.rounds,
        'local_epochs':    args.local_epochs,
        'batch_size':      args.batch_size,
        'lr':              args.lr,
        'gia_batch':       args.attack_batch if attacks else None,
        'gia_trials':      args.attack_trials if attacks else None,
        'attack_steps':    args.attack_steps if attacks else None,
        'attack_restarts': args.attack_restarts if attacks else None,
        'seed':            seed,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',          type=int,   nargs='+', default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument('--repeats',         type=int,   default=5)
    parser.add_argument('--clients',         type=int,   default=4)
    parser.add_argument('--rounds',          type=int,   default=20)
    parser.add_argument('--local-epochs',    type=int,   default=3)
    parser.add_argument('--batch-size',      type=int,   default=256)
    parser.add_argument('--lr',              type=float, default=1e-3)
    parser.add_argument('--test-size',       type=float, default=0.2)
    parser.add_argument('--epsilons',        type=float, nargs='+', default=[1.0, 5.0, 10.0])
    parser.add_argument('--clips',           type=float, nargs='+', default=[0.5, 1.0, 2.0])
    parser.add_argument('--delta',           type=float, default=1e-5)
    parser.add_argument('--n-parties',       type=int,   default=4)
    parser.add_argument('--threshold',       type=int,   default=3)
    parser.add_argument('--attack-batch',    type=int,   default=1)
    parser.add_argument('--attack-trials',   type=int,   default=6)
    parser.add_argument('--attack-steps',    type=int,   default=800)
    parser.add_argument('--attack-restarts', type=int,   default=2)
    parser.add_argument('--attack-lr',       type=float, default=0.05)
    parser.add_argument('--skip-attacks',    action='store_true')
    args = parser.parse_args()

    SetSeeds(SEED)

    """ Data """
    Pre = PreProcessor(pd.read_csv(DATASETPATH, sep=';'))
    Pre.ProcessData()
    Pre.ScaleData()
    client_frames = Pre.CreateClients(Pre.Data, n_clients=args.clients)
    names         = [c for c in client_frames[0].columns if c != 'y']
    input_dim     = len(names)

    client_data = BuildClientData(client_frames, args.test_size)
    X_ref = np.concatenate([d[0] for d in client_data])
    y_ref = np.concatenate([d[1] for d in client_data])
    spec  = FeatureSpec.Build(names, Pre.OneHotGroups, BINARY_COLUMNS, X_ref, y_ref)

    for m in args.models:
        print(f"input_dim={input_dim}  NNModel{m}: "
              f"{sum(p.numel() for p in NNModels[m](input_dim).parameters()):,} parameters")

    """ Experiment grid per model: baseline, then DP over (clip, epsilon), then DP + SMC over the same grid """
    grid = []
    for m in args.models:
        grid.append(dict(model=m, method='fl', epsilon=None, clip=None))
        for method in ('dp', 'dpsmc'):
            for clip in args.clips:
                for eps in args.epsilons:
                    grid.append(dict(model=m, method=method, epsilon=eps, clip=clip))

    common = dict(
        rounds=args.rounds, local_epochs=args.local_epochs,
        batch_size=args.batch_size, lr=args.lr, delta=args.delta,
        n_parties=args.n_parties, threshold=args.threshold,
        attack_batch=args.attack_batch, attack_trials=args.attack_trials, attack_steps=args.attack_steps,
        attack_restarts=args.attack_restarts, attack_lr=args.attack_lr, skip_attacks=args.skip_attacks,
    )

    os.makedirs(RESULTSPATH, exist_ok=True)
    runs_path    = os.path.join(RESULTSPATH, RUNSFILE)
    results_path = os.path.join(RESULTSPATH, RESULTSFILE)
    runs         = LoadRuns(runs_path)
    done         = DoneKeys(runs)
    ctx          = multiprocessing.get_context('spawn')

    total = len(grid) * args.repeats
    count = 0
    print(f"{len(grid)} configurations x {args.repeats} repeats = {total} runs")

    for item in grid:
        for repeat in range(args.repeats):
            seed  = SEED + repeat
            count += 1
            if PlannedKey(args, item, seed) in done:
                print(f"[{count}/{total}] already stored, skipped")
                continue

            SetSeeds(seed)
            init_model = NNModels[item['model']](input_dim)
            payload = {
                'config':      {**common, **item, 'seed': seed},
                'client_data': client_data,
                'input_dim':   input_dim,
                'init_state':  {k: v.cpu().numpy() for k, v in init_model.state_dict().items()},
                'spec':        spec,
            }
            with ctx.Pool(1) as pool:
                row = pool.apply(RunConfiguration, (payload,))

            runs = AppendRun(runs, row)
            done.add(RunKey(row))
            runs.to_csv(runs_path, index=False)
            Summarise(runs).to_csv(results_path, index=False)
            print(f"[{count}/{total}] stored in {runs_path}, averages in {results_path}")

    table = pd.read_csv(results_path)
    show  = [c for c in ('model', 'scenario', 'epsilon_target', 'max_grad_norm', 'repeats', 'auc', 'f1',
                         'run_s', 'peak_rss_mb', 'comm_per_round_mb', 'gia_nmse', 'gia_cat_acc',
                         'mia_global_auc', 'mia_client_auc', 'mia_shares_auc') if c in table.columns]
    print(table[show].round(4).to_string(index=False))


if __name__ == '__main__':
    main()