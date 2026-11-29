import os
import numpy as np
import pandas as pd

KEY = [
    'model', 'scenario', 'epsilon_target', 'max_grad_norm', 'delta', 'clients',
    'rounds', 'local_epochs', 'batch_size', 'lr',
    'gia_batch', 'gia_trials', 'attack_steps', 'attack_restarts',
]
CONTEXT = ['model', 'rounds', 'local_epochs', 'batch_size', 'lr', 'clients']
STD_COLUMNS = [
    'epsilon_spent', 'auc', 'f1', 'recall', 'run_s', 'peak_rss_mb',
    'gia_nmse', 'gia_cat_acc', 'gia_shares_nmse', 'mia_global_auc', 'mia_client_auc', 'mia_shares_auc',
]
LEAD     = ['model', 'scenario', 'epsilon_target', 'max_grad_norm', 'epsilon_spent', 'repeats']
ORDER    = {'fl': 0, 'dp': 1, 'dpsmc': 2}
RATIOS   = [
    'run_ratio_vs_fl', 'train_ratio_vs_fl', 'agg_ratio_vs_fl', 'rss_ratio_vs_fl', 'comm_ratio_vs_fl',
    'run_ratio_vs_dp', 'agg_ratio_vs_dp', 'rss_ratio_vs_dp',
]


def Norm(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value
    value = float(value)
    return None if np.isnan(value) else round(value, 9)


def RunKey(record):
    return tuple(Norm(record.get(c)) for c in KEY) + (Norm(record.get('seed')),)


def LoadRuns(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def DoneKeys(runs):
    return {RunKey(row) for _, row in runs.iterrows()}


def AppendRun(runs, row):
    new = pd.DataFrame([row])
    return new if runs.empty else pd.concat([runs, new], ignore_index=True)


""" Ratios of the averaged columns: against the baseline and, for DP + SMC, against DP with the same epsilon and clipping """

def AddRatios(table):
    for name in RATIOS:
        table[name] = np.nan

    def Find(row, scenario, private):
        mask = table['scenario'] == scenario
        for c in CONTEXT:
            mask &= table[c] == row[c]
        if private:
            mask &= table['epsilon_target'] == row['epsilon_target']
            mask &= table['max_grad_norm'] == row['max_grad_norm']
        sub = table[mask]
        return None if sub.empty else sub.iloc[0]

    for i, row in table.iterrows():
        base = Find(row, 'fl', False)
        if base is not None:
            table.loc[i, 'run_ratio_vs_fl']   = row['run_s'] / base['run_s']
            table.loc[i, 'train_ratio_vs_fl'] = row['train_s'] / base['train_s']
            table.loc[i, 'agg_ratio_vs_fl']   = row['agg_s'] / max(base['agg_s'], 1e-9)
            table.loc[i, 'rss_ratio_vs_fl']   = row['peak_rss_mb'] / base['peak_rss_mb']
            table.loc[i, 'comm_ratio_vs_fl']  = row['comm_per_round_mb'] / base['comm_per_round_mb']
        if row['scenario'] == 'dpsmc':
            dp = Find(row, 'dp', True)
            if dp is not None:
                table.loc[i, 'run_ratio_vs_dp'] = row['run_s'] / dp['run_s']
                table.loc[i, 'agg_ratio_vs_dp'] = row['agg_s'] / max(dp['agg_s'], 1e-9)
                table.loc[i, 'rss_ratio_vs_dp'] = row['peak_rss_mb'] / dp['peak_rss_mb']
    return table


""" One row per configuration: the mean over every stored repeat, plus the spread of the key metrics """

def Summarise(runs):
    runs = runs.copy()
    for c in KEY:
        if c not in runs.columns:
            runs[c] = np.nan

    skip    = set(KEY) | {'seed'}
    numeric = [c for c in runs.columns if c not in skip and pd.api.types.is_numeric_dtype(runs[c])]
    text    = [c for c in runs.columns if c not in skip and c not in numeric]

    grouped = runs.groupby(KEY, dropna=False)
    parts   = [grouped.size().rename('repeats'), grouped[numeric].mean()]
    if text:
        parts.append(grouped[text].first())
    table = pd.concat(parts, axis=1)
    for c in STD_COLUMNS:
        if c in numeric:
            table[f'{c}_std'] = grouped[c].std()
    table = table.reset_index()
    table = AddRatios(table)

    table['_order'] = table['scenario'].map(ORDER)
    table = table.sort_values(['model', '_order', 'epsilon_target', 'max_grad_norm'],
                              na_position='first').drop(columns='_order')
    lead = [c for c in LEAD if c in table.columns]
    return table[lead + [c for c in table.columns if c not in lead]].reset_index(drop=True)