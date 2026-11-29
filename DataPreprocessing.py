import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler

load_dotenv()
SEED = int(os.getenv('SEED', 42))

class PreProcessor:

    def __init__(self, Data):
        self.Data = Data
        self.OneHotGroups = {}

    def ProcessData(self):
        """
        Handles Data Preprocessing:
        1. Replace Unknown Values as NaN
        2. Discard Duration Column - This attribute highly affects the output target ['duration','contact','poutcome']
        3. Convert Yes / No Labels, Features to Binary or {0,1}
        4. Ordinal Encoding : ['education', 'month', 'day of week']
        5. One-Hot : ['job', 'marital', 'contact', 'poutcome'] (NaN kept across the whole group)
        6. NaN values are handled afterwards in ImputeData - MICE
        """

        """ Replace Unknown Values to NaN """ # 1
        self.Data = self.Data.replace('unknown', np.nan).copy()

        self.Data.drop(columns=['duration'], inplace=True) # 2

        BinaryLabels = ['default', 'housing', 'loan'] # 3
        for col in BinaryLabels:
            if col in self.Data.columns:
                self.Data[col] = self.Data[col].map({'yes': 1, 'no': 0})

        self.Data['y'] = self.Data['y'].map({'yes': 1, 'no': 0})

        Education_map = { # 4
            'illiterate': 0,
            'basic.4y': 1,
            'basic.6y': 2,
            'basic.9y': 3,
            'high.school': 4,
            'professional.course': 5,
            'university.degree': 6
        }
        self.Data['education'] = self.Data['education'].map(Education_map)

        Months_map = {
            'jan': 0,
            'feb': 1,
            'mar': 2,
            'apr': 3,
            'may': 4,
            'jun': 5,
            'jul': 6,
            'aug': 7,
            'sep': 8,
            'oct': 9,
            'nov': 10,
            'dec': 11
        }
        self.Data['month'] = self.Data['month'].map(Months_map)

        Day_map = {'mon': 0, 'tue': 1, 'wed': 2, 'thu': 3, 'fri': 4}
        self.Data['day_of_week'] = self.Data['day_of_week'].map(Day_map)

        self.Data['pdays'] = self.Data['pdays'].replace(999, -1)

        """ One-Hot Ecoding """ # 5
        HotEncodingCols = ['job', 'marital', 'contact', 'poutcome']
        self.OneHotGroups = {}
        for col in HotEncodingCols:
            Dummies = pd.get_dummies(self.Data[col], prefix=col, dtype=float)
            Dummies.loc[self.Data[col].isna(), :] = np.nan
            self.OneHotGroups[col] = list(Dummies.columns)
            self.Data = pd.concat([self.Data.drop(columns=col), Dummies], axis=1)

        TargetCol = self.Data.pop('y')
        col_names = self.Data.columns

        mice_imputer = IterativeImputer(max_iter=10, random_state=SEED)
        self.Data = pd.DataFrame(mice_imputer.fit_transform(self.Data), columns=col_names)
        for col in ['default', 'housing', 'loan']:
            self.Data[col] = self.Data[col].round().clip(0, 1).astype(int)
        self.Data['education'] = self.Data['education'].round().clip(0, 6).astype(int)

        for group in self.OneHotGroups.values():
            X = self.Data[group].values.argmax(axis=1)
            self.Data[group] = np.eye(len(group), dtype=int)[X]

        self.Data['y'] = TargetCol.values

        return self.Data

    def ScaleData(self):

        num_cols = [
            'age',
            'campaign',
            'pdays',
            'previous',
            'emp.var.rate',
            'cons.price.idx',
            'cons.conf.idx',
            'euribor3m',
            'nr.employed' #remove or Include
        ]

        scaler = StandardScaler()
        self.Data[num_cols] = scaler.fit_transform(self.Data[num_cols])

        # self.Data[num_cols] = MinMaxScaler().fit_transform(self.Data[num_cols])

        return self.Data

    def CreateClients(self, Data, n_clients=3):
        """
        Non-IID split by contact month: the 12 months are partitioned into
        n_clients contiguous groups, so each simulated bank branch sees a
        different slice of the campaign calendar 
        n_clients = 3 -> [jan-apr], [may-aug], [sep-dec].
        n_clients = 4 reproduces the original quarter-based split.
        """
        month_groups = [list(g) for g in np.array_split(list(range(12)), n_clients)]
        return [Data[Data['month'].isin(group)].copy() for group in month_groups]