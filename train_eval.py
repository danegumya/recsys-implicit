import pandas as pd
import scipy.sparse as sparse
import implicit
from implicit.evaluation import train_test_split, precision_at_k, mean_average_precision_at_k
import numpy as np

user_item = sparse.load_npz('user_item.npz')

train, test = train_test_split(user_item, train_percentage=0.8, random_state=42)

alpha_val = 15
train_conf = (train * alpha_val).astype('double')

model = implicit.als.AlternatingLeastSquares(factors=64, regularization=0.1, iterations=20, random_state=42)
model.fit(train_conf)

p_at_k = precision_at_k(model, train_user_items=train, test_user_items=test, K=10)
map_at_k = mean_average_precision_at_k(model, train_user_items=train, test_user_items=test, K=10)

metrics = pd.DataFrame({
    'Metric': ['Precision@10', 'MAP@10'],
    'Value': [p_at_k, map_at_k]
})
metrics.to_csv('metrics.csv', index=False)

import pickle
with open('als_model.pkl', 'wb') as f:
    pickle.dump(model, f)