import pandas as pd
import scipy.sparse as sparse

df = pd.read_csv('events.csv')
df = df[df['event'] == 'view']
df = df[['visitorid', 'itemid']].dropna()

user_counts = df['visitorid'].value_counts()
item_counts = df['itemid'].value_counts()

df = df[df['visitorid'].isin(user_counts[user_counts >= 5].index)]
df = df[df['itemid'].isin(item_counts[item_counts >= 5].index)]

df['user_id'] = df['visitorid'].astype("category").cat.codes
df['item_id'] = df['itemid'].astype("category").cat.codes

interactions = df.groupby(['user_id', 'item_id']).size().reset_index(name='count')

sparse_item_user = sparse.csr_matrix(
    (interactions['count'].astype(float), (interactions['item_id'], interactions['user_id']))
)
sparse_user_item = sparse.csr_matrix(
    (interactions['count'].astype(float), (interactions['user_id'], interactions['item_id']))
)

sparse.save_npz('item_user.npz', sparse_item_user)
sparse.save_npz('user_item.npz', sparse_user_item)
interactions.to_csv('interactions.csv', index=False)