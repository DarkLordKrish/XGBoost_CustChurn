import pandas as pd
import numpy as np
import time

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(0, inplace=True)
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

maps = {}
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
for col in df.columns:
    if df[col].dtype == "object":
        unique_vals = df[col].unique()
        mapping = {val: i for i, val in enumerate(unique_vals)}
        df[col] = df[col].map(mapping)
        maps[col] = mapping

indices = np.arange(len(df))
np.random.seed(42)
np.random.shuffle(indices)
split_x = int(len(df) * 0.8)

train_df = df.iloc[indices[:split_x]]
test_df = df.iloc[indices[split_x:]]

x_train = train_df.drop('Churn', axis=1)
y_train = train_df['Churn']
x_test = test_df.drop('Churn', axis=1)
y_test = test_df['Churn']


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def getbestsplit(x, residual):
    m, n = x.shape
    best_cost = float('inf')
    best_split = None

    for i in range(n):
        feature_values = x[:, i]
        sorted_idx = np.argsort(feature_values)
        sorted_x = feature_values[sorted_idx]
        sorted_res = residual[sorted_idx]

        n_left = np.arange(1, m)

        sum_r_left = np.cumsum(sorted_res)[:-1]
        sum_r2_left = np.cumsum(sorted_res ** 2)[:-1]

        sum_r_right = np.sum(sorted_res) - sum_r_left
        sum_r2_right = np.sum(sorted_res ** 2) - sum_r2_left

        cost_left = sum_r2_left - (sum_r_left ** 2 / n_left)
        cost_right = sum_r2_right - (sum_r_right ** 2 / (m - n_left))

        total_costs = cost_left + cost_right
        min_idx = np.argmin(total_costs)
        min_cost = total_costs[min_idx]

        if sorted_x[min_idx] == sorted_x[min_idx + 1]:
            continue

        if min_cost < best_cost:
            best_cost = min_cost
            threshold = sorted_x[min_idx]
            best_split = {
                'feature_index': i,
                'threshold': threshold,
                'left_indices': x[:, i] <= threshold,
                'right_indices': x[:, i] > threshold
            }

    return best_split


def build_tree_rec(x, residuals, depth, max_depth):
    if depth >= max_depth or len(residuals) < 5:
        return {'is_leaf': True, 'prediction': np.mean(residuals)}

    split = getbestsplit(x, residuals)

    if split is None:
        return {'is_leaf': True, 'prediction': np.mean(residuals)}

    lnode = build_tree_rec(x[split['left_indices']], residuals[split['left_indices']], depth + 1, max_depth)
    rnode = build_tree_rec(x[split['right_indices']], residuals[split['right_indices']], depth + 1, max_depth)

    return {
        'is_leaf': False,
        'feature_index': split['feature_index'],
        'threshold': split['threshold'],
        'left': lnode,
        'right': rnode
    }


def predrow(row, node):
    if node['is_leaf']:
        return node['prediction']
    if row[node['feature_index']] <= node['threshold']:
        return predrow(row, node['left'])
    else:
        return predrow(row, node['right'])


def train_grad_boost(x, y, n_trees=5, learning_rate=0.1, max_depth=3):
    trees = []
    current_odds = np.zeros(len(y))
    count_0 = np.sum(y == 0)
    count_1 = np.sum(y == 1)
    class_weight = count_0 / count_1
    print(f"Starting training on {len(y)} rows...")
    print(f"Training with Class Weight: {class_weight:.2f}")

    for i in range(n_trees):
        probs = sigmoid(current_odds)
        residuals = y - probs
        residuals[y == 1] *= class_weight
        tree = build_tree_rec(x, residuals, depth=0, max_depth=max_depth)
        trees.append(tree)
        update_preds = np.array([predrow(row, tree) for row in x])
        current_odds += learning_rate * update_preds
        avg_error = np.mean(np.abs(residuals))
        print(f"Tree {i + 1}: MSR = {avg_error:.4f}")

    return trees


def pred_grad_boost(x, trees, learning_rate=0.1):
    log_odds = np.zeros(len(x))
    for tree in trees:
        tree_preds = np.array([predrow(row, tree) for row in x])
        log_odds += learning_rate * tree_preds
    return sigmoid(log_odds)


x_train_np = x_train.values
y_train_np = y_train.values
x_test_np = x_test.values
y_test_np = y_test.values

start_time = time.time()
model_trees = train_grad_boost(x_train_np, y_train_np, n_trees=10, learning_rate=0.1, max_depth=3)
print(f"Training time: {time.time() - start_time:.2f}s")

probs = pred_grad_boost(x_test_np, model_trees)
preds = [1 if p > 0.51 else 0 for p in probs]

accuracy = np.mean(preds == y_test_np)
print(f"Accuracy: {accuracy * 100:.2f}%")

tp = np.sum((np.array(preds) == 1) & (y_test_np == 1))
fn = np.sum((np.array(preds) == 0) & (y_test_np == 1))
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
print(f"Recall: {recall * 100:.2f}%")