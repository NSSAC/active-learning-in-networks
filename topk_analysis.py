from utils import read_offshore
import pandas as pd
import sys
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.utils import resample

# Read data
node_files, relationships = read_offshore('.cache')

addresses = node_files.get('addresses', pd.DataFrame())
entities = node_files.get('entities', pd.DataFrame())
intermediaries = node_files.get('intermediaries', pd.DataFrame())
officers = node_files.get('officers', pd.DataFrame())
others = node_files.get('others', pd.DataFrame())

# Load centrality data
centrality_file_path = 'centralities.csv'
try:
    centrality_df = pd.read_csv(centrality_file_path, index_col=0)
    print(f"Centrality data loaded successfully from '{centrality_file_path}'.")
except FileNotFoundError:
    print(f"Error: The file '{centrality_file_path}' was not found.")
    sys.exit(1)
except pd.errors.EmptyDataError:
    print(f"Error: The file '{centrality_file_path}' is empty.")
    sys.exit(1)
except Exception as e:
    print(f"An unexpected error occurred while loading '{centrality_file_path}': {e}")
    sys.exit(1)

# Extract top-K nodes based on eigenvector centrality
K = 100
centrality_df['eigenvector_centrality'] = pd.to_numeric(
    centrality_df['eigenvector_centrality'], errors='coerce'
)
centrality_df = centrality_df.dropna(subset=['eigenvector_centrality'])

topk_nodes = centrality_df.nlargest(K, 'eigenvector_centrality')
vertices = topk_nodes['vertex'].astype(str).str.strip().tolist()

print(f"\nTop-{K} nodes based on eigenvector centrality:")
print(topk_nodes[['vertex', 'eigenvector_centrality']])

# Consolidate all datasets into a single dataframe
all_data = []
for node_type, df in node_files.items():
    if not df.empty:
        df['node_type'] = node_type
        all_data.append(df)

if not all_data:
    print("\nNo data found in any node type files.")
    sys.exit(1)

full_dataset = pd.concat(all_data, ignore_index=True)
print(f"\nFull dataset loaded with {full_dataset.shape[0]} rows.")

# Drop columns with more than 50% NaN values
threshold = 0.5  # Set threshold for missing values
columns_to_drop = full_dataset.columns[full_dataset.isna().mean() > threshold]
print(f"Columns with more than 50% missing values that will be dropped:\n{columns_to_drop.tolist()}")

full_dataset = full_dataset.drop(columns=columns_to_drop)
print(f"Dataset shape after dropping columns with >50% NaN values: {full_dataset.shape}")

# Save the cleaned dataset to a CSV file
output_file_path = 'cleaned_full_dataset.csv'
full_dataset.to_csv(output_file_path, index=False)
print(f"Cleaned dataset saved to '{output_file_path}'.")



# Ensure consistent data types for matching
full_dataset['node_id'] = full_dataset.get('node_id', pd.Series(dtype=str)).astype(str).str.strip()
topk_nodes['vertex'] = topk_nodes['vertex'].astype(str)

# Label the nodes: 1 for top-100, 0 for the rest
full_dataset['label'] = 0  # Default to 0
full_dataset.loc[full_dataset['node_id'].isin(vertices), 'label'] = 1

# Ensure there are enough negative samples
negative_samples = full_dataset[full_dataset['label'] == 0].sample(n=min(K*10, len(full_dataset[full_dataset['label'] == 0])), random_state=42)
balanced_dataset = pd.concat([full_dataset[full_dataset['label'] == 1], negative_samples])

# Verify class balance
print("\nBalanced dataset class distribution:")
print(balanced_dataset['label'].value_counts())

# Merge eigenvector centrality scores for the top-100 nodes
balanced_dataset = balanced_dataset.merge(
    topk_nodes.rename(columns={'vertex': 'node_id'})[['node_id', 'eigenvector_centrality']],
    on='node_id',
    how='left'
)

# Debug missing data
print(f"Missing values in balanced dataset:\n{balanced_dataset.isna().sum()}")

# Save the full dataset to a CSV file
output_file_path = 'analysis.csv'
balanced_dataset.to_csv(output_file_path, index=False)
print(f"\nLabeled dataset saved to '{output_file_path}'.")

print(f"\nLabeled dataset with top-K nodes and labels (1 for top-K, 0 for others):")
print(balanced_dataset.head())

def logistic_regression_test(balanced_dataset, features=['eigenvector_centrality'], target='label', test_size=0.2, random_state=42):
    # Fill missing values in crucial features
    for feature in features:
        if balanced_dataset[feature].isna().sum() > 0:
            print(f"Filling missing values in {feature} with mean.")
            balanced_dataset[feature].fillna(balanced_dataset[feature].mean(), inplace=True)

    # Drop rows with missing target or features
    print(f"Initial dataset shape: {balanced_dataset.shape}")
    filtered_dataset = balanced_dataset.dropna(subset=features + [target])
    print(f"Filtered dataset shape: {filtered_dataset.shape}")
    print(f"Class distribution after dropna:\n{filtered_dataset[target].value_counts()}")

    # Ensure at least two classes exist
    if filtered_dataset[target].nunique() < 2:
        raise ValueError("Insufficient data for both classes. Ensure at least one sample per class.")

    # Manually stratify the split
    def stratified_split_manual(dataset, target, test_size):
        class_0 = dataset[dataset[target] == 0]
        class_1 = dataset[dataset[target] == 1]

        # Split each class separately
        train_0, test_0 = train_test_split(class_0, test_size=test_size, random_state=random_state)
        train_1, test_1 = train_test_split(class_1, test_size=test_size, random_state=random_state)

        # Combine the splits
        train_data = pd.concat([train_0, train_1])
        test_data = pd.concat([test_0, test_1])

        return train_data, test_data

    train_data, test_data = stratified_split_manual(filtered_dataset, target=target, test_size=test_size)

    print(f"Train data shape: {train_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    print(f"Train class distribution:\n{train_data[target].value_counts()}")
    print(f"Test class distribution:\n{test_data[target].value_counts()}")

    X_train = train_data[features]
    y_train = train_data[target]
    X_test = test_data[features]
    y_test = test_data[target]

    # Oversample the minority class in training set if needed
    if len(y_train.unique()) < 2:
        print("Class imbalance detected in training set. Oversampling minority class.")
        train_minority = train_data[train_data[target] == 1]
        train_majority = train_data[train_data[target] == 0]

        if not train_minority.empty:
            train_minority_oversampled = resample(
                train_minority, 
                replace=True, 
                n_samples=len(train_majority), 
                random_state=random_state
            )
            train_data = pd.concat([train_majority, train_minority_oversampled])

            X_train = train_data[features]
            y_train = train_data[target]
        else:
            raise ValueError("Minority class is empty. Oversampling failed.")

    # Ensure the training set is not empty
    print(f"Final X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    if X_train.empty or y_train.empty:
        raise ValueError("Train dataset is empty after oversampling. Check the data preprocessing steps.")

    # Create and fit the logistic regression pipeline
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(class_weight='balanced'))
    ])
    pipe.fit(X_train, y_train)

    # Make predictions
    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)

    # Evaluate the model
    auc = roc_auc_score(y_test, y_prob)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    print(f"\nLogistic Regression Results:")
    print(f"AUC-ROC: {auc:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")

    return auc, precision, recall


# Run the test
logistic_regression_test(balanced_dataset)
