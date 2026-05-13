import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the datasets
train_transaction = pd.read_csv('train_transaction.csv')
train_identity = pd.read_csv('train_identity.csv')

# Merge on TransactionID
train = pd.merge(train_transaction, train_identity, on='TransactionID', how='left')

def reduce_mem_usage(df):
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                # ... continue for int32/int64 and float16/float32
    return df

train = reduce_mem_usage(train)

null_counts = train.isnull().sum() / len(train) * 100
print(null_counts.sort_values(ascending=False).head(20))

# Calculate percentages
fraud_pct = train['isFraud'].value_counts(normalize=True) * 100

# Plotting
plt.figure(figsize=(8, 5))
sns.barplot(x=fraud_pct.index, y=fraud_pct.values, hue=fraud_pct.index, palette='viridis', legend=False)
plt.title('Percentage of Fraud vs. Legitimate Transactions')
plt.ylabel('Percentage (%)')
plt.xlabel('isFraud (0: No, 1: Yes)')
plt.show()
print(f"Fraudulent Transactions: {fraud_pct[1]:.2f}%")
print(f"Legitimate Transactions: {fraud_pct[0]:.2f}%")

# We will analyze ProductCD and card4
cols_to_plot = ['ProductCD', 'card4']
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for i, col in enumerate(cols_to_plot):
    # Calculate fraud rate per category
    temp_df = train.groupby(col)['isFraud'].value_counts(normalize=True).unstack() * 100  
    # Plotting
    temp_df[1].sort_values().plot(kind='barh', ax=axes[i], color='seagreen')
    axes[i].set_title(f'Fraud Rate by {col}')
    axes[i].set_xlabel('Percentage of Transactions that are Fraud (%)')
    axes[i].set_ylabel(col)
plt.tight_layout()
plt.show()

# Focus only on the top 10 most frequent email domains to avoid a messy plot
top_emails = train['P_emaildomain'].value_counts().head(10).index
email_df = train[train['P_emaildomain'].isin(top_emails)]

plt.figure(figsize=(12, 6))
sns.barplot(data=email_df, x='P_emaildomain', y='isFraud', estimator=lambda x: sum(x)/len(x)*100, hue='P_emaildomain', palette='magma', legend=False)
plt.title('Fraud Rate by Top 10 Email Domains')
plt.xticks(rotation=45)
plt.ylabel('Fraud Percentage (%)')
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(18, 6))
# Plot 1: Standard Distribution
sns.histplot(train['TransactionAmt'], ax=ax[0], bins=50, kde=True, color='blue')
ax[0].set_title('Distribution of Transaction Amounts (Original)')
# Plot 2: Log Transformation (Advanced View)
sns.histplot(np.log(train['TransactionAmt']), ax=ax[1], bins=50, kde=True, color='orange')
ax[1].set_title('Distribution of Transaction Amounts (Log Scaled)')
plt.show()

plt.figure(figsize=(12, 6))
sns.kdeplot(train[train['isFraud'] == 0]['TransactionAmt'].apply(np.log), label='Legit', fill=True)
sns.kdeplot(train[train['isFraud'] == 1]['TransactionAmt'].apply(np.log), label='Fraud', fill=True)
plt.title('Transaction Amount (Log) Distribution: Fraud vs Legit')
plt.legend()
plt.show()