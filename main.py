import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, roc_curve, auc

torch.manual_seed(25)
np.random.seed(25)

df = pd.read_csv("training.csv")

df_test = pd.read_csv("test.csv")

df = df.replace(-999, np.nan)
df_test = df_test.replace(-999, np.nan)

df = df.fillna(df.mean())
df_test = df_test.fillna(df.mean())

def compute_ams(s, b, br=10.0):
    return np.sqrt(2 * ((s + b + br) * np.log(1 + s/(b + br)) - s))


x = torch.tensor(df.iloc[:, 1:-2].values, dtype=torch.float32)

mean = x.mean(dim=0)
std = x.std(dim=0)

x = (x - mean) / std

y = df.iloc[:, -1].values

y = (y == 's')

y = torch.tensor(y, dtype=torch.long)

weights = torch.tensor(df.iloc[:, -2].values, dtype=torch.float32)

weights[(y == 0)] /= weights[(y == 0)].mean()

weights[(y == 1)] /= weights[(y == 1)].mean()


x_test = torch.tensor(df_test.iloc[:, 1:].values, dtype=torch.float32)

x_test = (x_test - mean) / std


full_train_dataset = TensorDataset(x, weights, y)


train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size

train_dataset, val_dataset = torch.utils.data.random_split(
    full_train_dataset,
    [train_size, val_size]
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)



model = torch.nn.Sequential(
    torch.nn.Linear(30, 64),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.2),
    torch.nn.Linear(64, 32),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.2),
    torch.nn.Linear(32, 2)
)

loss_fn = torch.nn.CrossEntropyLoss(reduction='none')

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

best_global_ams = 0

for epoch in range(20):

	epoch_loss = 0

	model.train()

	accuracy_train = 0

	for x, weights, y in train_loader:

		logits = model(x)

		loss = (loss_fn(logits, y) * weights).mean()

		optimizer.zero_grad()
		loss.backward()
		optimizer.step()

		epoch_loss += loss.item() * len(x)

		pred = logits.argmax(dim=1)

		accuracy_train += (pred == y).sum().item()

	accuracy_train = accuracy_train / len(train_dataset)


	accuracy_val = 0

	all_probs_val = []
	all_targets_val = []
	all_weights_val = []

	model.eval()

	with torch.no_grad():
		for x_val, weights_val, y_val in val_loader:

			logits_val = model(x_val)

			pred = logits_val.argmax(dim=1)

			accuracy_val += (pred == y_val).sum().item()

			probs = torch.softmax(logits_val, dim=1)

			col = probs[:, 1]

			all_probs_val.append(col)

			all_targets_val.append(y_val)

			all_weights_val.append(weights_val)


	all_probs_val = torch.cat(all_probs_val)

	all_targets_val = torch.cat(all_targets_val)

	all_weights_val = torch.cat(all_weights_val)

	auc_score = roc_auc_score(all_targets_val.numpy(), all_probs_val.numpy(), sample_weight=all_weights_val.numpy())

	accuracy_val /= len(val_dataset)

	epoch_loss /= len(train_dataset)

	best_ams = 0
	best_thresh = 0

	for thresh in np.linspace(0, 1, 200):

	    pred_thresh = (all_probs_val > thresh)

	    s = all_weights_val[(pred_thresh == 1) & (all_targets_val == 1)].sum()
	    b = all_weights_val[(pred_thresh == 1) & (all_targets_val == 0)].sum()

	    s = s.item()
	    b = b.item()

	    ams = compute_ams(s, b)

	    if ams > best_ams:
	        best_ams = ams
	        best_thresh = thresh


	if best_ams > best_global_ams:
		best_global_ams = best_ams
		best_global_thresh = best_thresh
		best_model_state = model.state_dict()


	print(f"Epoch {epoch}: loss={epoch_loss:.4f}, val_accuracy={accuracy_val:.4f}, train_accuracy={accuracy_train:.4f}, auc_score={auc_score:.4f}, AMS={best_ams:.4f}, best_thresh={best_thresh:.3f}")


model.load_state_dict(best_model_state)

model.eval()

logits_test = model(x_test)

probs = torch.softmax(logits_test,dim = 1)

col = probs[:, 1]

pred = (col > best_global_thresh)

ranks = torch.argsort(torch.argsort(col)) + 1

importances = model[0].weight.abs().mean(dim=0)

feature_names = df.columns[1:-2]

importances_np = importances.detach().numpy()

indices = np.argsort(importances_np)[::-1]

sorted_features = [feature_names[i] for i in indices]
sorted_importances = importances_np[indices]

fpr, tpr, thresholds = roc_curve(
    all_targets_val.numpy(),
    all_probs_val.numpy(),
    sample_weight=all_weights_val.numpy()
)

roc_auc = auc(fpr, tpr)

print(f"\nVariable importances (sorted):")

for i in range(len(sorted_importances)):
	print(f"{sorted_features[i]}: {sorted_importances[i].item():.4f}")



plt.figure()

plt.bar(range(len(sorted_features)), sorted_importances)
plt.xticks(range(len(sorted_importances)), sorted_features, rotation=90)

plt.title("Feature Importances (First Layer Weights)")
plt.ylabel("Importance")
plt.xlabel("Feature")

plt.tight_layout()
plt.savefig("feature_importance.png")


plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.grid()
plt.savefig("ROC_curve.png")


plt.show()


with open("output.csv", "w") as f:
	f.write("EventId,RankOrder,Class\n")
	for i in range(len(df_test)):
		if pred[i] == 1:
			f.write(f"{df_test['EventId'][i]},{ranks[i]},s\n")
		else:
			f.write(f"{df_test['EventId'][i]},{ranks[i]},b\n")


