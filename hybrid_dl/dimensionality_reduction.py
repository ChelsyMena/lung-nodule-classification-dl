import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.random_projection import SparseRandomProjection, johnson_lindenstrauss_min_dim
import joblib
import pandas as pd

import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science','no-latex'])
from mpl_toolkits.mplot3d import Axes3D

import os
from dotenv import load_dotenv
load_dotenv()
working_dir = os.getenv("WORKING_DIR")

exp_name = "train_trans"

# Reading the augmented data by parts
# import glob
# aug_files = glob.glob(working_dir + f"\\hybrid_dl\\datasets\\extracted_{exp_name}_part*.csv")
# data = None
# for file in aug_files:
# 	data_file = np.loadtxt(
# 		file,
# 		delimiter=',', skiprows=1)
# 	if data is None:
# 		data = data_file
# 	else:
# 		data = np.vstack([data, data_file])

# Reading data normally
data = np.loadtxt(
	working_dir + "\\hybrid_dl\\datasets" + f"\\extracted_{exp_name}.csv",
	delimiter=',', skiprows=1)
X = data[:, :-1]
print("og data size ", data.shape)

# With the Equation
for eps in [0.4, 0.6, 0.8]:
	min_n_components = johnson_lindenstrauss_min_dim(len(data), eps=eps)

	if min_n_components > X.shape[1]:
		continue

	transformer = SparseRandomProjection(n_components=min_n_components)
	X_transformed = transformer.fit_transform(X)
	print("New Size: ",X_transformed.shape)

	# Get rid of correlated features
	df = pd.DataFrame(X_transformed)
	corr_matrix = df.corr().abs()
	upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
	threshold = 0.8
	to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
	X_transformed_uncorr = df.drop(columns=to_drop).values

	joblib.dump(transformer, f"hybrid_dl\\projections\\projection_{exp_name}_{eps}.joblib")

	#transformer = joblib.load(f"hybrid_dl\\projections\\sparse_random_projection_aug_{eps}.joblib")
	data2 = np.loadtxt(f"hybrid_dl\\datasets\\extracted_valid_trans.csv", delimiter=',', skiprows=1)
	X2 = data2[:, :-1]
	X2 = transformer.transform(X2)
	print("transformed valid shape: ", X2.shape)
	df2 = pd.DataFrame(X2)
	X2_corr = df2.drop(columns=to_drop).values

	# save new datasets
	np.savetxt(
		working_dir + "\\hybrid_dl\\datasets" + f"\\new_{exp_name}_{eps}.csv",
		np.hstack([X_transformed, data[:, -1:]]),
			delimiter=',',
			header=','.join([f'feat_{i}' for i in range(X_transformed.shape[1])]) + ',label',
			comments=''
		)
	
	np.savetxt(
		working_dir + "\\hybrid_dl\\datasets" + f"\\new_valid_trans_{eps}.csv",
		np.hstack([X2, data2[:, -1:]]),
			delimiter=',',
			header=','.join([f'feat_{i}' for i in range(X2.shape[1])]) + ',label',
			comments=''
		)

	# X = X2.copy()
	# data = data2.copy()
	## Dim reduction for visualization
	#X_transformed = np.loadtxt("hybrid_dl\\datasets\\new_{exp_name}_0.6.csv", delimiter=',', skiprows=1)

	pca = PCA(n_components=3)
	X_pca = pca.fit_transform(X_transformed)

	tsne = TSNE(n_components=3, random_state=42, perplexity=30)
	X_tsne = tsne.fit_transform(X_transformed)

	# save plots
	labels = np.unique(data[:, -1])
	colors = plt.cm.viridis(np.linspace(0, 1, len(labels)))

	#plot 2d 
	import seaborn as sns

	plt.figure(figsize=(8, 5))
	sns.scatterplot(x=X_tsne[:, 0], y=X_tsne[:, 1], hue=data[:, -1], palette=colors)
	plt.title('t-SNE of New Features (2D)')
	plt.xlabel('t-SNE 1')
	plt.ylabel('t-SNE 2')
	plt.legend(title='Class', loc='upper right', fontsize=12)
	plt.tight_layout()
	plt.savefig(f'hybrid_dl\\figures\\tsne_{exp_name}_{eps}_2d.pdf', format='pdf', bbox_inches='tight')

	plt.figure(figsize=(8, 5))
	sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=data[:, -1], palette=colors)
	plt.title('PCA of New Features (2D)')
	plt.xlabel('PCA 1')
	plt.ylabel('PCA 2')
	plt.legend(title='Class', loc='upper right', fontsize=12)
	plt.tight_layout()
	plt.savefig(f'hybrid_dl\\figures\\pca_{exp_name}_{eps}_2d.pdf', format='pdf', bbox_inches='tight')

	# plot 3d
	fig = plt.figure(figsize=(8, 5))
	ax = fig.add_subplot(111, projection='3d')
	for i, label in enumerate(labels):
		idx = data[:, -1] == label
		ax.scatter(X_pca[idx, 1], X_pca[idx, 0], X_pca[idx, 2],
				color=colors[i], marker='o', label=f'{"Benign" if label==0 else "Malignant"}')
	ax.set_ylabel('PCA 1')
	ax.set_xlabel('PCA 2')
	ax.set_zlabel('PCA 3')
	plt.legend(loc='upper right', fontsize=14)
	plt.title('PCA of New Features')
	plt.tight_layout()
	fig.savefig(f'hybrid_dl\\figures\\pca_{exp_name}_{eps}.pdf', format='pdf', bbox_inches='tight')
	#plt.savefig("pca_features_vgg.png", format='png')

	fig = plt.figure(figsize=(8, 5))
	ax = fig.add_subplot(111, projection='3d')
	for i, label in enumerate(labels):
		idx = data[:, -1] == label
		ax.scatter(X_tsne[idx, 1], X_tsne[idx, 0], X_tsne[idx, 2],
				color=colors[i], marker='o', label=f'{"Benign" if label==0 else "Malignant"}')
	ax.set_ylabel('t-SNE 1')
	ax.set_xlabel('t-SNE 2')
	ax.set_zlabel('t-SNE 3')
	plt.title('t-SNE of New Features')
	plt.legend(loc='upper right', fontsize=14)
	plt.tight_layout()
	plt.savefig(f'hybrid_dl\\figures\\tsne_{exp_name}_{eps}.pdf', format='pdf', bbox_inches='tight')