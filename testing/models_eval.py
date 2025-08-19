from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch

from models.model_2d import ResNet18
from models.model_transformer import Transformer
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def load_best_model(results_dir="results", experiment_name=None, model_class=None, device='cpu'):
    """
    Loads the best model checkpoint for a given experiment.
    Args:
        results_dir (str): Path to the results directory.
        experiment_name (str): Name of the experiment (subfolder).
        model_class (callable): The model class to instantiate.
        device (str): Device to load the model on ('cpu' or 'cuda').
    Returns:
        model: The loaded model instance.
    """
    if experiment_name is None:
        raise ValueError("experiment_name must be specified.")
    if model_class is None:
        raise ValueError("model_class must be specified.")

    experiment_path = Path(results_dir) / experiment_name
    model_path = experiment_path / "best_metric_model.pth"

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = model_class()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

if __name__ == '__main__':
	from pathlib import Path
	import pathlib
	temp = pathlib.PosixPath
	pathlib.PosixPath = pathlib.WindowsPath

	from training.experiment_config import config
	from training.dataloader import get_data_loader

	from tqdm import tqdm
	import numpy as np
	import pandas as pd

	from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score, roc_auc_score,
    confusion_matrix, average_precision_score
	)

	# Find all config.npy files
	results_dir="results"
	results_path = Path(results_dir)
	config_files = list(results_path.glob("*/config.npy"))
	device = 'cpu'

	results_list = []

	for config_file in config_files:
		experiment_name = config_file.parent.name
		
		#if "trans" in experiment_name:
		#	model_class = Transformer
		#else:
			#model_class = ResNet18
		#	continue
		if "Smote" in experiment_name:
			model_class = ResNet18
		else: continue
			
		try:
			# Load Model
			model = load_best_model(
				results_dir=results_dir,
				experiment_name=experiment_name,
				model_class=model_class,
				device=device
			)

			# Get predictions for each
			valid = pd.read_csv(config.CSV_DIR_VALID)

			image_loader = get_data_loader(
				data_dir=config.DATADIR,
				dataset=valid,
				mode=config.MODE,
				workers=8,
				batch_size=config.BATCH_SIZE,
				size_px=config.SIZE_PX,
				size_mm=config.SIZE_MM,
				rotations=config.ROTATION,
				translations=config.TRANSLATION,
				)

			outputs = []
			outputs_raw = []
			labels = []

			for data in tqdm(image_loader):

				label = data["label"].float().to(device).item()

				inputs = data["image"]
				input_tensor = inputs.to(device)

				model_output = model(input_tensor) #.detach().cpu().numpy()
				model_output = torch.sigmoid(model_output[0]).item()
				outputs_raw.append(model_output)

				model_output = round(model_output)

				outputs.append(model_output)
				labels.append(label)

			outputs = np.array(outputs).reshape(len(outputs), -1)
			labels = np.array(labels).reshape(-1, 1)

			# Calculate metrics
			acc = accuracy_score(labels, outputs)
			recall = recall_score(labels, outputs)  # Sensitivity
			precision = precision_score(labels, outputs)
			f1 = f1_score(labels, outputs)
			roc_auc = roc_auc_score(labels, outputs_raw)
			pr_auc = average_precision_score(labels, outputs_raw)

			# Specificity
			tn, fp, fn, tp = confusion_matrix(labels, outputs).ravel()
			specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

			results_list.append({
				"experiment": experiment_name,
				"accuracy": acc,
				"recall_sensitivity": recall,
				"specificity": specificity,
				"precision": precision,
				"f1_score": f1,
				"roc_auc": roc_auc,
				"pr_auc": pr_auc
        	})
			
		except Exception as e:
			print(f"Error occurred while processing {experiment_name}: {e}")
			continue

	results_df = pd.DataFrame(results_list)
	print(results_df)
	results_df.to_csv("testing\\experiment_metrics_summary_fixedsmote.csv", index=False)
	pathlib.PosixPath = temp