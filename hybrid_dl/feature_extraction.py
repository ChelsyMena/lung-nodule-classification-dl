import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.append(project_root)

import pandas as pd
import numpy as np
from training.experiment_config import config
from training.dataloader import get_data_loader
from tqdm import tqdm

import torch
from hybrid_dl.hdl_models import ResNet18_Features, VGG16_Features, ViT_B_16_Features

if __name__ == "__main__":

	train = pd.read_csv(config.CSV_DIR_TRAIN)
	valid = pd.read_csv(config.CSV_DIR_VALID)

	model_name = "resnet"

	for df, split_name in zip([train, valid], ["train", "valid"]):

		if split_name == "valid":
			continue
		
		chunk_size = 1000
		num_chunks = int(np.ceil(len(df) / chunk_size))

		for chunk_idx in range(num_chunks):
			
			print(f"Processing chunk {chunk_idx + 1}/{num_chunks} for {split_name} split")

			df_chunk = df.iloc[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
	
			image_loader = get_data_loader(
				data_dir=config.DATADIR,
				dataset=df_chunk,
				mode=config.MODE,
				workers=8,
				batch_size=config.BATCH_SIZE,
				size_px=config.SIZE_PX,
				size_mm=config.SIZE_MM,
				rotations=config.ROTATION,
				translations=config.TRANSLATION,
			)

			model = ResNet18_Features()
			#weights_path = "results\\googlecpu_Resnet18_10e_64bs\\best_metric_model.pth"
			#state_dict = torch.load(weights_path, map_location='cpu')
			#model.load_state_dict(state_dict, strict=False)
			#model = VGG16_Features()
			#model = ViT_B_16_Features()
			device = torch.device('cpu')
			model.to(device)
			model.eval()

			outputs = []
			labels = []

			for  i, data in enumerate(tqdm(image_loader, desc=f"Extracting {split_name}")):

				label = data["label"].float().to(device)
				inputs = data["image"]
				inputs = inputs.to(device)
		
				output = model(inputs) #.detach().cpu().numpy()

				outputs.append(output.detach().numpy())
				labels.append(label.detach().numpy())
			
			# save to csv
			outputs = np.array(outputs).reshape(len(outputs), -1)
			labels = np.array(labels).reshape(-1, 1)

			features_and_labels = np.hstack([outputs, labels])

			feature_cols = [f'feat_{i}' for i in range(outputs.shape[1])]
			df_out = pd.DataFrame(features_and_labels, columns=feature_cols + ['label'])

			df_out.to_csv(f'hybrid_dl\\datasets\\extracted_{split_name}_{model_name}_aug_part{chunk_idx}.csv', index=False)