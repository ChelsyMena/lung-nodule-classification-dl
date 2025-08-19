import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.base_cam import BaseCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from models.model_2d import ResNet18
from models.model_transformer import Transformer
from training.experiment_config import config
from training.dataloader import get_data_loader

import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science','no-latex'])
from tqdm import tqdm
#from itertools import islice

import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
volumes_dir = Path(os.getenv("VOLUME_DIR"))

class BinaryClassifierOutputTarget:
		def __call__(self, model_output):
			if model_output.ndim == 2:
				return model_output[:, 0]
			elif model_output.ndim == 1:
				return model_output
			else:
				raise ValueError(f"Unexpected model_output shape: {model_output.shape}")

if __name__ == "__main__":

	from pathlib import Path
	import pathlib
	temp = pathlib.PosixPath
	pathlib.PosixPath = pathlib.WindowsPath

	# load model
	#model = ResNet18()
	model = Transformer()
	device = torch.device('cpu')
	model.load_state_dict(torch.load(
		r"results\gpu_trans_10e_96bs\best_metric_model.pth",
		map_location='cpu'
	))
	model.eval()
	#print(model.transformer)
	#target_layers = [model.resnet18.layer3[-1]] # [model.resnet18.layer1[0]]
	#target_layers = [model.transformer.conv_proj]

	valid = pd.read_csv(config.CSV_DIR_VALID)
	valid = valid[valid["label"] == 1]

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

	#Construct the CAM object once, and then re-use it on many images.
	#with GradCAM(model=model, target_layers=target_layers) as cam:
	#target_layers = [
	#	model.resnet18.layer1[0], model.resnet18.layer3[-1], model.resnet18.layer4[0]
	#]
	
	target_layers = [
		model.transformer.conv_proj,
		model.transformer.encoder.layers[1],
    	model.transformer.encoder.layers[11].ln_1
	]

	for data in tqdm(image_loader):

		label = data["label"].float().to(device)
		image_location = volumes_dir / "luna25_nodule_blocks" / "image" / f"{data['ID'][0]}.npy"

		inputs = data["image"]
		input_tensor = inputs.to(device)
		input_tensor.requires_grad_()

		targets = [BinaryClassifierOutputTarget()]

		# Imagen original
		volume = np.load(str(image_location))
		middle_idx = volume.shape[0] // 2
		middle_slice = volume[middle_idx, :, :]
		orig_img = np.stack([middle_slice]*3, axis=-1)
		orig_img = orig_img.astype(np.float32)
		orig_img = (orig_img - orig_img.min()) / (orig_img.max() - orig_img.min() + 1e-8)
		h, w = orig_img.shape[:2]

		visualizations = []
		titles = []

		def reshape_transform(tensor, height=14, width=14):
			result = tensor[:, 1:, :].reshape(tensor.size(0),
											height, width, tensor.size(2))
			result = result.transpose(2, 3).transpose(1, 2)
			return result

		for target_layer in target_layers:

			if target_layer in [model.transformer.encoder.layers[1], model.transformer.encoder.layers[11].ln_1]:
				cam = GradCAM(model=model, target_layers=[target_layer], reshape_transform=reshape_transform)
			else:
				cam = GradCAM(model=model, target_layers=[target_layer])

			with cam as cam:

				grayscale_cam = cam(
					input_tensor=input_tensor,
					targets=targets,
					eigen_smooth=True,
					aug_smooth=True
					)
				grayscale_cam = grayscale_cam[0, :]
				#grayscale_cam = 1 - grayscale_cam
				h, w = orig_img.shape[:2]

				image_np = data["image"][0].detach().cpu().numpy()
				image_np = np.transpose(image_np, (1, 2, 0))
				if image_np.shape[2] == 1:
					image_np = np.repeat(image_np, 3, axis=2)       # (H, W, 3)
				image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8)
				visualization = show_cam_on_image(image_np, grayscale_cam, use_rgb=True, image_weight=0.7)

				model_outputs = cam.outputs
				pred = round(torch.sigmoid(model_outputs[0]).item())
				
				visualizations.append(visualization)
				titles.append(f"Grad-CAM on layer {target_layers.index(target_layer) + 1}")

		plt.figure(figsize=(14, 4))
		plt.subplot(1,4,1)
		plt.imshow(image_np, cmap='gray')
		plt.axis('off')
		plt.title("Model Input", fontsize=16)

		for i, (vis, title) in enumerate(zip(visualizations, titles)):
			plt.subplot(1, 4, i + 2)
			plt.imshow(vis)
			plt.axis('off')
			plt.title(title, fontsize=16)

		plt.suptitle(f'Grad-CAM on nodule {data["ID"][0]}\nLabel: {int(label.item())} - Model Output: {pred}', fontsize=18)
		plt.axis('off')
		plt.tight_layout()
		#plt.show()
		plt.savefig(f"testing/trans_gradcams/ones/end_{data['ID'][0]}.png", dpi=300)
		plt.close()

	pathlib.PosixPath = temp