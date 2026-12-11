import numpy as np

def init_model_params():
	try:
		with np.load("model.npz") as data:
			mean = data["mean"]
			std = data["std"]
			is_trained = data["is_trained"]
			thetas = data["thetas"]
			alpha = data["alpha"]
			max_iter = data["max_iter"]
			x = data["x"]
			y = data["y"]
			y_hat = data["y_hat"]
			return [mean, std, is_trained, thetas, alpha, max_iter, x, y, y_hat]
	except FileNotFoundError:
			print("model.npz introuvable : entraîne d'abord le modèle.")
	except KeyError as e:
		print(f"Clé manquante dans model.npz : {e}")
