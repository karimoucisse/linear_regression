from sys import argv
from my_linear_regression import MyLinearRegression
import numpy as np
def main():
	try:
		if (len(argv) != 2):
			raise ValueError("Utilisation: python3 predict.py <valeur>")
		val = float(argv[1])
		with np.load("model.npz") as data:
			mean = data["mean"]
			std = data["std"]
			is_trained = data["is_trained"]
			thetas = data["thetas"]
			alpha = data["alpha"]
			max_iter = data["max_iter"]

		ml = MyLinearRegression(mean, std, is_trained, thetas, alpha, max_iter)
		if not ml.is_trained:
			print("entraîne d'abord le modèle.!")
		else:
			print(ml.predict(val))
	except ValueError as e:
		print(e)
	except FileNotFoundError:
		print("model.npz introuvable : entraîne d'abord le modèle.")
	except KeyError as e:
		print(f"Clé manquante dans model.npz : {e}")

if __name__=="__main__":
	main()
