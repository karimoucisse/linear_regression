from sys import argv
from my_linear_regression import MyLinearRegression
import numpy as np
from init import init_model_params
def main():
	try:
		if (len(argv) != 2):
			print("Utilisation: python3 predict.py <valeur>")
			return
		val = float(argv[1])
		params = init_model_params()
		ml = MyLinearRegression(*params)
		if not ml.is_trained:
			print("entraîne d'abord le modèle.!")
		else:
			print(ml.predict(val))
			# ml.plot()
			# print(ml.loss())
	except ValueError as e:
		print(e)

if __name__=="__main__":
	main()
