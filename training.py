import pandas as pd
import numpy as np
from my_linear_regression import MyLinearRegression

def main():
	lr = MyLinearRegression()
	try:
		df = pd.read_csv('data.csv')
		x = df[["km"]].to_numpy(dtype=float)
		y = df[["price"]].to_numpy(dtype=float)
		lr.training(x, y)
	except FileNotFoundError:
		print("Fichier data.csv introuvable.")

if __name__ == "__main__":
	main()
