from my_linear_regression import MyLinearRegression
from init import init_model_params

def main():
	params = init_model_params()
	MyLinearRegression(*params).plot()
if __name__=="__main__":
	main()
