import matplotlib.pyplot as plt
from scipy import stats

x = [1,2,3,4,5,6,7,8,9]
y = [4,7,1,2,4,5,7,8,5]

slope, intercept, r, p, std_err = stats.linregress(x, y)

def slr(x):
    return slope * x + intercept

model = list(map(slr, x))

plt.plot(x, model)
plt.scatter(x, y)
plt.show()