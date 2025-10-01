import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.utils import shuffle

# 1. Διαβάστε τα δεδομένα από το αρχείο CSV
df = pd.read_csv('housing.csv')

# 2. Αντικατάσταση των missing τιμών στη στήλη 'total_bedrooms' με την median
df['total_bedrooms'] = df['total_bedrooms'].fillna(df['total_bedrooms'].median())

# 3. Δημιουργία χαρακτηριστικών και στόχου
X = df[['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 'population', 'households', 'median_income', 'ocean_proximity']].values
y = df['median_house_value'].values

# Μετατροπή κατηγορικού χαρακτηριστικού 'ocean_proximity' σε one-hot encoding
ocean_proximity = X[:, -1]
encoder = OneHotEncoder(sparse_output=False)
ocean_proximity_encoded = encoder.fit_transform(ocean_proximity.reshape(-1, 1))

# Αντικατάσταση του χαρακτηριστικού 'ocean_proximity' με τις one-hot encoded στήλες
X = np.hstack((X[:, :-1], ocean_proximity_encoded))

# Κανονικοποίηση χαρακτηριστικών
scaler_X = StandardScaler()
X = scaler_X.fit_transform(X)

# Κανονικοποίηση στόχου
scaler_y = StandardScaler()
y = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

# Δυαδικοποίηση στόχου
y_binary = np.where(y > 0, 1, -1)

# Οπτικοποίηση: Ιστογράμματα για κάθε μία από τις 10 μεταβλητές
def plot_histograms(df):
    # Οπτικοποίηση των 10 μεταβλητών (8 αριθμητικά και 2 κατηγορικά)
    plt.figure(figsize=(15, 12))
    
    # Αντιστοιχίζουμε τα 10 χαρακτηριστικά στις στήλες
    features = ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 
                'population', 'households', 'median_income', 'ocean_proximity']
    
    for i, feature in enumerate(features):
        plt.subplot(3, 4, i+1)
        sns.histplot(df[feature], kde=True, bins=30)
        plt.title(f'Histogram of {feature}')
    
    plt.tight_layout()
    plt.show()
    
    # Οπτικοποίηση: Δισδιάστατα Γραφήματα (2 ή 3 χαρακτηριστικά)
def plot_pairwise_plots(df):
    # Δισδιάστατα γραφήματα για τα χαρακτηριστικά
    # Επιλέγουμε 3 χαρακτηριστικά για δισδιάστατη οπτικοποίηση
    selected_features = ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'median_income']
    
    # Δημιουργία Pairplot (γράφημα όλων των ζευγών)
    sns.pairplot(df[selected_features])
    plt.suptitle("Pairwise Plot of Features", y=1.02)
    plt.show()
    
    
def plot_2d_scatter(df):
    # Δημιουργία του γραφήματος
    plt.figure(figsize=(10, 7))
    
    # Επιλέγουμε τα χαρακτηριστικά για τους άξονες και το χρώμα
    x = df['longitude']
    y = df['latitude']
    c = df['median_house_value']  # Χρωματική κλίμακα (π.χ., τιμή σπιτιού)
    ocean_proximity = df['ocean_proximity']  # Κατηγορική μεταβλητή για το σχήμα

    # Ορίζουμε διαφορετικά markers για κάθε κατηγορία της μεταβλητής 'ocean_proximity'
    markers = {'NEAR BAY': 'o',  # Κύκλος
               'NEAR OCEAN': 's',  # Τετράγωνο
               'ISLAND': '^',      # Τρίγωνο
               'INLAND': 'D',      # Ρόμβος
               '<1H OCEAN': 'p'}   # Πεντάγωνο

    # Δημιουργία scatter plot με διαφορετικά σχήματα ανάλογα με την κατηγορία
    for category, marker in markers.items():
        category_data = df[ocean_proximity == category]
        plt.scatter(category_data['longitude'], 
                    category_data['latitude'], 
                    c=category_data['median_house_value'], 
                    cmap='viridis', 
                    alpha=0.7, 
                    edgecolors='w', 
                    marker=marker, 
                    label=category, s=50)

    # Ρυθμίσεις του γραφήματος
    plt.title('2D Scatter Plot of Housing Data with Ocean Proximity')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')

    # Προσθήκη χρωματικής μπάρας
    cbar = plt.colorbar(label='Median House Value')

    # Προσθήκη λεζάντας για τα διαφορετικά σχήματα
    plt.legend(title='Ocean Proximity', loc='upper left')

    # Εμφάνιση του γραφήματος
    plt.show()


plot_histograms(df)
plot_pairwise_plots(df)
plot_2d_scatter(df)

# 4. Κάνουμε 10-πλή διασταυρωμένη επικύρωση
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Αποθήκευση των αποτελεσμάτων για κάθε μοντέλο
results = {}

# 5. Εκπαίδευση και αξιολόγηση Perceptron
class Perceptron:
    def __init__(self, learning_rate=0.001, n_iters=100):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = self._activation_function(linear_output)
                
                # Ενημέρωση βαρών και bias
                update = self.learning_rate * (y[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        y_predicted = self._activation_function(linear_output)
        return y_predicted

    def _activation_function(self, x):
        return np.where(x > 0, 1, -1)

# Εκπαίδευση Perceptron με 10-πλή διασταυρωμένη επικύρωση
perceptron_mse_train = []
perceptron_mae_train = []
perceptron_mse_test = []
perceptron_mae_test = []

print("Waiting for Perceptron results...")
for train_index, test_index in kf.split(X, y_binary):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y_binary[train_index], y_binary[test_index]
    
    perceptron = Perceptron(learning_rate=0.01, n_iters=100)
    perceptron.fit(X_train, y_train)
    
    # Προβλέψεις και αξιολόγηση για την εκπαίδευση
    train_preds = perceptron.predict(X_train)
    mse_train = mean_squared_error(y_train, train_preds)
    mae_train = mean_absolute_error(y_train, train_preds)
    
    # Προβλέψεις και αξιολόγηση για το τεστ
    test_preds = perceptron.predict(X_test)
    mse_test = mean_squared_error(y_test, test_preds)
    mae_test = mean_absolute_error(y_test, test_preds)
    
    perceptron_mse_train.append(mse_train)
    perceptron_mae_train.append(mae_train)
    perceptron_mse_test.append(mse_test)
    perceptron_mae_test.append(mae_test)

# Αποθήκευση των αποτελεσμάτων του Perceptron
results['Perceptron'] = {
    'Train MSE': np.mean(perceptron_mse_train),
    'Train MAE': np.mean(perceptron_mae_train),
    'Test MSE': np.mean(perceptron_mse_test),
    'Test MAE': np.mean(perceptron_mae_test),
}

# 6. Εκπαίδευση και αξιολόγηση Least Squares
class LeastSquares:
    def __init__(self):
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        X_bias = np.c_[X, np.ones(X.shape[0])]
        pseudo_inverse = np.linalg.pinv(np.dot(X_bias.T, X_bias))
        self.weights = np.dot(np.dot(pseudo_inverse, X_bias.T), y)
        self.bias = self.weights[-1]
        self.weights = self.weights[:-1]

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

# Εκπαίδευση Least Squares με 10-πλή διασταυρωμένη επικύρωση
ls_mse_train = []
ls_mae_train = []
ls_mse_test = []
ls_mae_test = []

print("Waiting for Least Squares results...")
for train_index, test_index in kf.split(X, y_binary):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    least_squares = LeastSquares()
    least_squares.fit(X_train, y_train)
    
    # Προβλέψεις και αξιολόγηση για την εκπαίδευση
    train_preds = least_squares.predict(X_train)
    mse_train = mean_squared_error(y_train, train_preds)
    mae_train = mean_absolute_error(y_train, train_preds)
    
    # Προβλέψεις και αξιολόγηση για το τεστ
    test_preds = least_squares.predict(X_test)
    mse_test = mean_squared_error(y_test, test_preds)
    mae_test = mean_absolute_error(y_test, test_preds)
    
    ls_mse_train.append(mse_train)
    ls_mae_train.append(mae_train)
    ls_mse_test.append(mse_test)
    ls_mae_test.append(mae_test)

# Αποθήκευση των αποτελεσμάτων του Least Squares
results['LeastSquares'] = {
    'Train MSE': np.mean(ls_mse_train),
    'Train MAE': np.mean(ls_mae_train),
    'Test MSE': np.mean(ls_mse_test),
    'Test MAE': np.mean(ls_mae_test),
}

print("Waiting for Multilayer Neural Network results...")
# 7. Εκπαίδευση και αξιολόγηση MLP
class MLPRegressor:
    def __init__(self, n_hidden=[64, 32], learning_rate=0.01, n_iters=1000):
        self.n_hidden = n_hidden
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = []
        self.biases = []

    def _initialize_weights(self, n_input, n_output):
        layers = [n_input] + self.n_hidden + [n_output]
        for i in range(len(layers) - 1):
            self.weights.append(np.random.randn(layers[i], layers[i + 1]) * 0.1)
            self.biases.append(np.zeros((1, layers[i + 1])))

    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_derivative(self, x):
        return (x > 0).astype(float)

    def _forward(self, X):
        activations = [X]
        pre_activations = []
        for w, b in zip(self.weights, self.biases):
            z = np.dot(activations[-1], w) + b
            pre_activations.append(z)
            a = self._relu(z) if w is not self.weights[-1] else z  # Linear activation for output layer
            activations.append(a)
        return activations, pre_activations

    def _backward(self, y, activations, pre_activations):
        gradients_w = [None] * len(self.weights)
        gradients_b = [None] * len(self.biases)
        
        # Output layer error
        error = activations[-1].flatten() - y
        delta = error[:, None]  # Linear derivative for output
        
        # Backpropagation through layers
        for i in reversed(range(len(self.weights))):
            gradients_w[i] = np.dot(activations[i].T, delta) / y.shape[0]
            gradients_b[i] = np.mean(delta, axis=0, keepdims=True)
            if i > 0:  # Skip for input layer
                delta = np.dot(delta, self.weights[i].T) * self._relu_derivative(pre_activations[i - 1])
        
        return gradients_w, gradients_b

    def fit(self, X, y):
        self._initialize_weights(X.shape[1], 1)
        for _ in range(self.n_iters):
            # Forward pass
            activations, pre_activations = self._forward(X)
            # Backward pass
            gradients_w, gradients_b = self._backward(y, activations, pre_activations)
            # Update weights and biases
            for i in range(len(self.weights)):
                self.weights[i] -= self.lr * gradients_w[i]
                self.biases[i] -= self.lr * gradients_b[i]

    def predict(self, X):
        activations, _ = self._forward(X)
        return activations[-1]


# Εκπαίδευση MLP με 10-πλή διασταυρωμένη επικύρωση
mlp_mse_train = []
mlp_mae_train = []
mlp_mse_test = []
mlp_mae_test = []

for train_index, test_index in kf.split(X, y_binary):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    mlp = MLPRegressor(n_hidden=[64, 32], learning_rate=0.01, n_iters=1000)
    mlp.fit(X_train, y_train)
    
    # Προβλέψεις και αξιολόγηση για την εκπαίδευση
    train_preds = mlp.predict(X_train).flatten()
    mse_train = mean_squared_error(y_train, train_preds)
    mae_train = mean_absolute_error(y_train, train_preds)
    
    # Προβλέψεις και αξιολόγηση για το τεστ
    test_preds = mlp.predict(X_test).flatten()
    mse_test = mean_squared_error(y_test, test_preds)
    mae_test = mean_absolute_error(y_test, test_preds)
    
    mlp_mse_train.append(mse_train)
    mlp_mae_train.append(mae_train)
    mlp_mse_test.append(mse_test)
    mlp_mae_test.append(mae_test)

# Αποθήκευση των αποτελεσμάτων του MLP
results['MLP'] = {
    'Train MSE': np.mean(mlp_mse_train),
    'Train MAE': np.mean(mlp_mae_train),
    'Test MSE': np.mean(mlp_mse_test),
    'Test MAE': np.mean(mlp_mae_test),
}

# 8. Εμφάνιση αποτελεσμάτων
for method, metrics in results.items():
    print(f"{method} Results:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.2f}")
    print()