import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

class CNNModel:
    def __init__(self):
        self.model = None
        self.build_model()
    
    def build_model(self):
        """Build the CNN architecture for digit recognition."""
        self.model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            layers.MaxPooling2D((2, 2)),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            
            # Third Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            
            # Dense Layers
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(10, activation='softmax')  # 10 classes for digits 0-9
        ])
        
        # Compile the model
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def get_model_summary(self):
        """Get a string representation of the model architecture."""
        import io
        import sys
        
        # Capture model summary
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        
        self.model.summary()
        
        sys.stdout = old_stdout
        summary_string = buffer.getvalue()
        
        return summary_string
    
    def train(self, x_train, y_train, x_test, y_test, epochs=5, batch_size=64, callbacks=None):
        """Train the CNN model."""
        # Normalize the data
        x_train_norm = x_train.astype('float32') / 255.0
        x_test_norm = x_test.astype('float32') / 255.0
        
        # Reshape for CNN (add channel dimension)
        x_train_norm = x_train_norm.reshape(-1, 28, 28, 1)
        x_test_norm = x_test_norm.reshape(-1, 28, 28, 1)
        
        # Train the model
        history = self.model.fit(
            x_train_norm, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(x_test_norm, y_test),
            callbacks=callbacks if callbacks else [],
            verbose=1
        )
        
        return history
    
    def predict(self, x):
        """Make predictions on input data."""
        # Ensure input is properly shaped and normalized
        if x.ndim == 2:  # Single image
            x = x.reshape(1, 28, 28, 1)
        elif x.ndim == 3:  # Multiple images without channel
            x = x.reshape(-1, 28, 28, 1)
        
        # Normalize if not already done
        if x.max() > 1:
            x = x.astype('float32') / 255.0
        
        return self.model.predict(x)
    
    def evaluate(self, x_test, y_test):
        """Evaluate the model on test data."""
        # Normalize and reshape test data
        x_test_norm = x_test.astype('float32') / 255.0
        x_test_norm = x_test_norm.reshape(-1, 28, 28, 1)
        
        return self.model.evaluate(x_test_norm, y_test, verbose=0)

def load_and_preprocess_data():
    """Load and preprocess the MNIST dataset."""
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    return (x_train, y_train), (x_test, y_test)

def create_sample_cnn():
    """Create a sample CNN for demonstration purposes."""
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    
    return model
