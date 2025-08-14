import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import tensorflow as tf
from model import create_sample_cnn

def preprocess_canvas_image(canvas_data):
    """
    Preprocess the canvas image data for CNN prediction.
    
    Args:
        canvas_data: Image data from streamlit-drawable-canvas
        
    Returns:
        Preprocessed image array ready for CNN prediction
    """
    if canvas_data is None:
        return None
    
    # Convert to PIL Image
    img = Image.fromarray(canvas_data.astype('uint8'), 'RGBA')
    
    # Convert to grayscale
    img = img.convert('L')
    
    # Convert to numpy array
    img_array = np.array(img)
    
    # Check if image is mostly empty
    if np.sum(img_array) < 1000:  # Threshold for minimum drawing
        return None
    
    # Invert colors (canvas is white on black, MNIST is black on white)
    img_array = 255 - img_array
    
    # Resize to 28x28
    img_resized = cv2.resize(img_array, (28, 28), interpolation=cv2.INTER_AREA)
    
    # Normalize to 0-1 range
    img_normalized = img_resized.astype('float32') / 255.0
    
    # Apply some smoothing to make it more like MNIST
    img_normalized = cv2.GaussianBlur(img_normalized, (1, 1), 0)
    
    return img_normalized

def display_model_architecture():
    """Display the CNN model architecture with visualization."""
    st.subheader("Our CNN Architecture")
    
    # Create a sample model for architecture display
    model = create_sample_cnn()
    
    # Display model summary
    st.code(model.summary())
    
    # Visualize architecture
    st.subheader("Architecture Visualization")
    
    # Create a simple visualization of the CNN layers
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Define layer information for visualization
    layers_info = [
        {'name': 'Input\n28×28×1', 'x': 1, 'y': 4, 'width': 1.5, 'height': 4, 'color': 'lightblue'},
        {'name': 'Conv2D\n32 filters\n3×3', 'x': 3, 'y': 4, 'width': 1.5, 'height': 3.5, 'color': 'lightgreen'},
        {'name': 'MaxPool\n2×2', 'x': 5, 'y': 4.5, 'width': 1.2, 'height': 2.5, 'color': 'orange'},
        {'name': 'Conv2D\n64 filters\n3×3', 'x': 7, 'y': 4.25, 'width': 1.5, 'height': 3, 'color': 'lightgreen'},
        {'name': 'MaxPool\n2×2', 'x': 9, 'y': 4.75, 'width': 1.2, 'height': 2, 'color': 'orange'},
        {'name': 'Conv2D\n64 filters\n3×3', 'x': 11, 'y': 4.5, 'width': 1.5, 'height': 2.5, 'color': 'lightgreen'},
        {'name': 'Flatten', 'x': 13, 'y': 5, 'width': 1, 'height': 1.5, 'color': 'yellow'},
        {'name': 'Dense\n64 neurons', 'x': 15, 'y': 4.5, 'width': 1.5, 'height': 2.5, 'color': 'pink'},
        {'name': 'Dense\n10 neurons\n(Output)', 'x': 17, 'y': 4.75, 'width': 1.5, 'height': 2, 'color': 'lightcoral'}
    ]
    
    # Draw layers
    for layer in layers_info:
        rect = plt.Rectangle((layer['x'] - layer['width']/2, layer['y'] - layer['height']/2),
                           layer['width'], layer['height'],
                           facecolor=layer['color'], edgecolor='black', linewidth=1)
        ax.add_patch(rect)
        
        # Add text
        ax.text(layer['x'], layer['y'], layer['name'], 
               ha='center', va='center', fontsize=8, weight='bold')
    
    # Draw arrows
    for i in range(len(layers_info) - 1):
        start_x = layers_info[i]['x'] + layers_info[i]['width']/2
        end_x = layers_info[i+1]['x'] - layers_info[i+1]['width']/2
        y = layers_info[i]['y']
        
        ax.annotate('', xy=(end_x, y), xytext=(start_x, y),
                   arrowprops=dict(arrowstyle='->', lw=1.5, color='black'))
    
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 8)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('CNN Architecture Flow', fontsize=14, weight='bold', pad=20)
    
    st.pyplot(fig)
    plt.close()
    
    # Explanation of each layer type
    st.subheader("Layer Types Explained")
    
    layer_explanations = {
        "Convolutional Layer (Conv2D)": {
            "Purpose": "Detects features like edges, corners, and textures",
            "How it works": "Applies learnable filters across the image to create feature maps",
            "Parameters": "Number of filters, filter size (kernel), activation function"
        },
        "Max Pooling Layer": {
            "Purpose": "Reduces spatial dimensions while preserving important features",
            "How it works": "Takes the maximum value in each pooling window",
            "Parameters": "Pool size (usually 2×2)"
        },
        "Flatten Layer": {
            "Purpose": "Converts 2D feature maps to 1D vector for dense layers",
            "How it works": "Reshapes multi-dimensional data into a single dimension",
            "Parameters": "None - just reshapes the data"
        },
        "Dense Layer": {
            "Purpose": "Learns complex patterns and makes final classification",
            "How it works": "Fully connected neurons that combine features",
            "Parameters": "Number of neurons, activation function"
        }
    }
    
    for layer_type, info in layer_explanations.items():
        with st.expander(layer_type):
            st.write(f"**Purpose:** {info['Purpose']}")
            st.write(f"**How it works:** {info['How it works']}")
            st.write(f"**Key Parameters:** {info['Parameters']}")

def create_feature_map_visualization(model, sample_image):
    """
    Create visualization of feature maps from convolutional layers.
    
    Args:
        model: Trained CNN model
        sample_image: Input image to visualize features for
        
    Returns:
        Matplotlib figure showing feature maps
    """
    # Get outputs from intermediate layers
    layer_outputs = [layer.output for layer in model.layers[:6]]  # First few conv layers
    activation_model = tf.keras.Model(inputs=model.input, outputs=layer_outputs)
    
    # Get activations
    activations = activation_model.predict(sample_image.reshape(1, 28, 28, 1))
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(sample_image.squeeze(), cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Feature maps from different layers
    layer_names = ['Conv2D_1', 'MaxPool_1', 'Conv2D_2', 'MaxPool_2', 'Conv2D_3']
    
    for i, (activation, name) in enumerate(zip(activations[1:], layer_names)):
        if i >= 5:  # Limit to available subplot positions
            break
            
        row = i // 3
        col = (i + 1) % 3
        
        # Show first feature map of the layer
        feature_map = activation[0, :, :, 0]  # First filter
        axes[row, col].imshow(feature_map, cmap='viridis')
        axes[row, col].set_title(f'{name}\nFirst Feature Map')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    return fig

def calculate_model_metrics(y_true, y_pred):
    """
    Calculate various classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary containing various metrics
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
