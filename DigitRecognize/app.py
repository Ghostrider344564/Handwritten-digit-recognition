import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
import cv2
import seaborn as sns
from model import CNNModel, load_and_preprocess_data
from utils import preprocess_canvas_image, display_model_architecture

# Set page config
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="wide"
)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'training_history' not in st.session_state:
    st.session_state.training_history = None
if 'test_accuracy' not in st.session_state:
    st.session_state.test_accuracy = None

def main():
    st.title("🔢 Handwritten Digit Recognition with CNN")
    st.markdown("An interactive application to recognize handwritten digits using a Convolutional Neural Network trained on the MNIST dataset.")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a section:",
        ["🎨 Interactive Recognition", "📊 MNIST Dataset Explorer", "🧠 CNN Architecture", "📈 Model Training", "📋 Model Evaluation"]
    )
    
    # Load data once
    @st.cache_data
    def load_data():
        return load_and_preprocess_data()
    
    (x_train, y_train), (x_test, y_test) = load_data()
    
    if page == "🎨 Interactive Recognition":
        interactive_recognition_page()
    elif page == "📊 MNIST Dataset Explorer":
        dataset_explorer_page(x_train, y_train, x_test, y_test)
    elif page == "🧠 CNN Architecture":
        cnn_architecture_page()
    elif page == "📈 Model Training":
        model_training_page(x_train, y_train, x_test, y_test)
    elif page == "📋 Model Evaluation":
        model_evaluation_page(x_test, y_test)

def interactive_recognition_page():
    st.header("🎨 Draw and Recognize Digits")
    st.markdown("Draw a digit in the canvas below and see the CNN's prediction in real-time!")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Drawing Canvas")
        
        # Canvas for drawing
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0.0)",
            stroke_width=15,
            stroke_color="white",
            background_color="black",
            background_image=None,
            update_streamlit=True,
            height=280,
            width=280,
            drawing_mode="freedraw",
            point_display_radius=0,
            key="canvas",
        )
        
        # Clear canvas button
        if st.button("Clear Canvas"):
            st.rerun()
    
    with col2:
        st.subheader("Prediction Results")
        
        if canvas_result.image_data is not None and st.session_state.model_trained:
            # Process the canvas image
            processed_image = preprocess_canvas_image(canvas_result.image_data)
            
            if processed_image is not None:
                # Make prediction
                prediction = st.session_state.model.predict(processed_image.reshape(1, 28, 28, 1))
                predicted_digit = np.argmax(prediction[0])
                confidence = np.max(prediction[0]) * 100
                
                # Display results
                st.metric("Predicted Digit", str(predicted_digit), f"{confidence:.1f}% confidence")
                
                # Show processed image
                st.subheader("Processed Image (28x28)")
                fig, ax = plt.subplots(1, 1, figsize=(3, 3))
                ax.imshow(processed_image.squeeze(), cmap='gray')
                ax.axis('off')
                st.pyplot(fig)
                plt.close()
                
                # Show confidence for all digits
                st.subheader("Confidence for All Digits")
                confidence_df = pd.DataFrame({
                    'Digit': range(10),
                    'Confidence': prediction[0] * 100
                })
                
                fig, ax = plt.subplots(figsize=(10, 4))
                bars = ax.bar(confidence_df['Digit'], confidence_df['Confidence'], 
                            color=['red' if i == predicted_digit else 'lightblue' for i in range(10)])
                ax.set_xlabel('Digit')
                ax.set_ylabel('Confidence (%)')
                ax.set_title('Prediction Confidence for Each Digit')
                ax.set_xticks(range(10))
                
                # Highlight the predicted digit
                bars[predicted_digit].set_color('red')
                
                st.pyplot(fig)
                plt.close()
            else:
                st.info("Draw something on the canvas to see predictions!")
        else:
            if not st.session_state.model_trained:
                st.warning("Please train the model first in the 'Model Training' section!")
            else:
                st.info("Draw a digit on the canvas to see the prediction!")

def dataset_explorer_page(x_train, y_train, x_test, y_test):
    st.header("📊 MNIST Dataset Explorer")
    st.markdown("Explore the famous MNIST handwritten digits dataset used to train our CNN model.")
    
    # Dataset statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Training Samples", f"{len(x_train):,}")
    with col2:
        st.metric("Test Samples", f"{len(x_test):,}")
    with col3:
        st.metric("Image Size", "28×28 pixels")
    with col4:
        st.metric("Classes", "10 (digits 0-9)")
    
    # Class distribution
    st.subheader("Class Distribution")
    train_counts = np.bincount(y_train)
    test_counts = np.bincount(y_test)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.bar(range(10), train_counts, color='skyblue')
    ax1.set_title('Training Set Distribution')
    ax1.set_xlabel('Digit')
    ax1.set_ylabel('Count')
    ax1.set_xticks(range(10))
    
    ax2.bar(range(10), test_counts, color='lightcoral')
    ax2.set_title('Test Set Distribution')
    ax2.set_xlabel('Digit')
    ax2.set_ylabel('Count')
    ax2.set_xticks(range(10))
    
    st.pyplot(fig)
    plt.close()
    
    # Sample images
    st.subheader("Sample Images from Dataset")
    
    col1, col2 = st.columns(2)
    
    with col1:
        digit_to_show = st.selectbox("Select digit to display samples:", range(10))
        num_samples = st.slider("Number of samples to show:", 1, 25, 9)
    
    with col2:
        # Find indices for the selected digit
        digit_indices = np.where(y_train == digit_to_show)[0]
        selected_indices = np.random.choice(digit_indices, min(num_samples, len(digit_indices)), replace=False)
        
        # Calculate grid size
        cols = int(np.ceil(np.sqrt(num_samples)))
        rows = int(np.ceil(num_samples / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=(8, 8))
        if rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for i in range(num_samples):
            row = i // cols
            col = i % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            ax.imshow(x_train[selected_indices[i]], cmap='gray')
            ax.set_title(f'Label: {y_train[selected_indices[i]]}')
            ax.axis('off')
        
        # Hide empty subplots
        for i in range(num_samples, rows * cols):
            row = i // cols
            col = i % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            ax.axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

def cnn_architecture_page():
    st.header("🧠 CNN Architecture")
    st.markdown("Learn about the Convolutional Neural Network architecture used for digit recognition.")
    
    # CNN explanation
    st.subheader("What is a CNN?")
    st.markdown("""
    A **Convolutional Neural Network (CNN)** is a type of deep learning model particularly effective for image recognition tasks. 
    CNNs use specialized layers that can detect features like edges, textures, and patterns in images.
    
    **Key Components:**
    - **Convolutional Layers**: Apply filters to detect features
    - **Pooling Layers**: Reduce spatial dimensions while preserving important information
    - **Dense Layers**: Traditional neural network layers for final classification
    """)
    
    # Display model architecture
    display_model_architecture()
    
    # CNN layers explanation
    st.subheader("Layer-by-Layer Breakdown")
    
    layers_info = [
        {
            "Layer Type": "Conv2D",
            "Parameters": "32 filters, 3×3 kernel",
            "Output Shape": "(26, 26, 32)",
            "Purpose": "Extract low-level features like edges"
        },
        {
            "Layer Type": "MaxPooling2D",
            "Parameters": "2×2 pool size",
            "Output Shape": "(13, 13, 32)",
            "Purpose": "Reduce spatial dimensions by half"
        },
        {
            "Layer Type": "Conv2D",
            "Parameters": "64 filters, 3×3 kernel",
            "Output Shape": "(11, 11, 64)",
            "Purpose": "Extract higher-level features"
        },
        {
            "Layer Type": "MaxPooling2D",
            "Parameters": "2×2 pool size",
            "Output Shape": "(5, 5, 64)",
            "Purpose": "Further dimensionality reduction"
        },
        {
            "Layer Type": "Conv2D",
            "Parameters": "64 filters, 3×3 kernel",
            "Output Shape": "(3, 3, 64)",
            "Purpose": "Extract complex patterns"
        },
        {
            "Layer Type": "Flatten",
            "Parameters": "None",
            "Output Shape": "(576,)",
            "Purpose": "Convert 2D features to 1D vector"
        },
        {
            "Layer Type": "Dense",
            "Parameters": "64 neurons, ReLU",
            "Output Shape": "(64,)",
            "Purpose": "Learn non-linear combinations"
        },
        {
            "Layer Type": "Dense",
            "Parameters": "10 neurons, Softmax",
            "Output Shape": "(10,)",
            "Purpose": "Output probabilities for 10 classes"
        }
    ]
    
    df = pd.DataFrame(layers_info)
    st.dataframe(df, use_container_width=True)
    
    # Feature visualization explanation
    st.subheader("How CNNs Process Images")
    st.markdown("""
    1. **Input**: 28×28 grayscale image of a handwritten digit
    2. **Convolution**: Filters detect edges, curves, and basic shapes
    3. **Pooling**: Reduces image size while keeping important features
    4. **Deep Layers**: Combine basic features to recognize complex patterns
    5. **Classification**: Final layers determine which digit (0-9) the image represents
    
    The beauty of CNNs is that they automatically learn what features are important for classification!
    """)

def model_training_page(x_train, y_train, x_test, y_test):
    st.header("📈 Model Training")
    st.markdown("Train the CNN model and visualize the training process.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Training Parameters")
        
        epochs = st.slider("Number of Epochs", 1, 20, 5)
        batch_size = st.selectbox("Batch Size", [32, 64, 128], index=1)
        
        if st.button("Train Model", type="primary"):
            # Initialize and train model
            with st.spinner("Training model... This may take a few minutes."):
                model = CNNModel()
                
                # Create progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Custom callback to update progress
                class StreamlitCallback(tf.keras.callbacks.Callback):
                    def on_epoch_end(self, epoch, logs=None):
                        progress = (epoch + 1) / epochs
                        progress_bar.progress(progress)
                        status_text.text(f'Epoch {epoch + 1}/{epochs} - Loss: {logs["loss"]:.4f} - Accuracy: {logs["accuracy"]:.4f}')
                
                # Train the model
                history = model.train(x_train, y_train, x_test, y_test, epochs, batch_size, [StreamlitCallback()])
                
                # Save to session state
                st.session_state.model = model.model
                st.session_state.model_trained = True
                st.session_state.training_history = history.history
                
                # Evaluate on test set
                test_loss, test_accuracy = model.model.evaluate(x_test, y_test, verbose=0)
                st.session_state.test_accuracy = test_accuracy
                
                progress_bar.progress(1.0)
                status_text.text(f'Training completed! Test Accuracy: {test_accuracy:.4f}')
                
                st.success(f"Model trained successfully! Test Accuracy: {test_accuracy:.4f}")
    
    with col2:
        st.subheader("Training Progress")
        
        if st.session_state.training_history is not None:
            history = st.session_state.training_history
            
            # Plot training curves
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            # Accuracy plot
            ax1.plot(history['accuracy'], label='Training Accuracy', marker='o')
            ax1.plot(history['val_accuracy'], label='Validation Accuracy', marker='s')
            ax1.set_title('Model Accuracy')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Accuracy')
            ax1.legend()
            ax1.grid(True)
            
            # Loss plot
            ax2.plot(history['loss'], label='Training Loss', marker='o')
            ax2.plot(history['val_loss'], label='Validation Loss', marker='s')
            ax2.set_title('Model Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            # Training summary
            st.subheader("Training Summary")
            final_train_acc = history['accuracy'][-1]
            final_val_acc = history['val_accuracy'][-1]
            final_train_loss = history['loss'][-1]
            final_val_loss = history['val_loss'][-1]
            
            col3, col4, col5, col6 = st.columns(4)
            with col3:
                st.metric("Final Training Accuracy", f"{final_train_acc:.4f}")
            with col4:
                st.metric("Final Validation Accuracy", f"{final_val_acc:.4f}")
            with col5:
                st.metric("Final Training Loss", f"{final_train_loss:.4f}")
            with col6:
                st.metric("Final Validation Loss", f"{final_val_loss:.4f}")
        else:
            st.info("Train the model to see training progress and metrics.")
    
    # Model status
    if st.session_state.model_trained:
        st.success("✅ Model is trained and ready for predictions!")
    else:
        st.warning("⚠️ Model not trained yet. Click 'Train Model' to start training.")

def model_evaluation_page(x_test, y_test):
    st.header("📋 Model Evaluation")
    st.markdown("Comprehensive evaluation of the trained CNN model performance.")
    
    if not st.session_state.model_trained:
        st.warning("Please train the model first in the 'Model Training' section!")
        return
    
    # Overall performance metrics
    st.subheader("Overall Performance")
    
    col1, col2, col3 = st.columns(3)
    
    # Make predictions
    y_pred = st.session_state.model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Calculate metrics
    test_accuracy = st.session_state.test_accuracy
    test_loss = st.session_state.model.evaluate(x_test, y_test, verbose=0)[0]
    
    with col1:
        st.metric("Test Accuracy", f"{test_accuracy:.4f}")
    with col2:
        st.metric("Test Loss", f"{test_loss:.4f}")
    with col3:
        st.metric("Total Test Samples", f"{len(x_test):,}")
    
    # Confusion Matrix
    st.subheader("Confusion Matrix")
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_test, y_pred_classes)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    st.pyplot(fig)
    plt.close()
    
    # Per-class performance
    st.subheader("Per-Class Performance")
    
    from sklearn.metrics import classification_report
    report = classification_report(y_test, y_pred_classes, output_dict=True)
    
    class_metrics = []
    for digit in range(10):
        metrics = report[str(digit)]
        class_metrics.append({
            'Digit': digit,
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1-score'],
            'Support': metrics['support']
        })
    
    df_metrics = pd.DataFrame(class_metrics)
    st.dataframe(df_metrics, use_container_width=True)
    
    # Visualization of per-class accuracy
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(df_metrics['Digit'], df_metrics['F1-Score'], color='skyblue')
    ax.set_xlabel('Digit')
    ax.set_ylabel('F1-Score')
    ax.set_title('F1-Score per Digit Class')
    ax.set_xticks(range(10))
    ax.set_ylim(0, 1)
    
    # Add value labels on bars
    for i, v in enumerate(df_metrics['F1-Score']):
        ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    st.pyplot(fig)
    plt.close()
    
    # Sample predictions
    st.subheader("Sample Predictions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        show_correct = st.checkbox("Show correctly classified samples", True)
        show_incorrect = st.checkbox("Show incorrectly classified samples", True)
        num_samples = st.slider("Number of samples to show:", 1, 20, 10)
    
    with col2:
        # Get correct and incorrect predictions
        correct_mask = y_test == y_pred_classes
        incorrect_mask = ~correct_mask
        
        samples_to_show = []
        
        if show_correct and np.sum(correct_mask) > 0:
            correct_indices = np.where(correct_mask)[0]
            n_correct = min(num_samples // 2 if show_incorrect else num_samples, len(correct_indices))
            samples_to_show.extend(np.random.choice(correct_indices, n_correct, replace=False))
        
        if show_incorrect and np.sum(incorrect_mask) > 0:
            incorrect_indices = np.where(incorrect_mask)[0]
            n_incorrect = min(num_samples - len(samples_to_show), len(incorrect_indices))
            if n_incorrect > 0:
                samples_to_show.extend(np.random.choice(incorrect_indices, n_incorrect, replace=False))
        
        if samples_to_show:
            # Calculate grid size
            cols = min(5, len(samples_to_show))
            rows = (len(samples_to_show) + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
            if rows == 1:
                axes = axes.reshape(1, -1) if cols > 1 else [axes]
            elif cols == 1:
                axes = axes.reshape(-1, 1)
            
            for i, idx in enumerate(samples_to_show):
                row = i // cols
                col = i % cols
                ax = axes[row][col] if rows > 1 else axes[col]
                
                ax.imshow(x_test[idx], cmap='gray')
                
                true_label = y_test[idx]
                pred_label = y_pred_classes[idx]
                confidence = np.max(y_pred[idx]) * 100
                
                if true_label == pred_label:
                    color = 'green'
                    title = f'✓ True: {true_label}, Pred: {pred_label}\nConf: {confidence:.1f}%'
                else:
                    color = 'red'
                    title = f'✗ True: {true_label}, Pred: {pred_label}\nConf: {confidence:.1f}%'
                
                ax.set_title(title, color=color, fontsize=8)
                ax.axis('off')
            
            # Hide empty subplots
            for i in range(len(samples_to_show), rows * cols):
                row = i // cols
                col = i % cols
                ax = axes[row][col] if rows > 1 else axes[col]
                ax.axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("No samples to display with current settings.")

if __name__ == "__main__":
    main()
