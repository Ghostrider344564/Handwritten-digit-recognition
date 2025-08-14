# Overview

This is a Handwritten Digit Recognition application built with Streamlit that provides an interactive interface for training, evaluating, and testing a Convolutional Neural Network (CNN) on the MNIST dataset. The application allows users to draw digits on a canvas and get real-time predictions, explore the MNIST dataset, visualize the CNN architecture, monitor training progress, and evaluate model performance.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Streamlit Framework**: Web-based interface with multi-page navigation using sidebar selectbox
- **Interactive Canvas**: Streamlit-drawable-canvas component for real-time digit drawing and recognition
- **Visualization Components**: Matplotlib and Seaborn for data visualization, charts, and model performance metrics
- **Session State Management**: Streamlit session state to persist model training status, history, and accuracy across page interactions

### Machine Learning Architecture
- **CNN Model Structure**: Three-layer convolutional neural network with MaxPooling layers followed by dense layers
  - First Conv Block: 32 filters (3x3) + MaxPooling (2x2)
  - Second Conv Block: 64 filters (3x3) + MaxPooling (2x2)  
  - Third Conv Block: 64 filters (3x3)
  - Dense Layers: 64 neurons + 10 output neurons (softmax)
- **Model Compilation**: Adam optimizer with sparse categorical crossentropy loss
- **Image Preprocessing Pipeline**: Canvas image conversion, grayscale transformation, resizing to 28x28, normalization, and Gaussian blur smoothing

### Data Processing Architecture
- **Dataset Loading**: MNIST dataset integration through TensorFlow/Keras
- **Image Preprocessing**: OpenCV and PIL for image manipulation and format conversion
- **Data Caching**: Streamlit caching decorator for efficient data loading and reuse
- **Real-time Processing**: Canvas data to model input pipeline with validation and error handling

### Application Structure
- **Modular Design**: Separate modules for model definition (model.py), utility functions (utils.py), and main application (app.py)
- **Page-based Navigation**: Multi-section interface including Interactive Recognition, Dataset Explorer, CNN Architecture, Model Training, and Model Evaluation
- **State Persistence**: Training history, model weights, and evaluation metrics maintained across user sessions

## External Dependencies

### Core Frameworks
- **Streamlit**: Web application framework for the user interface
- **TensorFlow/Keras**: Deep learning framework for CNN model implementation and MNIST dataset access

### Data Processing Libraries
- **NumPy**: Numerical computing for array operations and data manipulation
- **Pandas**: Data analysis and manipulation for dataset handling
- **OpenCV**: Computer vision library for image preprocessing and transformation
- **PIL (Pillow)**: Image processing for format conversion and basic operations

### Visualization Libraries
- **Matplotlib**: Primary plotting library for charts, graphs, and model visualization
- **Seaborn**: Statistical visualization for enhanced data exploration and presentation

### Interactive Components
- **streamlit-drawable-canvas**: Third-party Streamlit component for drawing interface and real-time canvas interaction

### Dataset Integration
- **MNIST Dataset**: Accessed through TensorFlow/Keras datasets API for training and testing data