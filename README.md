# Traffic Speed Prediction using Spatial-Temporal Graph Neural Networks

A deep learning project for predicting traffic speeds on highway networks using Spatial-Temporal Graph Neural Networks (ST-GNN). This project uses the METR-LA dataset containing traffic data from Los Angeles highway sensors.

## 📊 Presentation

A PowerPoint presentation analyzing two research paper of my choice is available in the `Presentation/` directory. This presentation provides details as required about the selected research papers.

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage Workflow](#usage-workflow)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Contributing](#contributing)

## 🎯 Overview

This project implements a Spatial-Temporal Graph Neural Network to predict future traffic speeds based on historical data from highway sensors. The model captures both:
- **Spatial dependencies**: Relationships between different sensors/locations on the highway network
- **Temporal dependencies**: Time-series patterns in traffic flow

The project uses graph neural networks (GNN) combined with temporal modeling (GRU and Transformer architectures) to make accurate multi-step traffic predictions.

## 📊 Dataset

**METR-LA (Los Angeles Metropolitan Traffic Dataset)**
- **Source**: Traffic data from loop detectors on Los Angeles highways
- **Sensors**: 207 sensors across the highway network
- **Time Period**: 4 months of traffic data (March 2012 - June 2012)
- **Temporal Resolution**: 5-minute intervals
- **Total Records**: 34,272 time steps
- **Features**: Traffic speed measurements (mph/km/h)
- **Graph Structure**: Adjacency matrix representing spatial relationships between sensors

### Dataset Files
The following files are included in the `dataset/` directory:
- `METR-LA.h5`: Traffic speed time series data
- `adj_METR-LA.pkl`: Adjacency matrix for the sensor network graph

## 📁 Project Structure

```
traffic predictor/
├── dataset/                          # Dataset files
│   ├── METR-LA.h5
│   └── adj_METR-LA.pkl
├── Presentation/                     # Research paper presentation
│   └── *.pptx                        # PowerPoint presentation on GNN research papers
├── spatial_temporal_gnn/             # ST-GNN model implementation
│   ├── model.py                      # Main ST-GNN model
│   ├── modules.py                    # Neural network modules (S-GNN, GRU, Transformer)
│   ├── training.py                   # Training loops and utilities
│   ├── prediction.py                 # Prediction and visualization functions
│   └── metrics.py                    # Evaluation metrics (MAE, RMSE, MAPE)
├── utils/                            # Utility functions
│   ├── data_analysis.py              # Data exploration and visualization
│   ├── data_preparation_STGNN_implementation.py  # Data preparation for ST-GNN
│   ├── data_preprocessing.py         # Preprocessing and sliding window functions
│   ├── data_loaders.py               # PyTorch data loaders
│   └── seed.py                       # Random seed setting for reproducibility
├── checkpoints/                      # Model checkpoints (created during training)
├── EDA.ipynb                         # Exploratory Data Analysis notebook
├── data_preprocessing_&_model_training.ipynb  # Main training notebook
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

## 🔧 Requirements

- **Python Version**: 3.10
- **Key Dependencies**:
  - PyTorch 2.10.0
  - NumPy 2.2.6
  - Pandas 2.3.3
  - Matplotlib 3.10.8
  - h5py 3.15.1
  - scikit-learn 1.7.2
  - statsmodels 0.14.6

See `requirements.txt` for the complete list of dependencies.

## 🚀 Installation

1. **Clone the repository**
   ```bash
   cd "traffic predictor"
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Dataset is included**
   - The METR-LA dataset is already included in the `dataset/` directory
   - No additional download required

## 📝 Usage Workflow

### Step 1: Exploratory Data Analysis (EDA)

Start with the **`EDA.ipynb`** notebook to understand the dataset:

```bash
jupyter notebook EDA.ipynb
```

**What it does:**
- 📈 **Data Overview**: Examine dataset shape, dimensions, and basic statistics
- 🔍 **Missing Values**: Check for and handle missing data
- 📊 **Temporal Patterns**: Analyze traffic speed patterns over time
  - Daily patterns (rush hours, off-peak hours)
  - Weekly patterns (weekdays vs. weekends)
  - Seasonal trends
- 🌐 **Spatial Analysis**: Explore relationships between different sensors
- 📉 **Autocorrelation**: Study temporal correlations in the data
- 🎨 **Visualizations**: Generate plots for data understanding
  - Time series plots
  - Speed distribution histograms
  - Correlation heatmaps
  - Daily speed variation plots

**Key Insights from EDA:**
- Identify peak traffic hours
- Understand sensor network structure
- Detect anomalies and outliers
- Determine appropriate preprocessing steps

### Step 2: Data Preprocessing & Model Training

After understanding the data, proceed to **`data_preprocessing_&_model_training.ipynb`**:

```bash
jupyter notebook data_preprocessing_&_model_training.ipynb
```

**What it does:**

1. **Data Preparation**
   - Load and preprocess the METR-LA dataset
   - Create sliding windows for time series sequences
   - Split data into train/validation/test sets (typical split: 70/10/20)
   - Normalize features using Z-score standardization

2. **Model Configuration**
   - Define model hyperparameters:
     - Number of input timesteps (e.g., 12 steps = 1 hour)
     - Number of output timesteps (e.g., 12 steps = 1 hour ahead)
     - Hidden dimensions
     - Number of GNN layers
     - Attention heads
   - Set training parameters (learning rate, batch size, epochs)

3. **Model Training**
   - Initialize the ST-GNN model
   - Train with backpropagation and optimization
   - Monitor training/validation loss
   - Save model checkpoints
   - Early stopping based on validation performance

4. **Model Evaluation**
   - Evaluate on test set
   - Calculate metrics:
     - **MAE** (Mean Absolute Error)
     - **RMSE** (Root Mean Squared Error)
     - **MAPE** (Mean Absolute Percentage Error)
   - Visualize predictions vs. ground truth
   - Analyze prediction errors

5. **Results Visualization**
   - Plot training history (loss curves)
   - Compare predicted vs. actual traffic speeds
   - Visualize spatial-temporal predictions
   - Generate performance comparison plots

## 🧠 Model Architecture

The **Spatial-Temporal Graph Neural Network (ST-GNN)** consists of:

### Components

1. **Spatial-GNN (S-GNN)**
   - Captures spatial dependencies between sensors
   - Uses graph convolution operations
   - Learns relationships in the sensor network topology
   - Adjacency matrix defines the graph structure

2. **Temporal Module**
   - **GRU (Gated Recurrent Unit)**: Captures short-term temporal dependencies
   - **Transformer with Multi-Head Attention**: Captures long-range temporal patterns
   - **Positional Encoding**: Maintains temporal order information

3. **Encoder-Decoder Structure**
   - **Encoder**: Projects input features to hidden representation
   - **Multiple ST-GNN Blocks**: Stack of spatial-temporal layers
   - **Prediction Head**: Projects hidden states to output predictions

### Key Features

- **Multi-step Prediction**: Predicts multiple future timesteps simultaneously
- **Attention Mechanism**: Identifies important temporal patterns
- **Graph-based Learning**: Explicitly models sensor network structure
- **Residual Connections**: Improves gradient flow and training stability

### Input/Output

- **Input Shape**: `(batch_size, n_timesteps_in, n_sensors, n_features)`
- **Output Shape**: `(batch_size, n_timesteps_out, n_sensors, n_features)`
- **Example**: Predict next 1 hour (12 steps) based on past 1 hour (12 steps)

## 📈 Results

The model is evaluated using standard traffic prediction metrics:

- **MAE (Mean Absolute Error)**: Average absolute difference in speed
- **RMSE (Root Mean Squared Error)**: Penalizes larger errors more heavily
- **MAPE (Mean Absolute Percentage Error)**: Percentage-based error metric

**Typical Performance:**
- Lower MAE/RMSE indicates better prediction accuracy
- Results vary based on:
  - Prediction horizon (shorter horizons are generally easier)
  - Time of day (rush hours are more challenging)
  - Sensor location (highway vs. arterial roads)

## 🔄 Reproducibility

To ensure reproducible results:
```python
from utils.seed import set_random_seed
set_random_seed(42)  # Set seed before training
```

## 💾 Model Checkpoints

Model checkpoints are saved in the `checkpoints/` directory:
- Saved after each epoch or based on validation performance
- Can be loaded for inference or continued training
- Include model weights and optimizer state

## 🛠️ Customization

### Modify Model Hyperparameters

In `data_preprocessing_&_model_training.ipynb`:
```python
# Adjust these parameters
N_IN_TIMESTEPS = 12      # Input sequence length
N_OUT_TIMESTEPS = 12     # Prediction horizon
N_HIDDEN_FEATURES = 64   # Hidden dimension
N_LAYERS = 3             # Number of ST-GNN layers
BATCH_SIZE = 32          # Training batch size
LEARNING_RATE = 0.001    # Learning rate
```

### Sliding Window Configuration

In `utils/data_preprocessing.py`:
```python
# Non-overlapping windows
x, y, x_time, y_time = get_dataset_by_sliding_window(
    dataset, time_dataset, 
    x_stepsize=12, 
    y_stepsize=12, 
    overlapping=False  # Change to True for overlapping windows
)
```

## 🎓 References

- **ST-GNN Research Paper**: [Traffic Flow Prediction via Spatial Temporal Graph Neural Network](https://dl.acm.org/doi/10.1145/3366423.3380186) - The research paper that this ST-GNN implementation is derived from
- **DCRNN Paper**: Li et al., "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting"
- **Dataset**: [DCRNN GitHub Repository](https://github.com/liyaguang/DCRNN)
- **Graph Neural Networks**: Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks"

## 📄 License

This project is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to:
- Report bugs or issues
- Suggest new features or improvements
- Submit pull requests

## 📧 Contact

For questions or collaboration opportunities, please open an issue in the repository.

---

Happy Predicting! 🚗📊
