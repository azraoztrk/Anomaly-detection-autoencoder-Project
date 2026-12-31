# Anomaly Detection Using Autoencoder

A simple anomaly detection project built with Python and PyTorch, using an Autoencoder neural network to identify unusual patterns in sensor data.

## Overview

In many systems, sensor data is continuously collected to monitor operating conditions. Detecting unusual values or patterns can help identify potential problems before they become more serious.

The goal of this project is to explore how an Autoencoder can be used for anomaly detection. The model learns to reconstruct normal data patterns. When an input differs from the patterns learned during training, its reconstruction error may become higher, indicating a potential anomaly.

The project uses three sensor-related features: Temperature, Pressure, and Vibration. At this stage, the dataset is synthetically generated to demonstrate the complete anomaly detection workflow.

## How It Works

The workflow starts by generating a dataset and splitting it into training and validation sets. The features are then standardized using `StandardScaler`, fitted only on the training data.

A PyTorch Autoencoder is trained to reconstruct the input data. After training, the reconstruction errors of the validation samples are calculated. The 95th percentile of these errors is used as the anomaly detection threshold.

New samples are passed through the trained model. Their reconstruction errors are compared with the threshold: samples with errors above the threshold are classified as anomalies, while the others are classified as normal.

## Model Architecture

The Autoencoder consists of an encoder and a decoder:

- **Encoder:** 3 → 4 → 2
- **Decoder:** 2 → 4 → 3

The encoder compresses the input into a smaller latent representation, while the decoder attempts to reconstruct the original input from this representation.

The model uses ReLU activation functions, Mean Squared Error (MSE) as the loss function, and the Adam optimizer.

## Training and Evaluation

The model is trained for 500 epochs with a learning rate of 0.01.

Its performance is evaluated using a small synthetic test set containing normal and anomalous examples. The evaluation includes Precision, Recall, F1-Score, and a Confusion Matrix.

These metrics provide an initial demonstration of the detection process. Since the dataset and test examples are synthetic and limited in size, the results should not be interpreted as evidence of real-world performance.

## Results

The following visualizations show the model's training process and anomaly detection results.

### Training Loss

This plot shows how the reconstruction loss changes during training.

<img width="736" height="460" alt="Autoencoder training loss" src="https://github.com/user-attachments/assets/5bba6865-cbe3-43e2-8689-689a24474915" />


### Reconstruction Errors

This plot compares the reconstruction errors of test samples with the selected anomaly threshold. Samples above the threshold are classified as potential anomalies.

<img width="726" height="466" alt="Anomaly detection results" src="https://github.com/user-attachments/assets/c7ad91f2-a322-4680-a835-f505bd64eed1" />


## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Project Structure

```text
anomaly-detection-autoencoder/
├── data/
├── src/
│   ├── preprocessing.py
│   └── autoencoder.py
├── results/
│   ├── training_loss.png
│   └── reconstruction_errors.png
├── main.py
├── test_environment.py
├── requirements.txt
└── README.md
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/azraoztrk/Anomaly-detection-autoencoder-Project.git
cd Anomaly-detection-autoencoder-Project
```

Create and activate a virtual environment, then install the required dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

## Potential Applications

Autoencoder-based anomaly detection can be useful in areas where unusual patterns need to be identified in collected data. Potential application areas include:

- **Predictive maintenance:** Identifying unusual sensor patterns that may indicate equipment issues.
- **Industrial monitoring:** Monitoring temperature, pressure, and vibration measurements.
- **System monitoring:** Detecting unexpected patterns in system metrics and operational data.

These are potential application areas of the approach, rather than applications already implemented or tested in this project.
