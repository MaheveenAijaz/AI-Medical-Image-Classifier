# AI Medical Image Classifier

A deep learning-based web application that analyzes chest X-ray images and predicts whether a patient shows signs of Pneumonia.

## Features

* Upload chest X-ray images through a simple web interface
* Deep learning image classification using TensorFlow/Keras
* Detects Normal and Pneumonia cases
* Displays prediction results with confidence score
* Interactive web application built using Streamlit

## Tech Stack

* Python
* TensorFlow
* Keras
* Streamlit
* NumPy
* Pillow

## Project Structure

```
AI-Medical-Image-Classifier/
│
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
└── dataset/
```

## Installation

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train.py
```

## Run the Web Application

```bash
streamlit run app.py
```

## Model Output

The application classifies chest X-ray images into:

* Normal
* Pneumonia

and displays the prediction confidence score.

## Future Improvements

* Multi-disease detection
* Improved CNN architecture
* Cloud deployment
* Explainable AI visualizations

## Author

Maheveen Aijaz
