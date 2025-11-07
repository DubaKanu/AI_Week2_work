from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

app = Flask(__name__)

# Load trained model
MODEL_PATH = 'waste_classifier_mobilenetv2.h5'
model = load_model(MODEL_PATH)

# Define the classes (match exactly with your training)
classes = ['glass', 'metal', 'organic', 'paper', 'plastic']
