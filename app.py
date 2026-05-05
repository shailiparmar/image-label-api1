from flask import Flask, request, jsonify
from google.cloud import vision

app = Flask(__name__)

@app.route('/')
def home():
    return "Image Labelling API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    content = file.read()

    client = vision.ImageAnnotatorClient()
    image = vision.Image(content=content)
    response = client.label_detection(image=image)

    labels = [label.description for label in response.label_annotations]

    return jsonify({"labels": labels})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)