import sys, os, shutil, traceback
from wasteDetection.pipeline.training_pipeline import TrainPipeline
from wasteDetection.utils.main_utils import decodeImage, encodeImageIntoBase64
from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS, cross_origin
from wasteDetection.constant.application import APP_HOST, APP_PORT


app = Flask(__name__)
CORS(app)

# Module-level filename (was inside if __name__=="__main__" — inaccessible from routes)
INPUT_FILENAME = "inputImage.jpg"


@app.route("/train")
def trainRoute():
    obj = TrainPipeline()
    obj.run_pipeline()
    return "Training Successfull!!"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=['POST', 'GET'])
@cross_origin()
def predictRoute():
    try:
        image = request.json['image']
        decodeImage(image, INPUT_FILENAME)

        os.system("cd yolov5/ && python detect.py --weights best.pt --img 416 --conf 0.5 --source ../data/inputImage.jpg --exist-ok")

        result_path = "yolov5/runs/detect/exp/inputImage.jpg"

        # Verify output file exists before trying to read it
        if not os.path.exists(result_path):
            print(f"[ERROR] Result image not found at: {os.path.abspath(result_path)}")
            return jsonify({"error": "Detection output file not found. Check YOLOv5 ran correctly."}), 500

        opencodedbase64 = encodeImageIntoBase64(result_path)
        result = {"image": opencodedbase64.decode('utf-8')}
        shutil.rmtree("yolov5/runs", ignore_errors=True)

    except ValueError as val:
        print(f"[ERROR] ValueError: {val}")
        return Response("Value not found inside json data")
    except KeyError as ke:
        print(f"[ERROR] KeyError: {ke}")
        return Response("Key value error: incorrect key passed")
    except Exception as e:
        print(f"[ERROR] Unhandled exception in /predict:")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    return jsonify(result)


@app.route("/live", methods=['GET'])
@cross_origin()
def predictLive():
    try:
        os.system("cd yolov5/ && python detect.py --weights best.pt --img 416 --conf 0.5 --source 0 --exist-ok")
        shutil.rmtree("yolov5/runs", ignore_errors=True)
        return "Camera starting!!"
    except ValueError as val:
        print(f"[ERROR] ValueError: {val}")
        return Response("Value not found inside json data")


if __name__ == "__main__":
    app.run(host=APP_HOST, port=APP_PORT)
