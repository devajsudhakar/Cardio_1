from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import joblib
import numpy as np
from keras.layers import TFSMLayer
from PIL import Image
import io
import re
import uvicorn

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

best_stack_model = joblib.load('cvd_stacked_model.joblib')
stack_scaler = joblib.load('cvd_scaler.joblib')
mri_model = TFSMLayer('best_myocarditis_model_savedmodel', call_endpoint="serving_default")
ecg_model = TFSMLayer('best_ecg_model', call_endpoint="serving_default")
ecg_img_model = TFSMLayer('ecg_image_model', call_endpoint="serving_default")


def process_image(img_bytes, target_size=(224, 224), color_mode='RGB', num_channels=3):
    img = Image.open(io.BytesIO(img_bytes)).convert(color_mode)
    img = img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.reshape((1, target_size[0], target_size[1], num_channels))
    return arr

def is_valid_file(upload_obj):
    return (upload_obj is not None) and (getattr(upload_obj, "filename", None) not in [None, ""])

@app.post("/predict-risk/")
async def predict_risk(
    age: Optional[int] = Form(None),
    gender: Optional[str] = Form(None),
    height: Optional[int] = Form(None),
    weight: Optional[int] = Form(None),
    systolic: Optional[int] = Form(None),
    diastolic: Optional[int] = Form(None),
    cholesterol: Optional[float] = Form(None),
    glucose: Optional[float] = Form(None),
    smoking: Optional[bool] = Form(None),
    alcohol: Optional[bool] = Form(None),
    active: Optional[bool] = Form(None),
    mri_file: Optional[UploadFile] = File(None),
    ecg_sequence: Optional[str] = Form(None),
    ecg_image_file: Optional[UploadFile] = File(None)
):
    result = {}

    # Cholesterol category conversion
    if cholesterol is not None and cholesterol != "":
        try:
            chol_val = float(cholesterol)
            if chol_val < 200:
                cholesterol_category = 1
            elif 200 <= chol_val < 240:
                cholesterol_category = 2
            else:
                cholesterol_category = 3
        except Exception:
            cholesterol_category = 0
    else:
        cholesterol_category = 0

    # Glucose category conversion
    if glucose is not None and glucose != "":
        try:
            glucose_val = float(glucose)
            if glucose_val < 100:
                glucose_category = 1
            elif 100 <= glucose_val < 126:
                glucose_category = 2
            else:
                glucose_category = 3
        except Exception:
            glucose_category = 0
    else:
        glucose_category = 0

    # STACKED MODEL (with scaling)
    try:
        inputs = [
            height, weight, systolic, diastolic, cholesterol, glucose,
            bool(smoking) if smoking is not None else False,
            bool(alcohol) if alcohol is not None else False,
            bool(active) if active is not None else False
        ]
        valid_tabular_count = sum([(x not in [None, '', 0, False]) for x in inputs])
        if valid_tabular_count >= 6:
            age_in_days = (age * 365) if age is not None else 0
            gender_code = 1 if gender and gender.lower() == "female" else 2
            features = np.array([
                age_in_days,
                gender_code,
                height or 0,
                weight or 0,
                systolic or 0,
                diastolic or 0,
                cholesterol_category,
                glucose_category,
                int(bool(smoking) if smoking is not None else 0),
                int(bool(alcohol) if alcohol is not None else 0),
                int(bool(active) if active is not None else 0)
            ])
            scaled_features = stack_scaler.transform(features.reshape(1, -1))
            stack_pred = int(best_stack_model.predict(scaled_features)[0])
            result["stack_classification"] = (
                "Cardio disease detected" if stack_pred == 1 else "No cardio disease"
            )
    except Exception as e:
        result["stack_model_status"] = "error"
        result["stack_model_message"] = f"Stack model error: {str(e)}"

    # MRI IMAGE MODEL
    try:
        if is_valid_file(mri_file):
            mri_bytes = await mri_file.read()
            img = Image.open(io.BytesIO(mri_bytes)).convert('L').resize((128, 128))
            mri_arr = np.array(img, dtype=np.float32) / 255.0
            mri_arr = mri_arr.reshape((1, 128, 128, 1))
            mri_output = mri_model(mri_arr)
            if isinstance(mri_output, dict):
                output_value = next(iter(mri_output.values()))
            else:
                output_value = mri_output
            output_np = np.array(output_value)
            if output_np.shape == ():
                mri_pred = float(output_np)
            elif len(output_np.shape) == 1:
                mri_pred = float(output_np[0])
            elif len(output_np.shape) == 2:
                mri_pred = float(output_np[0, 0])
            else:
                mri_pred = None
            if mri_pred is not None:
                mri_label = "healthy" if mri_pred < 0.5 else "sick"
                result["mri_classification"] = mri_label
                if mri_label == "sick":
                    result["message"] = "You have myocarditis disease"
    except Exception as e:
        result["mri_model_status"] = "error"
        result["mri_model_message"] = f"MRI model error: {str(e)}"

    # ECG SEQUENCE MODEL
    try:
        if ecg_sequence is not None and ecg_sequence.strip() != "":
            vals = re.split(r'[,\s]+', ecg_sequence.strip())
            ecg_values = []
            for x in vals:
                try:
                    ecg_values.append(float(x))
                except Exception:
                    if x != "":
                        result["ecg_error"] = f"Non-numeric or invalid value found in ECG sequence: '{x}'"
            if len(ecg_values) != 187:
                result["ecg_error"] = "ECG sequence must have exactly 187 valid numeric values."
            else:
                ecg_input = np.array(ecg_values, dtype=np.float32).reshape(1, 187, 1)
                # Normalize the ECG sequence as in training!
                mu = ecg_input.mean(axis=(1,2), keepdims=True)
                sigma = ecg_input.std(axis=(1,2), keepdims=True) + 1e-8
                ecg_input = (ecg_input - mu) / sigma
                ecg_output = ecg_model(ecg_input)
                if isinstance(ecg_output, dict):
                    ecg_value = next(iter(ecg_output.values()))
                else:
                    ecg_value = ecg_output
                ecg_probs = np.array(ecg_value).flatten()
                ecg_classes = ["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"]
                pred_idx = int(np.argmax(ecg_probs))
                result["ecg_class"] = ecg_classes[pred_idx]
    except Exception as e:
        result["ecg_model_status"] = "error"
        result["ecg_model_message"] = f"ECG model error: {str(e)}"

    # ECG IMAGE MODEL
    try:
        if is_valid_file(ecg_image_file):
            ecg_img_bytes = await ecg_image_file.read()
            ecg_img_arr = process_image(ecg_img_bytes, target_size=(224, 224), color_mode='RGB', num_channels=3)
            ecg_img_output = ecg_img_model(ecg_img_arr)
            if isinstance(ecg_img_output, dict):
                img_value = next(iter(ecg_img_output.values()))
            else:
                img_value = ecg_img_output
            img_probs = np.array(img_value).flatten()
            img_classes = [
                "Normal Person - healthy ECG patterns",
                "Myocardial Infarction (MI) - active heart attack",
                "History of Myocardial Infarction - previous heart attack",
                "Abnormal Heartbeat - irregular heart rhythms/arrhythmias"
            ]
            pred_idx = int(np.argmax(img_probs))
            result["ecg_image_class"] = img_classes[pred_idx]
    except Exception as e:
        result["ecg_image_model_status"] = "error"
        result["ecg_image_model_message"] = f"ECG image model error: {str(e)}"

    if not result:
        return {
            "status": "error",
            "message": "No valid input provided. Please provide at least one set of inputs."
        }
    return result

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
