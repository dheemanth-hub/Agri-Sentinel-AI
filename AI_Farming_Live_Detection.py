# from ultralytics import YOLO
# import cv2
# import requests
# import numpy as np
# import time
# from datetime import datetime
# import os
#
# # --------------------------------------
# # TELEGRAM BOT CONFIGURATION
# # --------------------------------------
# TELEGRAM_BOT_TOKEN = "8491525527:AAGF4Pk97OekUAqaT2c8lMuRS1ibBvBXSYc"  # Replace with your Telegram bot token
# CHAT_ID = "6219466370"                        # Replace with your chat ID
#
# def send_telegram_alert(image_path, detected_class, confidence):
#     """
#     Send an image and message to Telegram when a detection occurs.
#     """
#     try:
#         timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#         message = f"⚠️ Alert: {detected_class} detected!\nConfidence: {confidence:.2f}\nTime: {timestamp}"
#
#         # Send text message
#         requests.post(
#             f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
#             data={"chat_id": CHAT_ID, "text": message},
#         )
#
#         # Send image
#         with open(image_path, "rb") as photo:
#             requests.post(
#                 f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
#                 data={"chat_id": CHAT_ID},
#                 files={"photo": photo},
#             )
#         print(f"Alert sent to Telegram: {detected_class} at {timestamp}")
#
#     except Exception as e:
#         print(f"Failed to send Telegram alert: {e}")
#
#
# # --------------------------------------
# # ESP32 CAMERA FRAME FETCHING
# # --------------------------------------
# def fetch_frame(source):
#     """
#     Fetch a single frame from the given ESP32 camera URL.
#     """
#     try:
#         response = requests.get(source, stream=True, timeout=5)
#         if response.status_code == 200:
#             img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
#             frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
#             return frame
#         else:
#             print(f"Failed to fetch frame. Status code: {response.status_code}")
#             return None
#     except Exception as e:
#         print(f"Error occurred while fetching frame: {e}")
#         return None
#
#
# # --------------------------------------
# # DETECTION AND TELEGRAM ALERT LOOP
# # --------------------------------------
# def detect_and_display(model, source, conf=0.6):
#     """
#     Continuously fetch frames, run YOLO detection, and send Telegram alert when target detected.
#     """
#     alert_cooldown = 10  # seconds between alerts for same class
#     last_alert_time = {}
#
#     try:
#         while True:
#             frame = fetch_frame(source)
#             if frame is not None:
#                 # Run YOLO prediction
#                 results = model.predict(source=frame, conf=conf, verbose=False)
#
#                 # Parse detections
#                 for result in results:
#                     boxes = result.boxes
#                     names = model.names
#
#                     for box in boxes:
#                         cls_id = int(box.cls[0])
#                         conf_score = float(box.conf[0])
#                         detected_class = names[cls_id]
#
#                         # Only trigger alerts for certain classes (optional)
#                         # Example: if detected_class in ["Rat Snakes", "Pharaoh Ant"]:
#                         current_time = time.time()
#                         if (
#                             detected_class not in last_alert_time
#                             or current_time - last_alert_time[detected_class] > alert_cooldown
#                         ):
#                             # Save frame locally
#                             timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#                             image_path = f"alert_{detected_class}_{timestamp}.jpg"
#                             cv2.imwrite(image_path, frame)
#
#                             # Send alert
#                             send_telegram_alert(image_path, detected_class, conf_score)
#                             last_alert_time[detected_class] = current_time
#
#                 # Display annotated frame
#                 annotated_frame = results[0].plot()
#                 cv2.imshow("ESP32 YOLO Detection", annotated_frame)
#
#                 if cv2.waitKey(1) & 0xFF == ord('q'):
#                     print("Exiting detection loop.")
#                     break
#             else:
#                 print("No frame received. Retrying...")
#
#     except Exception as e:
#         print(f"Error occurred during detection: {e}")
#     finally:
#         cv2.destroyAllWindows()
#
#
# # --------------------------------------
# # MODEL SELECTION
# # --------------------------------------
# print("Select model to run:")
# print("1. Plant Disease Detection")
# print("2. Insect Detection")
#
# choice = input("Enter your choice (1 or 2): ")
#
# if choice == "1":
#     model = YOLO("Plant_disease.pt")
#     print("Loaded Plant Disease Detection model.")
# elif choice == "2":
#     model = YOLO("insects.pt")
#     print("Loaded Insect Detection model.")
# else:
#     print("Invalid choice. Exiting.")
#     exit()
#
# # --------------------------------------
# # CAMERA FEED SETUP
# # --------------------------------------
# cam_url = "http://192.168.0.109/cam-hi.jpg"  # Replace with your ESP32 camera URL
# print(f"Starting detection from ESP32 camera at {cam_url}")
#
# detect_and_display(model=model, source=cam_url, conf=0.6)


from ultralytics import YOLO
import cv2
import requests
import numpy as np
import time
from datetime import datetime
import os

# --------------------------------------
# TELEGRAM BOT CONFIGURATION
# --------------------------------------
TELEGRAM_BOT_TOKEN = "8491525527:AAGF4Pk97OekUAqaT2c8lMuRS1ibBvBXSYc"  # Replace with your Telegram bot token
CHAT_ID = "6219466370"  # Replace with your chat ID


# --------------------------------------
# PLANT DISEASE DATA
# --------------------------------------
disease_info = {
    "Apple Scab Leaf": {
        "desc": "Fungal disease causing brown scabby lesions on leaves.",
        "prevent": "Use resistant varieties, prune trees, avoid overhead watering.",
        "medicine": "Spray with Captan or Mancozeb fungicide.",
        "recovery": "10–15 days after treatment."
    },
    "Apple leaf": {
        "desc": "Healthy apple leaf, green and free from spots.",
        "prevent": "Maintain proper nutrition and watering schedule.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Apple rust leaf": {
        "desc": "Orange-yellow spots on apple leaves due to rust fungus.",
        "prevent": "Remove nearby junipers, apply fungicides before infection period.",
        "medicine": "Use Myclobutanil or Sulfur-based fungicides.",
        "recovery": "12–18 days."
    },
    "Bell_pepper leaf": {
        "desc": "Healthy bell pepper leaf, vibrant green with no infection.",
        "prevent": "Ensure good drainage and balanced fertilization.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Bell_pepper leaf spot": {
        "desc": "Bacterial leaf spots forming dark lesions on pepper leaves.",
        "prevent": "Avoid overhead watering, rotate crops, use copper sprays.",
        "medicine": "Apply Copper oxychloride or Streptomycin sulfate.",
        "recovery": "8–12 days."
    },
    "Blueberry leaf": {
        "desc": "Healthy blueberry leaf showing normal chlorophyll content.",
        "prevent": "Maintain soil acidity and avoid waterlogging.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Cherry leaf": {
        "desc": "Healthy cherry leaf with normal green coloration.",
        "prevent": "Ensure proper pruning and pest control.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Corn Gray leaf spot": {
        "desc": "Gray elongated lesions on leaves caused by fungal infection.",
        "prevent": "Rotate crops, avoid dense planting, use resistant hybrids.",
        "medicine": "Spray with Azoxystrobin or Propiconazole.",
        "recovery": "10–14 days."
    },
    "Corn leaf blight": {
        "desc": "Fungal infection causing large tan lesions on corn leaves.",
        "prevent": "Use disease-resistant hybrids and crop rotation.",
        "medicine": "Apply Mancozeb or Chlorothalonil.",
        "recovery": "12–16 days."
    },
    "Corn rust leaf": {
        "desc": "Orange pustules forming on corn leaves due to rust fungus.",
        "prevent": "Plant resistant varieties, monitor humidity, apply fungicide early.",
        "medicine": "Use Tebuconazole or Trifloxystrobin.",
        "recovery": "10–14 days."
    },
    "Peach leaf": {
        "desc": "Healthy peach leaf with smooth green surface.",
        "prevent": "Avoid excessive nitrogen and ensure airflow.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Potato leaf": {
        "desc": "Healthy potato leaf, bright green without spots or blight.",
        "prevent": "Ensure well-drained soil and regular inspection.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Potato leaf early blight": {
        "desc": "Dark concentric rings appear due to Alternaria solani fungus.",
        "prevent": "Remove infected debris, use resistant varieties, apply fungicide.",
        "medicine": "Spray Mancozeb or Chlorothalonil.",
        "recovery": "10–15 days."
    },
    "Potato leaf late blight": {
        "desc": "Irregular water-soaked lesions on leaves and stems.",
        "prevent": "Use certified seed, avoid overhead watering, apply fungicide.",
        "medicine": "Spray Metalaxyl or Cymoxanil + Mancozeb.",
        "recovery": "8–12 days."
    },
    "Raspberry leaf": {
        "desc": "Healthy raspberry leaf with normal green tone.",
        "prevent": "Ensure good air circulation and balanced nutrients.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Soyabean leaf": {
        "desc": "Healthy soybean leaf showing even green color.",
        "prevent": "Maintain crop rotation and pest-free soil.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Squash Powdery mildew leaf": {
        "desc": "White powdery patches on squash leaves.",
        "prevent": "Avoid overcrowding, ensure sunlight, apply fungicide early.",
        "medicine": "Use Sulfur or Potassium bicarbonate spray.",
        "recovery": "7–10 days."
    },
    "Strawberry leaf": {
        "desc": "Healthy strawberry leaf, bright green with uniform growth.",
        "prevent": "Maintain clean field and balanced nutrients.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Tomato Early blight leaf": {
        "desc": "Dark circular spots with yellow halos on tomato leaves.",
        "prevent": "Use resistant seeds, crop rotation, and fungicide.",
        "medicine": "Spray with Chlorothalonil or Copper oxychloride.",
        "recovery": "10–14 days."
    },
    "Tomato Septoria leaf spot": {
        "desc": "Small circular spots with gray centers on leaves.",
        "prevent": "Remove infected leaves, avoid overhead irrigation.",
        "medicine": "Apply Mancozeb or Copper fungicide.",
        "recovery": "10–12 days."
    },
    "Tomato leaf": {
        "desc": "Healthy tomato leaf showing no signs of infection.",
        "prevent": "Ensure proper fertilization and pest management.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "Tomato leaf bacterial spot": {
        "desc": "Dark water-soaked lesions caused by Xanthomonas bacteria.",
        "prevent": "Avoid working in wet conditions, apply copper sprays.",
        "medicine": "Use Streptomycin or Copper oxychloride.",
        "recovery": "7–10 days."
    },
    "Tomato leaf late blight": {
        "desc": "Irregular brown patches due to Phytophthora infestans.",
        "prevent": "Use resistant seeds, avoid excess humidity, apply fungicide.",
        "medicine": "Spray Metalaxyl or Mancozeb.",
        "recovery": "8–12 days."
    },
    "Tomato leaf mosaic virus": {
        "desc": "Mosaic pattern with light and dark green areas.",
        "prevent": "Use virus-free seeds, remove infected plants.",
        "medicine": "No cure; use Imidacloprid for vector control.",
        "recovery": "20–25 days for new growth."
    },
    "Tomato leaf yellow virus": {
        "desc": "Yellow curling leaves caused by whitefly-transmitted virus.",
        "prevent": "Control whiteflies and remove infected plants.",
        "medicine": "No cure; apply Neem oil or Imidacloprid.",
        "recovery": "15–20 days for visible recovery."
    },
    "Tomato mold leaf": {
        "desc": "Grayish mold on leaves under humid conditions.",
        "prevent": "Ensure ventilation, reduce humidity, apply fungicide.",
        "medicine": "Use Iprodione or Chlorothalonil.",
        "recovery": "8–12 days."
    },
    "Tomato two spotted spider mites leaf": {
        "desc": "Tiny yellow specks and webbing due to mites.",
        "prevent": "Spray water to dislodge mites, apply miticide.",
        "medicine": "Use Abamectin or Fenpyroximate.",
        "recovery": "7–9 days."
    },
    "grape leaf": {
        "desc": "Healthy grape leaf with natural texture and veins.",
        "prevent": "Ensure pest-free environment and balanced watering.",
        "medicine": "No medicine required.",
        "recovery": "N/A"
    },
    "grape leaf black rot": {
        "desc": "Circular brown lesions with black dots on grape leaves.",
        "prevent": "Prune infected leaves and apply fungicide before rain.",
        "medicine": "Use Mancozeb or Myclobutanil.",
        "recovery": "10–14 days."
    }
}


# --------------------------------------
# TELEGRAM ALERT FUNCTION
# --------------------------------------
def send_telegram_alert(image_path, detected_class, confidence):
    try:
        info = disease_info.get(detected_class, {})
        desc = info.get("desc", "Information not available.")
        prevent = info.get("prevent", "Not available.")
        medicine = info.get("medicine", "Not available.")
        recovery = info.get("recovery", "Not available.")

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = (
            f"⚠️ *Plant Disease Alert*\n\n"
            f"Detected: {detected_class}\n"
            f"Confidence: {confidence:.2f}\n"
            f"Time: {timestamp}\n\n"
            f"🩺 Description: {desc}\n"
            f"🛡️ Prevention: {prevent}\n"
            f"💊 Medicine: {medicine}\n"
            f"⏳ Recovery: {recovery}"
        )

        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            data={"chat_id": CHAT_ID, "text": message, "parse_mode": "Markdown"},
        )

        with open(image_path, "rb") as photo:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                data={"chat_id": CHAT_ID},
                files={"photo": photo},
            )

        print(f"Alert sent: {detected_class} ({confidence:.2f})")

    except Exception as e:
        print(f"Telegram alert failed: {e}")


# --------------------------------------
# ESP32 FRAME FETCHING
# --------------------------------------
def fetch_frame(source):
    try:
        response = requests.get(source, stream=True, timeout=5)
        if response.status_code == 200:
            img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
            return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return None
    except Exception:
        return None


# --------------------------------------
# DETECTION LOOP
# --------------------------------------
def detect_and_display(model, source, conf=0.6):
    alert_cooldown = 10
    last_alert_time = {}

    try:
        while True:
            frame = fetch_frame(source)
            if frame is not None:
                results = model.predict(source=frame, conf=conf, verbose=False)

                for result in results:
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        conf_score = float(box.conf[0])
                        detected_class = model.names[cls_id]
                        now = time.time()

                        if (
                            detected_class not in last_alert_time
                            or now - last_alert_time[detected_class] > alert_cooldown
                        ):
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            image_path = f"alert_{detected_class}_{timestamp}.jpg"
                            cv2.imwrite(image_path, frame)
                            send_telegram_alert(image_path, detected_class, conf_score)
                            last_alert_time[detected_class] = now

                annotated_frame = results[0].plot()
                cv2.imshow("ESP32 YOLO Detection", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Exiting detection loop.")
                    break
            else:
                print("No frame received, retrying...")
    finally:
        cv2.destroyAllWindows()


# --------------------------------------
# MODEL SELECTION
# --------------------------------------
print("Select model to run:")
print("1. Plant Disease Detection")
print("2. Insect Detection")

choice = input("Enter your choice (1 or 2): ")

if choice == "1":
    model = YOLO("Plant_disease.pt")
    print("Loaded Plant Disease Detection model.")
elif choice == "2":
    model = YOLO("insects.pt")
    print("Loaded Insect Detection model.")
else:
    print("Invalid choice. Exiting.")
    exit()

# --------------------------------------
# CAMERA FEED SETUP
# --------------------------------------
cam_url = "http://10.184.145.222/cam-hi.jpg"
print(f"Starting detection from ESP32 camera at {cam_url}")

detect_and_display(model=model, source=cam_url, conf=0.6)
