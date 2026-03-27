# from ultralytics import YOLO
#
# # Ask the user which model to run
# print("Select model to run:")
# print("1. Plant Disease Detection")
# print("2. Insect Detection")
#
# choice = input("Enter your choice (1 or 2): ")
#
# # Load the selected modelddddddddddddddddddddddddddddddddddd
# if choice == "1":
#     model = YOLO("Plant_disease.pt")
#     print("Running Plant Disease Detection...")
# elif choice == "2":
#     model = YOLO("insects.pt")
#     print("Running Insect Detection...")
# else:
#     print("Invalid choice. Exiting.")
#     exit()
#
# # Run the prediction
# model.predict(source=0, show=True, conf=0.6)

from ultralytics import YOLO
import cv2

# --------------------------------------
# PLANT DISEASE INFORMATION DATABASE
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
    "Bell_pepper leaf spot": {
        "desc": "Bacterial leaf spots forming dark lesions on pepper leaves.",
        "prevent": "Avoid overhead watering, rotate crops, use copper sprays.",
        "medicine": "Apply Copper oxychloride or Streptomycin sulfate.",
        "recovery": "8–12 days."
    },
    "Corn leaf blight": {
        "desc": "Fungal infection causing large tan lesions on corn leaves.",
        "prevent": "Use disease-resistant hybrids and crop rotation.",
        "medicine": "Apply Mancozeb or Chlorothalonil.",
        "recovery": "12–16 days."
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
    "Tomato Early blight leaf": {
        "desc": "Dark circular spots with yellow halos on tomato leaves.",
        "prevent": "Use resistant seeds, crop rotation, and fungicide.",
        "medicine": "Spray with Chlorothalonil or Copper oxychloride.",
        "recovery": "10–14 days."
    },
    "Tomato leaf yellow virus": {
        "desc": "Yellow curling leaves caused by whitefly-transmitted virus.",
        "prevent": "Control whiteflies and remove infected plants.",
        "medicine": "No cure; apply Neem oil or Imidacloprid.",
        "recovery": "15–20 days for visible recovery."
    },
    "Tomato leaf bacterial spot": {
        "desc": "Dark water-soaked lesions caused by Xanthomonas bacteria.",
        "prevent": "Avoid working in wet conditions, apply copper sprays.",
        "medicine": "Use Streptomycin or Copper oxychloride.",
        "recovery": "7–10 days."
    },
    "grape leaf black rot": {
        "desc": "Circular brown lesions with black dots on grape leaves.",
        "prevent": "Prune infected leaves and apply fungicide before rain.",
        "medicine": "Use Mancozeb or Myclobutanil.",
        "recovery": "10–14 days."
    }
}

# --------------------------------------
# MODEL SELECTION
# --------------------------------------
print("Select model to run:")
print("1. Plant Disease Detection")
print("2. Insect Detection")
choice = input("Enter your choice (1 or 2): ")

if choice == "1":
    model_path = "Plant_disease.pt"
    print("\nRunning Plant Disease Detection...")
elif choice == "2":
    model_path = "insects.pt"
    print("\nRunning Insect Detection...")
else:
    print("Invalid choice. Exiting.")
    exit()

model = YOLO(model_path)

# --------------------------------------
# LIVE CAMERA DETECTION
# --------------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("\nPress 'q' to quit the live detection.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.6, verbose=False)

    # Display results on window
    annotated_frame = results[0].plot()
    cv2.imshow("Detection Window", annotated_frame)

    # --------------------------------------
    # PLANT DISEASE INFORMATION DISPLAY
    # --------------------------------------
    if choice == "1":  # Only for plant disease model
        names = model.names
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            class_name = names[cls_id]

            if class_name in disease_info:
                info = disease_info[class_name]
                print(f"\n[Detected]: {class_name}")
                print(f"Description : {info['desc']}")
                print(f"Prevention  : {info['prevent']}")
                print(f"Medicine    : {info['medicine']}")
                print(f"Recovery    : {info['recovery']}")
                print("-" * 70)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
