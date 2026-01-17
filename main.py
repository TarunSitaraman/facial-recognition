import cv2
from deepface import DeepFace

# Using the VideoCapture class from OpenCV to access your webcam
cap = cv2.VideoCapture(0)

print("Starting Facial Expression Recognition...")
print("Note: The first run may take a moment to load the Keras models.")

while True:
    # 1. Capture the frame
    ret, frame = cap.read()
    if not ret:
        break

    try:
        # 2. Analyze the frame using DeepFace
        # We specify 'opencv' as the detector_backend since you have opencv-python installed.
        # This will detect the face and analyze the emotion in one step.
        results = DeepFace.analyze(
            img_path = frame, 
            actions = ['emotion'],
            detector_backend = 'opencv', # You can also try 'mtcnn' for better accuracy
            enforce_detection = False
        )

        # 3. Process the results
        for result in results:
            # Get coordinates for the bounding box
            x, y, w, h = result['region']['x'], result['region']['y'], result['region']['w'], result['region']['h']
            
            # Get the dominant emotion and the confidence score
            emotion = result['dominant_emotion']
            score = result['emotion'][emotion]

            # 4. Visualization
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Display emotion and its confidence percentage
            label = f"{emotion} ({score:.1f}%)"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    except Exception as e:
        # This catches errors if no face is detected in the frame
        pass

    # Display the final output
    cv2.imshow('Face Emotion Detector', frame)

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup resources
cap.release()
cv2.destroyAllWindows()