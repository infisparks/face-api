import face_recognition
import numpy as np
import os
import json
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from flask_cors import CORS # NEW IMPORT for Flutter/web compatibility
import time
from datetime import datetime

# --- CONFIGURATION ---
app = Flask(__name__)
CORS(app) # NEW: Enable CORS for all routes
# Folder where registered face images are stored
UPLOAD_FOLDER = 'face_data'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# Allowed image extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# In-memory storage for known face data (Encodings and Names)
# This acts as a cache for fast recognition without re-processing files every time.
known_face_encodings = []
known_face_names = []

# Simple attendance log storage (will reset when API restarts)
ATTENDANCE_LOG = {}

# --- HELPER FUNCTIONS ---

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_known_faces():
    """
    Scans the UPLOAD_FOLDER, loads all face images, and generates their 
    128-dimensional encodings. This function runs on API startup.
    """
    global known_face_encodings, known_face_names
    known_face_encodings = []
    known_face_names = []

    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
        print(f"Created directory: {UPLOAD_FOLDER}")
        return

    print("--- Loading Known Faces ---")
    for filename in os.listdir(UPLOAD_FOLDER):
        if allowed_file(filename):
            try:
                # 1. Get the user ID from the filename (e.g., 'john_doe.jpg' -> 'john_doe')
                name = os.path.splitext(filename)[0]
                filepath = os.path.join(UPLOAD_FOLDER, filename)

                # 2. Load the image file
                image = face_recognition.load_image_file(filepath)

                # 3. Get the face encoding. We assume only one face per registration image.
                face_encodings = face_recognition.face_encodings(image)

                if len(face_encodings) > 0:
                    encoding = face_encodings[0]
                    known_face_encodings.append(encoding)
                    known_face_names.append(name)
                    print(f"Loaded: {name}")
                else:
                    print(f"Warning: No face found in file {filename}. Skipping.")
            except Exception as e:
                print(f"Error loading {filename}: {e}")

    print(f"Successfully loaded {len(known_face_names)} known faces.")

# --- API ENDPOINTS ---

@app.route('/register_face', methods=['POST'])
def register_face():
    """
    Endpoint to register a new user's face.
    Requires: 'image' file and 'user_id' form field.
    """
    if 'image' not in request.files:
        return jsonify({"success": False, "message": "No image file provided"}), 400

    if 'user_id' not in request.form:
        return jsonify({"success": False, "message": "User ID is required"}), 400

    file = request.files['image']
    user_id = secure_filename(request.form['user_id']) # Sanitize user ID

    if not file or not allowed_file(file.filename):
        return jsonify({"success": False, "message": "Invalid file format"}), 400

    # 1. Save the file temporarily to check the face
    filename = f"{user_id}.jpg" # Use a standard format for saving
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        file.save(filepath)
        print(f"Saved potential registration image to {filepath}")

        # 2. Check the saved image for a single face and generate encoding
        image = face_recognition.load_image_file(filepath)
        face_encodings = face_recognition.face_encodings(image)

        if len(face_encodings) == 0:
            os.remove(filepath) # Clean up file if no face is found
            return jsonify({"success": False, "message": "No face detected in the image. Registration failed."}), 400
        
        if len(face_encodings) > 1:
            os.remove(filepath) # Clean up file if multiple faces are found
            return jsonify({"success": False, "message": "Multiple faces detected. Please upload an image with only one person. Registration failed."}), 400

        # 3. Face is valid, update the in-memory cache
        load_known_faces() # Reload all faces, including the new one
        
        return jsonify({
            "success": True, 
            "message": f"User '{user_id}' registered successfully.",
            "known_faces_count": len(known_face_names)
        })

    except Exception as e:
        print(f"Registration Error: {e}")
        return jsonify({"success": False, "message": f"An error occurred during registration: {str(e)}"}), 500


@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    """
    Endpoint to detect a face in an image and mark attendance for the recognized user.
    Requires: 'image' file.
    """
    if 'image' not in request.files:
        return jsonify({"success": False, "message": "No image file provided"}), 400
    
    file = request.files['image']
    
    if not file or not allowed_file(file.filename):
        return jsonify({"success": False, "message": "Invalid file format"}), 400

    # 1. Load the submitted attendance image
    # We use face_recognition's load function which can handle the stream directly,
    # but for simplicity and robustness in Flask environments, loading a file object 
    # to a numpy array is safer.
    
    # Save file temporarily (in a dedicated folder if needed, here we'll use a temp read)
    try:
        # Load image bytes into a numpy array (required by face_recognition)
        image_bytes = file.read()
        
        # We need to seek back to the beginning of the file object after the read, 
        # or load_image_file might fail if it tries to read from the start again.
        file.seek(0)
        image_np = face_recognition.load_image_file(file)

    except Exception as e:
        return jsonify({"success": False, "message": f"Could not process image file: {e}"}), 400

    # 2. Find all faces and face encodings in the current frame
    face_locations = face_recognition.face_locations(image_np)
    face_encodings = face_recognition.face_encodings(image_np, face_locations)

    attendance_records = []
    
    if len(face_encodings) == 0:
        return jsonify({"success": False, "message": "No faces detected in the attendance scan."}), 200

    # 3. Loop through all detected faces to check for matches
    for face_encoding in face_encodings:
        # Compare the detected face with the known faces
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown Person"
        
        # Calculate face distances for finding the best match
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            
            # The lower the distance, the better the match. 
            # We use a threshold of 0.6 (standard for dlib/face_recognition).
            if face_distances[best_match_index] < 0.6: 
                name = known_face_names[best_match_index]
                
                # --- Mark Attendance ---
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                if name not in ATTENDANCE_LOG:
                    ATTENDANCE_LOG[name] = []
                
                ATTENDANCE_LOG[name].append({"time": timestamp, "status": "PRESENT"})
                
                print(f"ATTENDANCE MARKED: {name} at {timestamp}")
                attendance_records.append({"user_id": name, "status": "ATTENDANCE MARKED", "time": timestamp})
            else:
                attendance_records.append({"user_id": name, "status": "FACE NOT RECOGNIZED", "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        else:
             # This case handles if there are no known faces loaded.
             attendance_records.append({"user_id": name, "status": "NO REGISTERED FACES", "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


    # 4. Return results
    return jsonify({
        "success": True, 
        "total_faces_scanned": len(face_encodings),
        "results": attendance_records
    })

@app.route('/attendance_log', methods=['GET'])
def get_attendance_log():
    """Simple endpoint to view the current attendance log."""
    return jsonify({"attendance_log": ATTENDANCE_LOG})


# --- MAIN EXECUTION ---
if __name__ == '__main__':
    # Load known faces on startup
    load_known_faces()
    # Run the API server
    print("\n--- API Ready ---")
    print(f"Registration folder: {os.path.abspath(UPLOAD_FOLDER)}")
    print("Endpoints: /register_face (POST), /mark_attendance (POST), /attendance_log (GET)")
    print("To stop, press Ctrl+C.")
    app.run(host='0.0.0.0', port=5000)
