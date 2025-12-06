import face_recognition
import cv2
import numpy as np
import pickle
import os
from pathlib import Path
from datetime import datetime

class FaceRecognitionEngine:
    def __init__(self, encodings_path="encodings.pkl", faces_dir="registered_faces"):
        """
        Initialize the Face Recognition Engine
        
        Args:
            encodings_path: Path to save/load face encodings
            faces_dir: Directory to store face images
        """
        self.encodings_path = encodings_path
        self.faces_dir = faces_dir
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_ids = []
        
        # Create faces directory if it doesn't exist
        os.makedirs(self.faces_dir, exist_ok=True)
        
        # Load existing encodings if available
        self.load_encodings()
    
    def load_encodings(self):
        """Load face encodings from file"""
        if os.path.exists(self.encodings_path):
            try:
                with open(self.encodings_path, 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data.get('encodings', [])
                    self.known_face_names = data.get('names', [])
                    self.known_face_ids = data.get('ids', [])
                print(f"✓ Loaded {len(self.known_face_names)} face encodings")
            except Exception as e:
                print(f"⚠ Error loading encodings: {e}")
                self.known_face_encodings = []
                self.known_face_names = []
                self.known_face_ids = []
    
    def save_encodings(self):
        """Save face encodings to file"""
        try:
            data = {
                'encodings': self.known_face_encodings,
                'names': self.known_face_names,
                'ids': self.known_face_ids
            }
            with open(self.encodings_path, 'wb') as f:
                pickle.dump(data, f)
            print(f"✓ Saved {len(self.known_face_names)} face encodings")
            return True
        except Exception as e:
            print(f"⚠ Error saving encodings: {e}")
            return False
    
    def register_face(self, image, name):
        """
        Register a new face from an image (used by Flask endpoint)
        
        Args:
            image: OpenCV image (numpy array)
            name: Name of the person
            
        Returns:
            tuple: (success, message)
        """
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Find face encodings
            face_locations = face_recognition.face_locations(rgb_image)
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            
            if len(face_encodings) == 0:
                return False, 'No face detected in the image'
            
            if len(face_encodings) > 1:
                return False, 'Multiple faces detected. Please use an image with only one face'
            
            # Check if name already exists
            if name in self.known_face_names:
                return False, f'A face is already registered with the name "{name}"'
            
            # Generate unique ID
            person_id = f"{name.lower().replace(' ', '_')}_{len(self.known_face_names)}"
            
            # Save face image
            image_filename = f"{person_id}.jpg"
            image_path = os.path.join(self.faces_dir, image_filename)
            cv2.imwrite(image_path, image)
            
            # Add the encoding
            face_encoding = face_encodings[0]
            self.known_face_encodings.append(face_encoding)
            self.known_face_names.append(name)
            self.known_face_ids.append(person_id)
            
            # Save to file
            self.save_encodings()
            
            print(f"✓ Registered face: {name} (ID: {person_id})")
            
            return True, f'Face registered successfully for {name}'
            
        except Exception as e:
            print(f"⚠ Error registering face: {e}")
            return False, f'Error registering face: {str(e)}'
    
    def get_registered_faces(self):
        """
        Get list of all registered faces (used by Flask endpoint)
        
        Returns:
            list: List of registered faces with details
        """
        try:
            faces = []
            for i, (person_id, name) in enumerate(zip(self.known_face_ids, self.known_face_names)):
                # Try to find the image file
                image_path = None
                for ext in ['.jpg', '.jpeg', '.png']:
                    potential_path = os.path.join(self.faces_dir, f"{person_id}{ext}")
                    if os.path.exists(potential_path):
                        image_path = potential_path
                        break
                
                face_data = {
                    'id': person_id,
                    'name': name,
                    'image_path': image_path,
                    'index': i
                }
                
                # Add timestamp if image exists
                if image_path and os.path.exists(image_path):
                    face_data['registered_at'] = datetime.fromtimestamp(
                        os.path.getmtime(image_path)
                    ).isoformat()
                
                faces.append(face_data)
            
            return faces
            
        except Exception as e:
            print(f"⚠ Error getting registered faces: {e}")
            return []
    
    def delete_face(self, name):
        """
        Delete a registered face by name (used by Flask endpoint)
        
        Args:
            name: Name of the person to delete
            
        Returns:
            tuple: (success, message)
        """
        try:
            if name not in self.known_face_names:
                return False, f'No face registered with the name "{name}"'
            
            # Find index
            index = self.known_face_names.index(name)
            person_id = self.known_face_ids[index]
            
            # Remove from lists
            self.known_face_encodings.pop(index)
            self.known_face_names.pop(index)
            self.known_face_ids.pop(index)
            
            # Delete image file if exists
            for ext in ['.jpg', '.jpeg', '.png']:
                image_path = os.path.join(self.faces_dir, f"{person_id}{ext}")
                if os.path.exists(image_path):
                    os.remove(image_path)
                    break
            
            # Save changes
            self.save_encodings()
            
            print(f"✓ Deleted face: {name}")
            
            return True, f'Face deleted successfully for {name}'
            
        except Exception as e:
            print(f"⚠ Error deleting face: {e}")
            return False, f'Error deleting face: {str(e)}'
    
    def recognize_faces(self, image):
        """
        Recognize faces in an image (used by Flask endpoint)
        
        Args:
            image: OpenCV image (numpy array in BGR format)
            
        Returns:
            tuple: (face_locations, face_names)
        """
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Find faces
            face_locations = face_recognition.face_locations(rgb_image)
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            
            face_names = []
            
            for face_encoding in face_encodings:
                name = "Unknown"
                
                if len(self.known_face_encodings) > 0:
                    # Compare with known faces
                    matches = face_recognition.compare_faces(
                        self.known_face_encodings, 
                        face_encoding,
                        tolerance=0.6
                    )
                    
                    face_distances = face_recognition.face_distance(
                        self.known_face_encodings, 
                        face_encoding
                    )
                    
                    best_match_index = np.argmin(face_distances)
                    
                    if matches[best_match_index]:
                        name = self.known_face_names[best_match_index]
                
                face_names.append(name)
            
            return face_locations, face_names
            
        except Exception as e:
            print(f"⚠ Error recognizing faces: {e}")
            return [], []
    
    def add_face(self, image_path, person_name, person_id):
        """
        Add a new face to the recognition system
        
        Args:
            image_path: Path to the image file
            person_name: Name of the person
            person_id: Unique ID for the person
            
        Returns:
            dict: Success status and message
        """
        try:
            # Load image
            image = face_recognition.load_image_file(image_path)
            
            # Find face encodings
            face_encodings = face_recognition.face_encodings(image)
            
            if len(face_encodings) == 0:
                return {
                    'success': False,
                    'message': 'No face detected in the image'
                }
            
            if len(face_encodings) > 1:
                return {
                    'success': False,
                    'message': 'Multiple faces detected. Please use an image with only one face'
                }
            
            # Add the encoding
            face_encoding = face_encodings[0]
            self.known_face_encodings.append(face_encoding)
            self.known_face_names.append(person_name)
            self.known_face_ids.append(person_id)
            
            # Save to file
            self.save_encodings()
            
            return {
                'success': True,
                'message': f'Face added successfully for {person_name}',
                'person_id': person_id
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error adding face: {str(e)}'
            }
    
    def remove_face(self, person_id):
        """
        Remove a face from the recognition system
        
        Args:
            person_id: ID of the person to remove
            
        Returns:
            dict: Success status and message
        """
        try:
            if person_id in self.known_face_ids:
                index = self.known_face_ids.index(person_id)
                
                # Remove from all lists
                self.known_face_encodings.pop(index)
                self.known_face_names.pop(index)
                self.known_face_ids.pop(index)
                
                # Save changes
                self.save_encodings()
                
                return {
                    'success': True,
                    'message': 'Face removed successfully'
                }
            else:
                return {
                    'success': False,
                    'message': 'Person ID not found'
                }
        except Exception as e:
            return {
                'success': False,
                'message': f'Error removing face: {str(e)}'
            }
    
    def recognize_faces_detailed(self, image_path=None, frame=None):
        """
        Recognize faces in an image or video frame with detailed info
        
        Args:
            image_path: Path to image file (optional)
            frame: Video frame/numpy array (optional)
            
        Returns:
            dict: Recognition results
        """
        try:
            # Load image
            if image_path:
                image = face_recognition.load_image_file(image_path)
            elif frame is not None:
                image = frame
            else:
                return {
                    'success': False,
                    'message': 'No image or frame provided'
                }
            
            # Find faces
            face_locations = face_recognition.face_locations(image)
            face_encodings = face_recognition.face_encodings(image, face_locations)
            
            results = []
            
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                # Default values
                name = "Unknown"
                person_id = None
                confidence = 0.0
                
                if len(self.known_face_encodings) > 0:
                    # Compare with known faces
                    face_distances = face_recognition.face_distance(
                        self.known_face_encodings, 
                        face_encoding
                    )
                    best_match_index = np.argmin(face_distances)
                    
                    # Check if match is good enough (distance < 0.6 is considered a match)
                    if face_distances[best_match_index] < 0.6:
                        name = self.known_face_names[best_match_index]
                        person_id = self.known_face_ids[best_match_index]
                        confidence = 1 - face_distances[best_match_index]
                
                results.append({
                    'name': name,
                    'person_id': person_id,
                    'confidence': float(confidence),
                    'location': {
                        'top': top,
                        'right': right,
                        'bottom': bottom,
                        'left': left
                    }
                })
            
            return {
                'success': True,
                'faces_detected': len(results),
                'results': results
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error recognizing faces: {str(e)}'
            }
    
    def recognize_faces_in_video_frame(self, frame):
        """
        Recognize faces in a video frame and draw boxes
        
        Args:
            frame: Video frame (numpy array/BGR format)
            
        Returns:
            tuple: (processed_frame, recognition_results)
        """
        # Convert BGR to RGB (face_recognition uses RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Recognize faces
        recognition_data = self.recognize_faces_detailed(frame=rgb_frame)
        
        if recognition_data['success']:
            # Draw boxes and labels
            for face in recognition_data['results']:
                loc = face['location']
                name = face['name']
                confidence = face['confidence']
                
                # Draw rectangle
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, 
                            (loc['left'], loc['top']), 
                            (loc['right'], loc['bottom']), 
                            color, 2)
                
                # Draw label
                label = f"{name} ({confidence:.2f})" if name != "Unknown" else name
                cv2.rectangle(frame, 
                            (loc['left'], loc['bottom'] - 35), 
                            (loc['right'], loc['bottom']), 
                            color, cv2.FILLED)
                cv2.putText(frame, label, 
                          (loc['left'] + 6, loc['bottom'] - 6), 
                          cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        return frame, recognition_data
    
    def get_all_faces(self):
        """
        Get list of all registered faces
        
        Returns:
            list: List of registered faces
        """
        return [
            {
                'person_id': pid,
                'name': name
            }
            for pid, name in zip(self.known_face_ids, self.known_face_names)
        ]


# Alias for compatibility
FaceEngine = FaceRecognitionEngine


# Example usage
if __name__ == "__main__":
    # Initialize engine
    engine = FaceRecognitionEngine()
    
    # Get all faces
    all_faces = engine.get_all_faces()
    print(f"Total registered faces: {len(all_faces)}")
    for face in all_faces:
        print(f"  - {face['name']} (ID: {face['person_id']})")