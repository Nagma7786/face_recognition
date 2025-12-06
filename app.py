from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
from face_engine import FaceEngine

app = Flask(__name__)
CORS(app)


face_engine = FaceEngine()

@app.route('/register', methods=['POST'])
def register_face():
    """Register a new face"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data or 'name' not in data:
            return jsonify({
                'success': False,
                'message': 'Missing image or name in request'
            }), 400
        
        name = data['name'].strip()
        if not name:
            return jsonify({
                'success': False,
                'message': 'Name cannot be empty'
            }), 400
        
        # Decode base64 image
        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({
                'success': False,
                'message': 'Invalid image data'
            }), 400
        
        # Register the face
        success, message = face_engine.register_face(image, name)
        
        if success:
            return jsonify({
                'success': True,
                'message': message,
                'total_faces': len(face_engine.known_face_names)
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': message
            }), 400
            
    except Exception as e:
        print(f"Error in /register: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/recognize', methods=['POST'])
def recognize_face():
    """Recognize faces in an image"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'message': 'Missing image in request'
            }), 400
        
        # Decode base64 image
        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({
                'success': False,
                'message': 'Invalid image data'
            }), 400
        
        # Recognize faces
        face_locations, face_names = face_engine.recognize_faces(image)
        
        # Draw rectangles and names on the image
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Draw rectangle
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(image, (left, top), (right, bottom), color, 2)
            
            # Draw name
            cv2.rectangle(image, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(image, name, (left + 6, bottom - 6), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        # Encode image back to base64
        _, buffer = cv2.imencode('.jpg', image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_base64}',
            'faces': [{'name': name, 'location': loc} 
                     for name, loc in zip(face_names, face_locations)]
        }), 200
        
    except Exception as e:
        print(f"Error in /recognize: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/faces', methods=['GET'])
def get_faces():
    """Get list of all registered faces"""
    try:
        faces = face_engine.get_registered_faces()
        return jsonify({
            'success': True,
            'faces': faces,
            'total': len(faces)
        }), 200
    except Exception as e:
        print(f"Error in /faces: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/delete/<name>', methods=['DELETE'])
def delete_face(name):
    """Delete a registered face"""
    try:
        success, message = face_engine.delete_face(name)
        
        if success:
            return jsonify({
                'success': True,
                'message': message,
                'total_faces': len(face_engine.known_face_names)
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': message
            }), 404
            
    except Exception as e:
        print(f"Error in /delete: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'registered_faces': len(face_engine.known_face_names)
    }), 200

if __name__ == '__main__':
    print("\n" + "="*60)
    print("  Face Recognition System - Flask Backend")
    print("="*60)
    print(f"  Registered faces: {len(face_engine.known_face_names)}")
    if face_engine.known_face_names:
        print(f"  Names: {', '.join(face_engine.known_face_names)}")
    print("\n  Available endpoints:")
    print("    POST   /register       - Register a new face")
    print("    POST   /recognize      - Recognize faces")
    print("    GET    /faces          - List registered faces")
    print("    DELETE /delete/<name>  - Delete a face")
    print("    GET    /health         - Health check")
    print("\n  Server starting on http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)