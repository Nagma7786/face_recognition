"""
Test script for Face Recognition Engine
This will help you verify everything is working correctly
"""

import cv2
import os

from face_engine import FaceRecognitionEngine

def test_basic_functionality():
    """Test basic engine initialization"""
    print("\n" + "="*50)
    print("TEST 1: Engine Initialization")
    print("="*50)
    

    try:
        engine = FaceRecognitionEngine()
        print("✓ Engine initialized successfully")
        
        # Check existing faces
        all_faces = engine.get_all_faces()
        print(f"✓ Currently registered faces: {len(all_faces)}")
        for face in all_faces:
            print(f"  - {face['name']} (ID: {face['person_id']})")
        
        return engine, True
    except Exception as e:
        print(f"✗ Error: {e}")
        return None, False


def test_webcam_detection(engine):
    """Test face detection using webcam"""
    print("\n" + "="*50)
    print("TEST 2: Webcam Face Detection")
    print("="*50)
    print("Opening webcam... Press 'q' to quit, 's' to save a test image")
    
    try:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("✗ Could not open webcam")
            return False
        
        print("✓ Webcam opened successfully")
        print("\nInstructions:")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save current frame as 'test_image.jpg'")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("✗ Failed to grab frame")
                break
            
            frame_count += 1
            
            # Process every 5th frame for better performance
            if frame_count % 5 == 0:
                processed_frame, results = engine.recognize_faces_in_video_frame(frame)
                
                # Display info
                info_text = f"Faces detected: {results['faces_detected']}"
                cv2.putText(processed_frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                cv2.imshow('Face Recognition Test - Press Q to quit, S to save', processed_frame)
            else:
                cv2.imshow('Face Recognition Test - Press Q to quit, S to save', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n✓ Webcam test completed")
                break
            elif key == ord('s'):
                cv2.imwrite('test_image.jpg', frame)
                print("✓ Image saved as 'test_image.jpg'")
        
        cap.release()
        cv2.destroyAllWindows()
        return True
        
    except Exception as e:
        print(f"✗ Webcam test error: {e}")
        return False


def test_add_face(engine, image_path=None):
    """Test adding a face to the system"""
    print("\n" + "="*50)
    print("TEST 3: Add Face")
    print("="*50)
    
    if image_path is None:
        image_path = input("Enter path to image file (or press Enter to skip): ").strip()
        
    if not image_path or not os.path.exists(image_path):
        print("⊘ Skipping add face test (no image provided)")
        return False
    
    try:
        name = input("Enter person's name: ").strip()
        person_id = input("Enter person's ID (e.g., emp001): ").strip()
        
        if not name or not person_id:
            print("✗ Name and ID are required")
            return False
        
        result = engine.add_face(image_path, name, person_id)
        
        if result['success']:
            print(f"✓ {result['message']}")
            return True
        else:
            print(f"✗ {result['message']}")
            return False
            
    except Exception as e:
        print(f"✗ Error adding face: {e}")
        return False


def test_recognize_face(engine, image_path=None):
    """Test face recognition on an image"""
    print("\n" + "="*50)
    print("TEST 4: Face Recognition")
    print("="*50)
    
    if image_path is None:
        # Check if test_image.jpg exists from webcam test
        if os.path.exists('test_image.jpg'):
            use_test = input("Use 'test_image.jpg' from webcam test? (y/n): ").strip().lower()
            if use_test == 'y':
                image_path = 'test_image.jpg'
            else:
                image_path = input("Enter path to image file (or press Enter to skip): ").strip()
        else:
            image_path = input("Enter path to image file (or press Enter to skip): ").strip()
    
    if not image_path or not os.path.exists(image_path):
        print("⊘ Skipping recognition test (no image provided)")
        return False
    
    try:
        result = engine.recognize_faces(image_path=image_path)
        
        if result['success']:
            print(f"✓ Recognition completed")
            print(f"✓ Faces detected: {result['faces_detected']}")
            
            for i, face in enumerate(result['results'], 1):
                print(f"\n  Face #{i}:")
                print(f"    Name: {face['name']}")
                print(f"    ID: {face['person_id']}")
                print(f"    Confidence: {face['confidence']:.2%}")
                print(f"    Location: {face['location']}")
            
            # Show image with boxes
            image = cv2.imread(image_path)
            for face in result['results']:
                loc = face['location']
                name = face['name']
                confidence = face['confidence']
                
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(image, 
                            (loc['left'], loc['top']), 
                            (loc['right'], loc['bottom']), 
                            color, 2)
                
                label = f"{name} ({confidence:.2f})"
                cv2.putText(image, label, 
                          (loc['left'], loc['top'] - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            cv2.imshow('Recognition Result - Press any key to close', image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            return True
        else:
            print(f"✗ {result['message']}")
            return False
            
    except Exception as e:
        print(f"✗ Error during recognition: {e}")
        return False


def test_list_faces(engine):
    """Test listing all registered faces"""
    print("\n" + "="*50)
    print("TEST 5: List All Registered Faces")
    print("="*50)
    
    try:
        all_faces = engine.get_all_faces()
        
        if len(all_faces) == 0:
            print("⊘ No faces registered yet")
        else:
            print(f"✓ Total registered faces: {len(all_faces)}")
            for face in all_faces:
                print(f"  - {face['name']} (ID: {face['person_id']})")
        
        return True
    except Exception as e:
        print(f"✗ Error listing faces: {e}")
        return False


def run_all_tests():
    """Run all tests"""
    print("\n")
    print("╔" + "="*60 + "╗")
    print("║" + " "*15 + "FACE RECOGNITION ENGINE TEST" + " "*17 + "║")
    print("╚" + "="*60 + "╝")
    
    # Test 1: Initialize
    engine, success = test_basic_functionality()
    if not success:
        print("\n✗ Cannot continue - engine initialization failed")
        return
    
    # Test 2: List existing faces
    test_list_faces(engine)
    
    # Main menu
    while True:
        print("\n" + "="*50)
        print("Select a test:")
        print("="*50)
        print("1. Test Webcam Detection")
        print("2. Add Face from Image")
        print("3. Test Recognition on Image")
        print("4. List All Registered Faces")
        print("5. Run Quick Webcam Test")
        print("0. Exit")
        print("="*50)
        
        choice = input("Enter choice: ").strip()
        
        if choice == '1':
            test_webcam_detection(engine)
        elif choice == '2':
            test_add_face(engine)
        elif choice == '3':
            test_recognize_face(engine)
        elif choice == '4':
            test_list_faces(engine)
        elif choice == '5':
            print("\nQuick webcam test - checking if camera works...")
            print("Press 'q' to quit")
            cap = cv2.VideoCapture(0)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.imshow('Quick Test - Press Q to quit', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            cap.release()
            cv2.destroyAllWindows()
        elif choice == '0':
            print("\n✓ Testing completed. Goodbye!")
            break
        else:
            print("Invalid choice")
    
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Total registered faces: {len(engine.get_all_faces())}")
    print("="*50)


if __name__ == "__main__":
    # Check if required packages are installed
    print("Checking dependencies...")
    
    try:
        import face_recognition
        print("✓ face_recognition installed")
    except ImportError:
        print("✗ face_recognition not installed")
        print("  Install: pip install face-recognition")
    
    try:
        import cv2
        print("✓ opencv-python installed")
    except ImportError:
        print("✗ opencv-python not installed")
        print("  Install: pip install opencv-python")
    try:
        import numpy
        
        print("✓ numpy installed")
    except ImportError:
        print("✗ numpy not installed")
        print("  Install: pip install numpy")
    
    print("\nStarting tests...\n")
    run_all_tests()
    