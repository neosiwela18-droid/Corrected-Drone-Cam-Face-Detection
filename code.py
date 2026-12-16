import socket
import threading
import numpy as np
from deepface import DeepFace
import cv2 as cv
import time
import os
from deepface.modules.exceptions import FaceNotDetected

img1_path = r"training_image.jpg"

result = DeepFace.represent(
    img_path=img1_path,
    model_name="ArcFace",
    detector_backend="retinaface",
    enforce_detection=True,
)

vec_a = np.array(result[0]["embedding"])
confidence = result[0]["face_confidence"]

print(f"Face detected! Confidence: {confidence:.2%}")
print(f"Vector dimensions:         {len(vec_a)}")
print(f"First 5 numbers:           {np.round(vec_a[:5], 4)}")
print(f"Vector magnitude:          {np.linalg.norm(vec_a):.4f}")

np.save("vec_a.npy", vec_a)
print("Saved vec_a.npy! Ready for Image 2.")


'''
Here Is neo_vec
'''

DRONE_IP = "192.168.1.1"
HEARTBEAT_PORT = 7099
STREAM_URL = f"rtsp://{DRONE_IP}:7070/webcam"

running_time = True

def send_heartbeat():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    playload = bytes([0x01, 0x01])
    while running_time:
        try:
            sock.sendto(playload, (DRONE_IP, HEARTBEAT_PORT))
        
        except Exception as e:
            print(f'Heartbeat error: {e}')
        
        time.sleep(1.0)
    sock.close()
    
hb_thread = threading.Thread(target=send_heartbeat, daemon=True)
hb_thread.start()

time.sleep(1.0)


'''
From here we are running inference and streaming from the drone.
'''

neo_vec = np.load("vec_a.npy")    
cap = cv.VideoCapture(0)

solid = time.time()
folder_name = f'{r"choose_a_folder_every_run_will_have_a_folder_thats_unique"}_{solid}'

os.makedirs(folder_name, exist_ok=True)

if not cap.isOpened():
    print('Error: 01')
    exit()
    
print("Connected! Press 'q' to quit.")

interval = 1.0
late = 0 
frame_count = 0
    
while True:
    success, frame = cap.read()
    if not success:
        print("Dropped frame or stream ended...")   
        if cv.waitKey(100) & 0xFF == ord("q"):
            break
    
        continue
    
    current_time = time.time()
    if current_time - late >= interval:
        late = current_time
        frame_count += 1
        frame_name = f'frame_{frame_count:04d}.jpg'
        frame_path = os.path.join(folder_name, frame_name)
        y, x = frame.shape[:2]
        reshape = cv.resize(frame, (x, y))
        cv.imshow('Live Detection Cam', reshape) 
        
        print(f'Frame Count {frame_count}')
        
        try: 
            
            result = DeepFace.represent(
                                        img_path=frame,
                                        model_name="ArcFace",
                                        detector_backend="retinaface",
                                        enforce_detection=True,
                                        )
            
        except FaceNotDetected:
            print('Error No Face Detected in this frame Skipping')

        else:
            
            test_vec = np.array(result[0]['embedding'])
            dot_product = np.dot(neo_vec, test_vec)
            neo_magnitude = np.linalg.norm(neo_vec)
            test_magnitude = np.linalg.norm(test_vec)

            cosine_sim = dot_product / (neo_magnitude * test_magnitude)
            cosine_distance = 1 - cosine_sim

            THRESHOLD = 0.68
            if cosine_distance <= THRESHOLD:
                print('Match: This is Neo Siwela')
                cv.imwrite(frame_path, frame)
                
            else:
                print('No Match: This is not Neo Siwela')
        
    if frame_count == 20:
        break
                
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

'''
If the folder is empty due to no detections the folder will be deleted.
'''
    
if len(os.listdir(folder_name)) == 0:
    print(f'No detections made deleting {folder_name}')
    os.rmdir(folder_name)
        
running_time = False
cap.release()
cv.destroyAllWindows()
