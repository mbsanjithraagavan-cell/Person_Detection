import cv2
import numpy as np
import time
import os

class PersonDetector:
    def __init__(self, config_path="yolov3.cfg", weights_path="yolov3.weights", 
                 names_path="coco.names", confidence_threshold=0.5, nms_threshold=0.4):
        """
        Initialize the Person Detector
        
        Args:
            config_path: Path to YOLO config file
            weights_path: Path to YOLO weights file
            names_path: Path to class names file
            confidence_threshold: Minimum confidence for detection
            nms_threshold: Non-maximum suppression threshold
        """
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        
        # Check if files exist
        self._check_files([config_path, weights_path, names_path])
        
        # Load YOLO model
        print("Loading YOLO model...")
        self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
        
        # Get output layer names
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        
        # Load class names
        with open(names_path, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]
        
        # Person class ID in COCO dataset
        self.person_class_id = 0
        
        print("Model loaded successfully!")
    
    def _check_files(self, file_paths):
        """Check if required files exist"""
        for file_path in file_paths:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Required file not found: {file_path}")
    
    def detect_persons(self, frame):
        """
        Detect persons in a frame
        
        Args:
            frame: Input image frame
            
        Returns:
            tuple: (boxes, confidences, person_count)
        """
        height, width = frame.shape[:2]
        
        # Prepare input blob
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        
        # Parse detections
        boxes = []
        confidences = []
        class_ids = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                # Filter for person class with sufficient confidence
                if confidence > self.confidence_threshold and class_id == self.person_class_id:
                    # Get bounding box coordinates
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply Non-Maximum Suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, 
                                   self.confidence_threshold, self.nms_threshold)
        
        final_boxes = []
        final_confidences = []
        
        if len(indices) > 0:
            for i in indices.flatten():
                final_boxes.append(boxes[i])
                final_confidences.append(confidences[i])
        
        return final_boxes, final_confidences, len(final_boxes)
    
    def draw_detections(self, frame, boxes, confidences):
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: Input image frame
            boxes: List of bounding boxes
            confidences: List of confidence scores
            
        Returns:
            frame: Frame with drawn detections
        """
        for i, (box, confidence) in enumerate(zip(boxes, confidences)):
            x, y, w, h = box
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label
            label = f"Person: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x, y - label_size[1] - 10), 
                         (x + label_size[0], y), (0, 255, 0), -1)
            cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 0, 0), 2)
        
        return frame

class VideoProcessor:
    def __init__(self, detector, video_source=0):
        """
        Initialize Video Processor
        
        Args:
            detector: PersonDetector instance
            video_source: Video source (0 for webcam, path for file, URL for IP camera)
        """
        self.detector = detector
        self.video_source = video_source
        self.cap = None
        self.fps_counter = 0
        self.start_time = time.time()
        
    def start_detection(self):
        """Start the person detection process"""
        # Initialize video capture
        self.cap = cv2.VideoCapture(self.video_source)
        
        if not self.cap.isOpened():
            print(f"Error: Could not open video source: {self.video_source}")
            return
        
        # Set video properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Starting person detection... Press 'q' to quit")
        
        previous_count = 0
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame")
                    break
                
                # Detect persons
                start_time = time.time()
                boxes, confidences, person_count = self.detector.detect_persons(frame)
                detection_time = time.time() - start_time
                
                # Draw detections
                frame = self.detector.draw_detections(frame, boxes, confidences)
                
                # Calculate FPS
                self.fps_counter += 1
                elapsed_time = time.time() - self.start_time
                if elapsed_time > 1.0:
                    fps = self.fps_counter / elapsed_time
                    self.fps_counter = 0
                    self.start_time = time.time()
                else:
                    fps = 0
                
                # Display information
                cv2.putText(frame, f"Person Count: {person_count}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Detection Time: {detection_time:.3f}s", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Print count changes
                if person_count != previous_count:
                    print(f"Person count changed: {previous_count} -> {person_count}")
                    previous_count = person_count
                
                # Display frame
                cv2.imshow("Person Detection", frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Quitting...")
                    break
                    
        except KeyboardInterrupt:
            print("Interrupted by user")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()

def create_coco_names_file():
    """Create the COCO names file if it doesn't exist"""
    coco_names = [
        "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
        "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush"
    ]
    
    if not os.path.exists("coco.names"):
        with open("coco.names", "w") as f:
            for name in coco_names:
                f.write(name + "\n")
        print("Created coco.names file")

def main():
    """Main function"""
    # Create COCO names file if it doesn't exist
    create_coco_names_file()
    
    try:
        # Initialize detector
        detector = PersonDetector(
            config_path="yolov3.cfg",
            weights_path="yolov3.weights",
            names_path="coco.names",
            confidence_threshold=0.5,
            nms_threshold=0.4
        )
        
        # Choose video source
        print("Choose video source:")
        print("1. Webcam (default)")
        print("2. IP Camera")
        print("3. Video file")
        
        choice = input("Enter choice (1-3) or press Enter for webcam: ").strip()
        
        if choice == "2":
            ip_url = input("Enter IP camera URL (e.g., http://192.168.1.100:8080/video): ")
            video_source = ip_url
        elif choice == "3":
            file_path = input("Enter video file path: ")
            video_source = file_path
        else:
            video_source = 0  # Default webcam
        
        # Start video processing
        processor = VideoProcessor(detector, video_source)
        processor.start_detection()
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nPlease ensure you have downloaded the required files:")
        print("1. yolov3.weights from https://pjreddie.com/media/files/yolov3.weights")
        print("2. yolov3.cfg (you already have this)")
        print("3. coco.names (will be created automatically)")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
