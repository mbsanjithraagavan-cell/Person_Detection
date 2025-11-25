"""
Setup script for Person Detection Project
This script helps download required files and set up the project
Compatible with Windows, Mac, and Linux
"""

import os
import urllib.request
import sys
from pathlib import Path

def download_file(url, filename):
    """Download a file with progress indication"""
    def progress_hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, (downloaded * 100) // total_size)
            sys.stdout.write(f"\r{filename}: {percent}% [{downloaded}/{total_size} bytes]")
            sys.stdout.flush()
    
    try:
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename, progress_hook)
        print(f"\n✓ {filename} downloaded successfully!")
        return True
    except Exception as e:
        print(f"\n✗ Failed to download {filename}: {e}")
        return False

def check_opencv():
    """Check if OpenCV is installed"""
    try:
        import cv2
        print(f"✓ OpenCV version {cv2.__version__} is installed")
        return True
    except ImportError:
        print("✗ OpenCV is not installed")
        return False

def check_numpy():
    """Check if NumPy is installed"""
    try:
        import numpy
        print(f"✓ NumPy version {numpy.__version__} is installed")
        return True
    except ImportError:
        print("✗ NumPy is not installed")
        return False

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    os.system("pip install opencv-python numpy")

def create_project_structure():
    """Create project directory structure"""
    directories = ["models", "data", "output"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def main():
    """Main setup function"""
    print("=" * 50)
    print("Person Detection Project Setup")
    print("=" * 50)
    
    # Check current directory
    current_dir = Path.cwd()
    print(f"Setting up project in: {current_dir}")
    
    # Check dependencies
    print("\n1. Checking dependencies...")
    opencv_installed = check_opencv()
    numpy_installed = check_numpy()
    
    if not opencv_installed or not numpy_installed:
        install_choice = input("Install missing dependencies? (y/n): ").lower()
        if install_choice == 'y':
            install_requirements()
        else:
            print("Please install opencv-python and numpy manually:")
            print("pip install opencv-python numpy")
            return
    
    # Create project structure
    print("\n2. Creating project structure...")
    create_project_structure()
    
    # Download YOLO weights
    print("\n3. Downloading YOLO weights...")
    
    # Alternative download sources (original site is no longer available)
    weights_urls = [
        "https://github.com/patrick013/Object-Detection---Yolov3/raw/master/model/yolov3.weights",
        "https://sourceforge.net/projects/yolov3.mirror/files/v8/yolov3.weights/download"
    ]
    
    weights_file = "yolov3.weights"
    
    if os.path.exists(weights_file):
        print(f"✓ {weights_file} already exists")
    else:
        success = False
        for i, url in enumerate(weights_urls):
            print(f"Trying source {i+1}/{len(weights_urls)}...")
            success = download_file(url, weights_file)
            if success:
                break
        
        if not success:
            print("\n❌ Automatic download failed. Please download manually from one of these sources:")
            print("1. https://github.com/patrick013/Object-Detection---Yolov3/raw/master/model/yolov3.weights")
            print("2. https://sourceforge.net/projects/yolov3.mirror/files/v8/yolov3.weights/")
            print("3. https://www.kaggle.com/datasets/shivam316/yolov3-weights")
            print("4. https://github.com/shadiakiki1986/yolov3.weights/releases")
            print("\nSave the file as 'yolov3.weights' in your project directory.")
    
    # Check for config file
    print("\n4. Checking configuration files...")
    config_file = "yolov3.cfg"
    if os.path.exists(config_file):
        print(f"✓ {config_file} found")
    else:
        print(f"✗ {config_file} not found. Please ensure this file is in the project directory.")
    
    # Create COCO names file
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
    
    names_file = "coco.names"
    if not os.path.exists(names_file):
        with open(names_file, "w") as f:
            for name in coco_names:
                f.write(name + "\n")
        print(f"✓ Created {names_file}")
    else:
        print(f"✓ {names_file} already exists")
    
    # Summary
    print("\n" + "=" * 50)
    print("Setup Summary")
    print("=" * 50)
    
    required_files = ["yolov3.weights", "yolov3.cfg", "coco.names"]
    all_files_present = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} - MISSING")
            all_files_present = False
    
    if all_files_present:
        print("\n🎉 Setup complete! You can now run the person detection system.")
        print("Run: python person_detection.py")
    else:
        print("\n⚠️  Setup incomplete. Please ensure all required files are present.")
    
    print("\nProject structure:")
    print("├── person_detection.py")
    print("├── yolov3.cfg")
    print("├── yolov3.weights")
    print("├── coco.names")
    print("├── setup.py")
    print("├── models/")
    print("├── data/")
    print("└── output/")

if __name__ == "__main__":
    main()
