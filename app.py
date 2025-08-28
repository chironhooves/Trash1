import streamlit as st
import cv2
import numpy as np
import torch
import clip
from PIL import Image
import threading
import time
from collections import deque, Counter
import os
from io import BytesIO
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

@dataclass
class WasteDetection:
    """Data class for waste detection results"""
    category: str
    confidence: float
    is_organic: bool
    is_biodegradable: bool
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]

class FullFrameWasteDetector:
    def __init__(self, device: str = None):
        """Initialize CLIP-based full-frame waste detector"""
        # Set device
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Using device: {self.device}")
        
        # Load CLIP model
        try:
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            print("✅ CLIP model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading CLIP model: {e}")
            raise
        
        # Define comprehensive waste categories with organic/biodegradable classification
        self.waste_categories = {
            # ORGANIC & BIODEGRADABLE
            'apple': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'banana': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'orange': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'fruit peel': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'vegetable scraps': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'food waste': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'bread': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'eggshell': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'coffee grounds': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'tea bag': {'organic': True, 'biodegradable': True, 'color': (0, 255, 0)},
            'napkin': {'organic': True, 'biodegradable': True, 'color': (124, 252, 0)},
            'tissue paper': {'organic': True, 'biodegradable': True, 'color': (124, 252, 0)},
            'paper towel': {'organic': True, 'biodegradable': True, 'color': (124, 252, 0)},
            'cardboard': {'organic': True, 'biodegradable': True, 'color': (160, 82, 45)},
            'newspaper': {'organic': True, 'biodegradable': True, 'color': (211, 211, 211)},
            'paper': {'organic': True, 'biodegradable': True, 'color': (255, 255, 255)},
            'leaves': {'organic': True, 'biodegradable': True, 'color': (34, 139, 34)},
            'wood': {'organic': True, 'biodegradable': True, 'color': (139, 69, 19)},
            
            # ORGANIC & PARTIALLY BIODEGRADABLE
            'pizza box': {'organic': True, 'biodegradable': True, 'color': (255, 165, 0)},
            'food container': {'organic': False, 'biodegradable': False, 'color': (255, 140, 0)},
            
            # INORGANIC & NON-BIODEGRADABLE
            'plastic bottle': {'organic': False, 'biodegradable': False, 'color': (255, 0, 0)},
            'plastic container': {'organic': False, 'biodegradable': False, 'color': (255, 0, 0)},
            'plastic bag': {'organic': False, 'biodegradable': False, 'color': (220, 20, 60)},
            'plastic cup': {'organic': False, 'biodegradable': False, 'color': (255, 69, 0)},
            'plastic wrapper': {'organic': False, 'biodegradable': False, 'color': (255, 20, 147)},
            'styrofoam': {'organic': False, 'biodegradable': False, 'color': (255, 105, 180)},
            'aluminum can': {'organic': False, 'biodegradable': False, 'color': (192, 192, 192)},
            'metal can': {'organic': False, 'biodegradable': False, 'color': (169, 169, 169)},
            'metal bottle': {'organic': False, 'biodegradable': False, 'color': (128, 128, 128)},
            'glass bottle': {'organic': False, 'biodegradable': False, 'color': (0, 128, 0)},
            'glass jar': {'organic': False, 'biodegradable': False, 'color': (0, 100, 0)},
            'battery': {'organic': False, 'biodegradable': False, 'color': (255, 255, 0)},
            'phone': {'organic': False, 'biodegradable': False, 'color': (75, 0, 130)},
            'cigarette butt': {'organic': False, 'biodegradable': False, 'color': (139, 69, 19)},
            'bottle cap': {'organic': False, 'biodegradable': False, 'color': (255, 0, 255)},
            'straw': {'organic': False, 'biodegradable': False, 'color': (255, 20, 147)},
            'utensils': {'organic': False, 'biodegradable': False, 'color': (105, 105, 105)},
            'foil': {'organic': False, 'biodegradable': False, 'color': (192, 192, 192)},
            'wire': {'organic': False, 'biodegradable': False, 'color': (0, 0, 0)},
            'electronic device': {'organic': False, 'biodegradable': False, 'color': (25, 25, 112)},
        }
        
        # Create detection prompts
        self.waste_prompts = []
        self.category_mapping = {}
        
        for i, category in enumerate(self.waste_categories.keys()):
            prompt = f"a photo of {category} trash"
            self.waste_prompts.append(prompt)
            self.category_mapping[i] = category
        
        # Add non-waste prompts
        self.non_waste_prompts = [
            "clean surface", "empty floor", "blank wall", "nothing", 
            "background", "furniture", "clean table", "empty space"
        ]
        
        # All prompts combined
        self.all_prompts = self.waste_prompts + self.non_waste_prompts
        
        # Encode text prompts
        with torch.no_grad():
            self.text_features = clip.tokenize(self.all_prompts).to(self.device)
            self.encoded_text = self.model.encode_text(self.text_features)
            self.encoded_text = self.encoded_text / self.encoded_text.norm(dim=-1, keepdim=True)
        
        # Detection parameters
        self.confidence_threshold = 0.15
        self.nms_threshold = 0.4
        self.min_detection_size = 30
        
        # Sliding window parameters for detection
        self.window_sizes = [(64, 64), (96, 96), (128, 128), (160, 160)]
        self.stride = 32
    
    def preprocess_image_for_clip(self, image_region):
        """Preprocess image region for CLIP"""
        try:
            if len(image_region.shape) == 3:
                rgb_image = cv2.cvtColor(image_region, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image_region
            
            pil_image = Image.fromarray(rgb_image)
            processed_image = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            return processed_image
        except Exception as e:
            print(f"Error preprocessing image for CLIP: {e}")
            return None
    
    def sliding_window_detection(self, frame):
        """Detect waste using sliding window approach"""
        height, width = frame.shape[:2]
        detections = []
        
        for window_size in self.window_sizes:
            w_size, h_size = window_size
            
            for y in range(0, height - h_size + 1, self.stride):
                for x in range(0, width - w_size + 1, self.stride):
                    # Extract window
                    window = frame[y:y+h_size, x:x+w_size]
                    
                    # Skip if window is too small
                    if window.shape[0] < self.min_detection_size or window.shape[1] < self.min_detection_size:
                        continue
                    
                    # Classify window
                    detection = self.classify_window(window, (x, y, x+w_size, y+h_size))
                    
                    if detection and detection.confidence > self.confidence_threshold:
                        detections.append(detection)
        
        # Apply Non-Maximum Suppression
        detections = self.apply_nms(detections)
        
        return detections
    
    def classify_window(self, window, bbox):
        """Classify a single window"""
        processed_image = self.preprocess_image_for_clip(window)
        if processed_image is None:
            return None
        
        try:
            with torch.no_grad():
                # Encode image
                image_features = self.model.encode_image(processed_image)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                # Calculate similarities
                similarities = (100.0 * image_features @ self.encoded_text.T).softmax(dim=-1)
                similarities = similarities.cpu().numpy()[0]
                
                # Find best match
                best_idx = np.argmax(similarities)
                confidence = similarities[best_idx]
                
                # Check if it's waste
                if best_idx < len(self.waste_prompts):
                    category = self.category_mapping[best_idx]
                    waste_info = self.waste_categories[category]
                    
                    x1, y1, x2, y2 = bbox
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    
                    detection = WasteDetection(
                        category=category,
                        confidence=float(confidence),
                        is_organic=waste_info['organic'],
                        is_biodegradable=waste_info['biodegradable'],
                        bbox=bbox,
                        center=center
                    )
                    
                    return detection
                
        except Exception as e:
            print(f"Error in window classification: {e}")
        
        return None
    
    def apply_nms(self, detections):
        """Apply Non-Maximum Suppression to remove overlapping detections"""
        if not detections:
            return []
        
        # Convert to format suitable for NMS
        boxes = np.array([det.bbox for det in detections])
        scores = np.array([det.confidence for det in detections])
        
        # Apply NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(), 
            scores.tolist(), 
            self.confidence_threshold, 
            self.nms_threshold
        )
        
        if len(indices) > 0:
            indices = indices.flatten()
            return [detections[i] for i in indices]
        
        return []
    
    def analyze_full_frame(self, frame):
        """Analyze full frame for waste detection"""
        # Use sliding window detection
        detections = self.sliding_window_detection(frame)
        
        # Also analyze the full frame
        full_frame_detection = self.classify_window(frame, (0, 0, frame.shape[1], frame.shape[0]))
        if full_frame_detection and full_frame_detection.confidence > self.confidence_threshold:
            detections.append(full_frame_detection)
        
        return detections
    
    def get_waste_summary(self, detections):
        """Get comprehensive waste analysis summary"""
        if not detections:
            return {
                'total_items': 0,
                'organic_count': 0,
                'inorganic_count': 0,
                'biodegradable_count': 0,
                'non_biodegradable_count': 0,
                'categories': [],
                'organic_items': [],
                'inorganic_items': [],
                'biodegradable_items': [],
                'non_biodegradable_items': []
            }
        
        organic_items = [d for d in detections if d.is_organic]
        inorganic_items = [d for d in detections if not d.is_organic]
        biodegradable_items = [d for d in detections if d.is_biodegradable]
        non_biodegradable_items = [d for d in detections if not d.is_biodegradable]
        
        return {
            'total_items': len(detections),
            'organic_count': len(organic_items),
            'inorganic_count': len(inorganic_items),
            'biodegradable_count': len(biodegradable_items),
            'non_biodegradable_count': len(non_biodegradable_items),
            'categories': [d.category for d in detections],
            'organic_items': [d.category for d in organic_items],
            'inorganic_items': [d.category for d in inorganic_items],
            'biodegradable_items': [d.category for d in biodegradable_items],
            'non_biodegradable_items': [d.category for d in non_biodegradable_items]
        }
    
    def draw_detections(self, frame, detections):
        """Draw detection results on frame"""
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            # Get color based on organic/biodegradable status
            if detection.is_organic and detection.is_biodegradable:
                color = (0, 255, 0)  # Green for organic & biodegradable
                label_bg = "🌱 ORGANIC & BIODEGRADABLE"
            elif detection.is_organic and not detection.is_biodegradable:
                color = (0, 255, 255)  # Yellow for organic but not biodegradable
                label_bg = "🍃 ORGANIC"
            elif not detection.is_organic and detection.is_biodegradable:
                color = (255, 165, 0)  # Orange for inorganic but biodegradable
                label_bg = "♻️ BIODEGRADABLE"
            else:
                color = (0, 0, 255)  # Red for inorganic & non-biodegradable
                label_bg = "🚫 INORGANIC & NON-BIODEGRADABLE"
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Prepare labels
            category_display = detection.category.replace('_', ' ').title()
            confidence_text = f"{detection.confidence:.1%}"
            
            # Draw category label
            label_text = f"{category_display} ({confidence_text})"
            text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Background for category text
            cv2.rectangle(frame, (x1, y1 - 50), (x1 + max(text_size[0], 200) + 10, y1), color, -1)
            cv2.putText(frame, label_text, (x1 + 5, y1 - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw classification label
            class_text_size = cv2.getTextSize(label_bg, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            cv2.putText(frame, label_bg, (x1 + 5, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Draw center point
            center_x, center_y = detection.center
            cv2.circle(frame, (center_x, center_y), 5, color, -1)
        
        return frame
    
    def draw_summary_panel(self, frame, summary):
        """Draw comprehensive summary panel"""
        height, width = frame.shape[:2]
        
        # Panel dimensions
        panel_width = 350
        panel_height = 180
        
        # Draw panel background
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (255, 255, 255), 2)
        
        # Draw summary text
        y_offset = 30
        font_scale = 0.5
        
        cv2.putText(frame, "🗑️ WASTE ANALYSIS SUMMARY", 
                   (width - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
        y_offset += 25
        
        cv2.putText(frame, f"Total Items Detected: {summary['total_items']}", 
                   (width - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y_offset += 20
        
        cv2.putText(frame, f"🌱 Organic: {summary['organic_count']}", 
                   (width - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        y_offset += 18
        
        cv2.putText(frame, f"🏭 Inorganic: {summary['inorganic_count']}", 
                   (width - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        y_offset += 18
        
        cv2.putText(frame, f"♻️ Biodegradable: {summary['biodegradable_count']}", 
                   (width - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        y_offset += 18
        
        cv2.putText(frame, f"🚫 Non-Biodegradable: {summary['non_biodegradable_count']}", 
                   (width - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        y_offset += 25
        
        # Show some detected categories
        if summary['categories']:
            cv2.putText(frame, "Recent Detections:", 
                       (width - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_offset += 15
            
            categories = list(set(summary['categories']))[:3]  # Show up to 3 unique categories
            for category in categories:
                display_cat = category.replace('_', ' ').title()[:25]  # Truncate long names
                cv2.putText(frame, f"• {display_cat}", 
                           (width - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1)
                y_offset += 12
        
        return frame

class WasteStreamlitInterface:
    def __init__(self):
        """Initialize the Waste Streamlit interface"""
        self.detector = None
        self.camera_active = False
        self.current_frame = None
        self.latest_detections = []
        self.latest_summary = {}
        
        # Initialize session state
        if 'camera_running' not in st.session_state:
            st.session_state.camera_running = False
        if 'camera_index' not in st.session_state:
            st.session_state.camera_index = 0
        if 'captured_images' not in st.session_state:
            st.session_state.captured_images = []
        if 'analysis_history' not in st.session_state:
            st.session_state.analysis_history = []
        if 'last_error' not in st.session_state:
            st.session_state.last_error = None
        if 'confidence_threshold' not in st.session_state:
            st.session_state.confidence_threshold = 0.15
        
    def initialize_detector(self):
        """Initialize the waste detector"""
        if self.detector is None:
            try:
                self.detector = FullFrameWasteDetector()
                self.detector.confidence_threshold = st.session_state.confidence_threshold
                return True
            except Exception as e:
                st.session_state.last_error = f"Error initializing detector: {e}"
                return False
        return True
    
    def get_available_cameras(self):
        """Get list of available cameras"""
        available_cameras = []
        for i in range(4):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available_cameras.append(i)
                cap.release()
        return available_cameras
    
    def create_sidebar_controls(self):
        """Create the sidebar with controls"""
        st.sidebar.title("🗑️ AI Waste Detection")
        st.sidebar.markdown("*Full-frame organic/inorganic classification*")
        
        # Error display
        if st.session_state.last_error:
            st.sidebar.error(st.session_state.last_error)
            if st.sidebar.button("Clear Error"):
                st.session_state.last_error = None
                st.rerun()
        
        # Camera Selection
        st.sidebar.subheader("📹 Camera Setup")
        available_cameras = self.get_available_cameras()
        
        if available_cameras:
            camera_options = {f"Camera {i}": i for i in available_cameras}
            selected_camera_name = st.sidebar.selectbox(
                "Select camera:",
                options=list(camera_options.keys()),
                index=0
            )
            new_camera_index = camera_options[selected_camera_name]
            
            if new_camera_index != st.session_state.camera_index:
                if st.session_state.camera_running:
                    st.session_state.camera_running = False
                st.session_state.camera_index = new_camera_index
        else:
            st.sidebar.warning("⚠️ No cameras detected")
        
        st.sidebar.divider()
        
        # Detection Settings
        st.sidebar.subheader("🎛️ Detection Settings")
        
        new_threshold = st.sidebar.slider(
            "Detection Sensitivity:",
            min_value=0.05,
            max_value=0.40,
            value=st.session_state.confidence_threshold,
            step=0.02,
            format="%.2f"
        )
        
        if new_threshold != st.session_state.confidence_threshold:
            st.session_state.confidence_threshold = new_threshold
            if self.detector:
                self.detector.confidence_threshold = new_threshold
        
        st.sidebar.divider()
        
        # Camera Controls
        st.sidebar.subheader("🎬 Live Detection")
        
        if not available_cameras:
            st.sidebar.error("No cameras available")
        else:
            col1, col2 = st.sidebar.columns(2)
            
            with col1:
                if st.button("▶️ Start", disabled=st.session_state.camera_running):
                    st.session_state.camera_running = True
                    st.session_state.last_error = None
                    st.rerun()
            
            with col2:
                if st.button("⏹️ Stop", disabled=not st.session_state.camera_running):
                    st.session_state.camera_running = False
                    st.rerun()
        
        # Capture Controls
        if st.sidebar.button("📸 Capture Analysis", disabled=not st.session_state.camera_running):
            self.capture_current_analysis()
        
        if st.sidebar.button("🗑️ Clear History", disabled=len(st.session_state.captured_images)==0):
            st.session_state.captured_images = []
            st.session_state.analysis_history = []
            st.rerun()
        
        # File Upload
        st.sidebar.divider()
        st.sidebar.subheader("📁 Analyze Image")
        uploaded_file = st.sidebar.file_uploader(
            "Upload waste image:",
            type=['png', 'jpg', 'jpeg', 'bmp']
        )
        
        if uploaded_file is not None:
            self.process_uploaded_image(uploaded_file)
        
        # Classification Guide
        st.sidebar.divider()
        st.sidebar.subheader("ℹ️ Classification Guide")
        
        st.sidebar.markdown("""
        **🌱 Organic & Biodegradable:**
        - Food scraps, fruit peels
        - Paper, cardboard, leaves
        - Natural materials
        
        **🍃 Organic Only:**
        - Processed organic items
        - Food containers with residue
        
        **♻️ Biodegradable Only:**
        - Some paper products
        - Natural fibers
        
        **🚫 Inorganic & Non-Biodegradable:**
        - Plastics, metals, glass
        - Electronics, batteries
        - Synthetic materials
        """)
    
    def process_uploaded_image(self, uploaded_file):
        """Process uploaded image"""
        if not self.initialize_detector():
            st.error(st.session_state.last_error)
            return
        
        try:
            image = Image.open(uploaded_file)
            opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            with st.spinner("Analyzing image for waste..."):
                detections = self.detector.analyze_full_frame(opencv_image)
                summary = self.detector.get_waste_summary(detections)
            
            result_image = self.detector.draw_detections(opencv_image.copy(), detections)
            result_image = self.detector.draw_summary_panel(result_image, summary)
            
            result_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
            
            analysis_data = {
                'timestamp': datetime.now(),
                'image': result_image_rgb,
                'original_image': np.array(image),
                'detections': detections,
                'summary': summary,
                'filename': uploaded_file.name
            }
            
            st.session_state.captured_images.append(analysis_data)
            st.session_state.analysis_history.append(analysis_data)
            
            st.success(f"✅ Found {summary['total_items']} waste items ({summary['organic_count']} organic, {summary['inorganic_count']} inorganic)")
            
        except Exception as e:
            st.error(f"Error processing image: {e}")
    
    def capture_current_analysis(self):
        """Capture current analysis"""
        if hasattr(self, 'current_frame') and hasattr(self, 'latest_detections'):
            try:
                analysis_data = {
                    'timestamp': datetime.now(),
                    'image': self.current_frame,
                    'original_image': self.current_frame,
                    'detections': self.latest_detections,
                    'summary': self.latest_summary,
                    'source': 'camera'
                }
                
                st.session_state.captured_images.append(analysis_data)
                st.session_state.analysis_history.append(analysis_data)
                
                st.success(f"📸 Captured: {self.latest_summary.get('total_items', 0)} items detected")
                
            except Exception as e:
                st.error(f"Error capturing: {e}")
    
    def run_camera_feed(self, placeholder):
        """Run camera feed"""
        if not self.initialize_detector():
            st.error(st.session_state.last_error)
            return
        
        cap = cv2.VideoCapture(st.session_state.camera_index)
        
        if not cap.isOpened():
            st.error(f"Could not open camera {st.session_state.camera_index}")
            st.session_state.camera_running = False
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        frame_count = 0
        
        try:
            while st.session_state.camera_running:
                ret, frame = cap.read()
                if not ret:
                    st.error("Could not read frame")
                    break
                
                # Analyze every 10th frame for performance
                if frame_count % 10 == 0:
                    try:
                        detections = self.detector.analyze_full_frame(frame)
                        summary = self.detector.get_waste_summary(detections)
                        
                        self.latest_detections = detections
                        self.latest_summary = summary
                        
                    except Exception as e:
                        st.error(f"Analysis error: {e}")
                        detections = []
                        summary = {'total_items': 0}
                
                # Draw results on frame
                if 'detections' in locals():
                    display_frame = self.detector.draw_detections(frame.copy(), detections)
                    display_frame = self.detector.draw_summary_panel(display_frame, summary)
                else:
                    display_frame = frame
                
                # Convert BGR to RGB for Streamlit
                display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                
                # Store current frame
                self.current_frame = display_frame_rgb
                
                # Display frame
                placeholder.image(display_frame_rgb, channels="RGB", use_container_width=True)
                
                frame_count += 1
                time.sleep(0.033)  # ~30 FPS
                
        except Exception as e:
            st.error(f"Camera error: {e}")
        finally:
            cap.release()
            st.session_state.camera_running = False
    
    def display_analysis_dashboard(self):
        """Display comprehensive analysis dashboard"""
        if not st.session_state.analysis_history:
            st.info("📊 No analysis data available. Upload an image or capture from camera to see dashboard.")
            return
        
        st.subheader("📊 Waste Analysis Dashboard")
        
        # Get latest analysis
        latest_analysis = st.session_state.analysis_history[-1]
        summary = latest_analysis['summary']
        
        # Display key metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Total Items", summary.get('total_items', 0))
        
        with col2:
            organic_count = summary.get('organic_count', 0)
            st.metric("🌱 Organic", organic_count, 
                     delta="Good for composting" if organic_count > 0 else None)
        
        with col3:
            inorganic_count = summary.get('inorganic_count', 0)
            st.metric("🏭 Inorganic", inorganic_count,
                     delta="Needs proper disposal" if inorganic_count > 0 else None)
        
        with col4:
            biodegradable_count = summary.get('biodegradable_count', 0)
            st.metric("♻️ Biodegradable", biodegradable_count,
                     delta="Environmentally friendly" if biodegradable_count > 0 else None)
        
        with col5:
            non_biodegradable_count = summary.get('non_biodegradable_count', 0)
            st.metric("🚫 Non-Biodegradable", non_biodegradable_count,
                     delta="Long-term impact" if non_biodegradable_count > 0 else None)
        
        # Organic vs Inorganic Chart
        col1, col2 = st.columns(2)
        
        with col1:
            if summary.get('organic_count', 0) > 0 or summary.get('inorganic_count', 0) > 0:
                st.subheader("🌿 Organic vs Inorganic Distribution")
                
                organic_inorganic_data = {
                    'Type': ['Organic', 'Inorganic'],
                    'Count': [summary.get('organic_count', 0), summary.get('inorganic_count', 0)]
                }
                
                fig = px.pie(
                    values=organic_inorganic_data['Count'],
                    names=organic_inorganic_data['Type'],
                    color_discrete_map={'Organic': '#00ff00', 'Inorganic': '#ff0000'},
                    title="Organic vs Inorganic Waste"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if summary.get('biodegradable_count', 0) > 0 or summary.get('non_biodegradable_count', 0) > 0:
                st.subheader("♻️ Biodegradability Analysis")
                
                biodegradable_data = {
                    'Type': ['Biodegradable', 'Non-Biodegradable'],
                    'Count': [summary.get('biodegradable_count', 0), summary.get('non_biodegradable_count', 0)]
                }
                
                fig = px.pie(
                    values=biodegradable_data['Count'],
                    names=biodegradable_data['Type'],
                    color_discrete_map={'Biodegradable': '#32cd32', 'Non-Biodegradable': '#dc143c'},
                    title="Biodegradability Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Environmental Impact Analysis
        st.subheader("🌍 Environmental Impact Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**🌱 Eco-Friendly Items (Organic & Biodegradable):**")
            eco_friendly_items = [item for item in summary.get('organic_items', []) 
                                 if item in summary.get('biodegradable_items', [])]
            if eco_friendly_items:
                for item in set(eco_friendly_items):
                    count = eco_friendly_items.count(item)
                    st.write(f"• {item.replace('_', ' ').title()}: {count}")
            else:
                st.write("No eco-friendly items detected")
        
        with col2:
            st.write("**🚫 Environmentally Harmful Items:**")
            harmful_items = [item for item in summary.get('inorganic_items', []) 
                           if item in summary.get('non_biodegradable_items', [])]
            if harmful_items:
                for item in set(harmful_items):
                    count = harmful_items.count(item)
                    st.write(f"• {item.replace('_', ' ').title()}: {count}")
            else:
                st.write("No harmful items detected")
        
        # Detailed Category Breakdown
        if summary.get('categories'):
            st.subheader("📋 Detailed Category Breakdown")
            
            categories = summary['categories']
            category_counts = Counter(categories)
            
            # Create dataframe for better display
            category_data = []
            for category, count in category_counts.items():
                # Determine classification
                if category in summary.get('organic_items', []) and category in summary.get('biodegradable_items', []):
                    classification = "🌱 Organic & Biodegradable"
                elif category in summary.get('organic_items', []):
                    classification = "🍃 Organic"
                elif category in summary.get('biodegradable_items', []):
                    classification = "♻️ Biodegradable"
                else:
                    classification = "🚫 Inorganic & Non-Biodegradable"
                
                category_data.append({
                    'Item': category.replace('_', ' ').title(),
                    'Count': count,
                    'Classification': classification
                })
            
            df = pd.DataFrame(category_data)
            st.dataframe(df, use_container_width=True)
        
        # Disposal Recommendations
        st.subheader("💡 Disposal Recommendations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**🌱 Compost Bin:**")
            compostable = [item for item in summary.get('organic_items', []) 
                          if item in summary.get('biodegradable_items', [])]
            if compostable:
                for item in set(compostable):
                    st.write(f"• {item.replace('_', ' ').title()}")
            else:
                st.write("No compostable items found")
        
        with col2:
            st.write("**♻️ Recycling/Special Disposal:**")
            recyclable = summary.get('inorganic_items', [])
            if recyclable:
                for item in set(recyclable):
                    st.write(f"• {item.replace('_', ' ').title()}")
            else:
                st.write("No recyclable items found")
    
    def display_history(self):
        """Display analysis history"""
        if not st.session_state.captured_images:
            st.info("📷 No captured analyses available. Upload images or capture from camera.")
            return
        
        st.subheader("📸 Analysis History")
        
        # Display captured images in reverse chronological order
        for i, analysis in enumerate(reversed(st.session_state.captured_images)):
            with st.expander(f"Analysis {len(st.session_state.captured_images) - i} - {analysis['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.image(analysis['image'], caption="Detection Results", use_container_width=True)
                
                with col2:
                    summary = analysis['summary']
                    st.write("**Detection Summary:**")
                    st.write(f"Total Items: {summary.get('total_items', 0)}")
                    st.write(f"🌱 Organic: {summary.get('organic_count', 0)}")
                    st.write(f"🏭 Inorganic: {summary.get('inorganic_count', 0)}")
                    st.write(f"♻️ Biodegradable: {summary.get('biodegradable_count', 0)}")
                    st.write(f"🚫 Non-Biodegradable: {summary.get('non_biodegradable_count', 0)}")
                    
                    if summary.get('categories'):
                        st.write("**Detected Items:**")
                        categories = summary['categories']
                        category_counts = Counter(categories)
                        for category, count in category_counts.most_common(5):
                            st.write(f"• {category.replace('_', ' ').title()}: {count}")
                
                # Environmental impact summary
                st.write("**Environmental Impact:**")
                organic_biodegradable = len([item for item in summary.get('organic_items', []) 
                                           if item in summary.get('biodegradable_items', [])])
                inorganic_non_biodegradable = len([item for item in summary.get('inorganic_items', []) 
                                                 if item in summary.get('non_biodegradable_items', [])])
                
                if organic_biodegradable > 0:
                    st.success(f"✅ {organic_biodegradable} eco-friendly items detected")
                if inorganic_non_biodegradable > 0:
                    st.warning(f"⚠️ {inorganic_non_biodegradable} environmentally harmful items detected")
    
    def run_app(self):
        """Run the main Streamlit application"""
        st.set_page_config(
            page_title="AI Waste Detection System",
            page_icon="🗑️",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Custom CSS
        st.markdown("""
        <style>
        .main-header {
            text-align: center;
            padding: 2rem 0;
            background: linear-gradient(90deg, #00C853, #64DD17);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3rem;
            font-weight: bold;
        }
        .subtitle {
            text-align: center;
            color: #666;
            font-size: 1.2rem;
            margin-bottom: 2rem;
        }
        .metric-card {
            background: #f0f2f6;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #00C853;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # Header
        st.markdown('<h1 class="main-header">🗑️ AI Waste Detection & Classification</h1>', unsafe_allow_html=True)
        st.markdown('<p class="subtitle">Advanced organic/inorganic and biodegradable classification system</p>', unsafe_allow_html=True)
        
        # Create sidebar
        self.create_sidebar_controls()
        
        # Main content area
        tab1, tab2, tab3 = st.tabs(["📹 Live Detection", "📊 Environmental Dashboard", "📸 Analysis History"])
        
        with tab1:
            if st.session_state.camera_running:
                st.info("🎥 Live detection is running. AI is analyzing the camera feed for waste items.")
                camera_placeholder = st.empty()
                
                # Run camera feed
                self.run_camera_feed(camera_placeholder)
            else:
                st.info("📷 Camera is not active. Use the sidebar to start live detection or upload an image.")
                
                # Show recent analysis if available
                if st.session_state.captured_images:
                    st.subheader("🔍 Latest Detection Results")
                    latest = st.session_state.captured_images[-1]
                    
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.image(latest['image'], caption="Latest Analysis", use_container_width=True)
                    
                    with col2:
                        summary = latest['summary']
                        st.metric("Items Detected", summary.get('total_items', 0))
                        
                        st.write("**Classification:**")
                        st.write(f"🌱 Organic: {summary.get('organic_count', 0)}")
                        st.write(f"🏭 Inorganic: {summary.get('inorganic_count', 0)}")
                        st.write(f"♻️ Biodegradable: {summary.get('biodegradable_count', 0)}")
                        st.write(f"🚫 Non-Biodegradable: {summary.get('non_biodegradable_count', 0)}")
        
        with tab2:
            self.display_analysis_dashboard()
        
        with tab3:
            self.display_history()
        
        # Footer
        st.markdown("---")
        st.markdown("*Powered by OpenAI CLIP • Advanced Computer Vision • Environmental Impact Analysis*")

def main():
    """Main function"""
    # Check dependencies
    try:
        import torch
        import clip
    except ImportError:
        st.error("Missing dependencies. Please install: `pip install torch clip-by-openai`")
        st.stop()
    
    # Initialize and run app
    app = WasteStreamlitInterface()
    app.run_app()

if __name__ == "__main__":
    main()