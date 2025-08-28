import cv2
import numpy as np
import torch
import clip
from PIL import Image
import time
from collections import deque, Counter
import os
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import threading

# Import FAISS with fallback
try:
    import faiss
    FAISS_AVAILABLE = True
    print("✅ FAISS available for faster similarity search")
except ImportError:
    FAISS_AVAILABLE = False
    print("⚠️ FAISS not available. Using standard similarity search. Install with: pip install faiss-cpu")

@dataclass
class WasteDetection:
    """Data class for waste detection results"""
    category: str
    confidence: float
    is_waste: bool
    material_type: str  # 'organic_biodegradable', 'organic_only', 'biodegradable_only', 'inorganic_nonbiodegradable'
    grid_position: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    is_uncertain: bool = False

class OptimizedAirportWasteDetector:
    def __init__(self, device: str = None, enable_optimization: bool = True):
        """Initialize optimized CLIP-based waste detector"""
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Using device: {self.device}")
        
        # Load CLIP model
        try:
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            
            # Apply optimizations if enabled and available
            if enable_optimization:
                # Set model to eval mode for inference
                self.model.eval()
                
                # Enable mixed precision if CUDA is available
                if self.device == "cuda":
                    print("⚡ Enabling mixed precision for faster inference")
                    # Use autocast for mixed precision
                    self.use_amp = True
                else:
                    self.use_amp = False
                
                # Try torch.jit.script for optimization (safer than torch.compile)
                try:
                    print("🚀 Optimizing model with TorchScript...")
                    # Only optimize the visual encoder for better compatibility
                    self.model.visual = torch.jit.script(self.model.visual)
                except Exception as e:
                    print(f"⚠️ TorchScript optimization failed: {e}")
            
            print("✅ CLIP model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading CLIP model: {e}")
            raise
        
        # Define optimized waste categories with precise prompts
        self.waste_categories = {
            # 🌱 Organic & Biodegradable
            'food_scraps': {
                'type': 'organic_biodegradable', 
                'color': (0, 255, 0), 
                'prompt': 'food waste scraps leftovers on plate'
            },
            'fruit_peels': {
                'type': 'organic_biodegradable', 
                'color': (50, 255, 50), 
                'prompt': 'banana peel apple core orange peel fruit waste'
            },
            'paper_napkin': {
                'type': 'organic_biodegradable', 
                'color': (100, 255, 100), 
                'prompt': 'used paper napkin dirty tissue'
            },
            'cardboard_food_box': {
                'type': 'organic_biodegradable', 
                'color': (150, 200, 0), 
                'prompt': 'cardboard takeaway box food container'
            },
            'leaves_organic': {
                'type': 'organic_biodegradable', 
                'color': (0, 200, 50), 
                'prompt': 'fallen leaves plant organic matter'
            },
            
            # 🍃 Organic Only
            'food_container_with_residue': {
                'type': 'organic_only', 
                'color': (200, 255, 0), 
                'prompt': 'plastic food container with leftover food'
            },
            'coffee_cup_used': {
                'type': 'organic_only', 
                'color': (255, 200, 0), 
                'prompt': 'disposable coffee cup with coffee liquid'
            },
            'airline_meal_tray': {
                'type': 'organic_only', 
                'color': (255, 150, 0), 
                'prompt': 'airline meal tray with food remains'
            },
            
            # ♻️ Biodegradable Only
            'clean_paper': {
                'type': 'biodegradable_only', 
                'color': (0, 150, 255), 
                'prompt': 'clean white paper document magazine'
            },
            'natural_fiber_cloth': {
                'type': 'biodegradable_only', 
                'color': (100, 150, 255), 
                'prompt': 'cotton cloth natural fabric material'
            },
            'wooden_items': {
                'type': 'biodegradable_only', 
                'color': (150, 100, 50), 
                'prompt': 'wooden chopsticks utensils sticks'
            },
            
            # 🚫 Inorganic & Non-Biodegradable
            'plastic_bottle': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 0, 0), 
                'prompt': 'clear plastic water bottle container'
            },
            'plastic_bag': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 50, 50), 
                'prompt': 'plastic shopping bag grocery bag'
            },
            'metal_can': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (128, 128, 128), 
                'prompt': 'aluminum soda can drink can'
            },
            'metal_utensils': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (169, 169, 169), 
                'prompt': 'metal fork knife spoon cutlery'
            },
            'metal_keys': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (192, 192, 192), 
                'prompt': 'metal keys keychain key ring'
            },
            'metal_coins': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 215, 0), 
                'prompt': 'metal coins currency money'
            },
            'metal_jewelry': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 215, 0), 
                'prompt': 'metal jewelry watch bracelet ring'
            },
            'glass_bottle': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (0, 100, 0), 
                'prompt': 'glass bottle jar container'
            },
            'electronics': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (64, 64, 64), 
                'prompt': 'electronic device smartphone tablet laptop'
            },
            'battery': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 255, 0), 
                'prompt': 'battery cell power source AA battery'
            },
            'synthetic_materials': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (128, 0, 128), 
                'prompt': 'synthetic plastic fabric polyester material'
            },
        }
        
        # Create text prompts
        self.waste_prompts = []
        self.waste_categories_list = []
        
        for category, info in self.waste_categories.items():
            self.waste_prompts.append(f"a photo of {info['prompt']}")
            self.waste_categories_list.append(category)
        
        # Non-waste prompts optimized for airport environments
        self.non_waste_prompts = [
            "empty clean floor surface",
            "blank airplane tray table", 
            "plain wall background",
            "empty space no objects",
            "clean surface nothing visible"
        ]
        
        self.all_prompts = self.waste_prompts + self.non_waste_prompts
        
        # Pre-encode text prompts for speed
        print("🔄 Encoding text prompts...")
        with torch.no_grad():
            text_tokens = clip.tokenize(self.all_prompts).to(self.device)
            
            if hasattr(self, 'use_amp') and self.use_amp:
                with torch.cuda.amp.autocast():
                    self.encoded_text = self.model.encode_text(text_tokens)
            else:
                self.encoded_text = self.model.encode_text(text_tokens)
                
            self.encoded_text = self.encoded_text / self.encoded_text.norm(dim=-1, keepdim=True)
            
        # Initialize FAISS index if available
        self.faiss_index = None
        if FAISS_AVAILABLE:
            try:
                # Get embedding dimension (512 for ViT-B/32)
                embedding_dim = self.encoded_text.shape[1]
                
                # Create FAISS index for fast similarity search
                self.faiss_index = faiss.IndexFlatIP(embedding_dim)  # Inner Product for cosine similarity
                
                # Add text embeddings to index
                embeddings_np = self.encoded_text.cpu().numpy().astype('float32')
                self.faiss_index.add(embeddings_np)
                
                print("✅ FAISS index created for accelerated search")
            except Exception as e:
                print(f"⚠️ FAISS setup failed: {e}")
                self.faiss_index = None
        
        # Configuration parameters
        self.grid_size = 4  # 4x4 grid for comprehensive coverage
        self.confidence_threshold = 0.15
        self.uncertainty_threshold = 0.05  # For marking uncertain predictions
        
        # Material type colors for visualization
        self.material_colors = {
            'organic_biodegradable': (0, 255, 0),      # Green
            'organic_only': (255, 200, 0),             # Orange
            'biodegradable_only': (0, 150, 255),       # Blue
            'inorganic_nonbiodegradable': (255, 0, 0), # Red
        }
        
        # Performance tracking
        self.frame_times = deque(maxlen=30)
        self.prediction_times = deque(maxlen=30)
        
        print("🎯 Detector initialized successfully")
        
    def preprocess_image_for_clip(self, image_region):
        """Optimized image preprocessing for CLIP"""
        try:
            # Convert BGR to RGB efficiently
            if len(image_region.shape) == 3 and image_region.shape[2] == 3:
                rgb_image = cv2.cvtColor(image_region, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image_region
            
            # Convert to PIL and apply CLIP preprocessing
            pil_image = Image.fromarray(rgb_image)
            processed_image = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            
            return processed_image
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def classify_region_fast(self, image_region, grid_pos):
        """Fast classification with uncertainty detection"""
        start_time = time.time()
        
        processed_image = self.preprocess_image_for_clip(image_region)
        if processed_image is None:
            return None
        
        try:
            with torch.no_grad():
                # Encode image with optional mixed precision
                if hasattr(self, 'use_amp') and self.use_amp:
                    with torch.cuda.amp.autocast():
                        image_features = self.model.encode_image(processed_image)
                else:
                    image_features = self.model.encode_image(processed_image)
                
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                # Use FAISS for fast similarity search if available
                if self.faiss_index is not None:
                    # FAISS search
                    query_np = image_features.cpu().numpy().astype('float32')
                    similarities, indices = self.faiss_index.search(query_np, len(self.all_prompts))
                    
                    # Convert similarities to probabilities
                    exp_sims = np.exp(similarities[0] * 100.0)  # Scale factor similar to CLIP
                    similarities_normalized = exp_sims / np.sum(exp_sims)
                    
                    # Create mapping back to original order
                    original_similarities = np.zeros(len(self.all_prompts))
                    for i, idx in enumerate(indices[0]):
                        original_similarities[idx] = similarities_normalized[i]
                    
                    similarities_np = original_similarities
                else:
                    # Standard CLIP similarity computation
                    similarities = (100.0 * image_features @ self.encoded_text.T).softmax(dim=-1)
                    similarities_np = similarities.cpu().numpy()[0]
                
                # Find best matches and detect uncertainty
                sorted_indices = np.argsort(similarities_np)[::-1]  # Descending order
                best_idx = sorted_indices[0]
                confidence = similarities_np[best_idx]
                
                # Check for uncertainty
                is_uncertain = False
                if len(sorted_indices) > 1:
                    second_best_confidence = similarities_np[sorted_indices[1]]
                    if (confidence - second_best_confidence) < self.uncertainty_threshold:
                        is_uncertain = True
                
                # Create detection object
                if best_idx < len(self.waste_prompts):
                    # It's waste
                    category = self.waste_categories_list[best_idx]
                    category_info = self.waste_categories[category]
                    
                    detection = WasteDetection(
                        category=category,
                        confidence=float(confidence),
                        is_waste=True,
                        material_type=category_info['type'],
                        grid_position=grid_pos,
                        bbox=(0, 0, 0, 0),  # Will be set later
                        is_uncertain=is_uncertain
                    )
                else:
                    # Not waste
                    detection = WasteDetection(
                        category="clean",
                        confidence=float(confidence),
                        is_waste=False,
                        material_type="none",
                        grid_position=grid_pos,
                        bbox=(0, 0, 0, 0),
                        is_uncertain=is_uncertain
                    )
                
                # Track performance
                self.prediction_times.append(time.time() - start_time)
                
                return detection
                
        except Exception as e:
            print(f"Error in classification: {e}")
            return None
    
    def detect_waste_in_frame(self, frame):
        """Detect multiple waste items using grid approach"""
        height, width = frame.shape[:2]
        
        # Calculate grid cell dimensions
        cell_height = height // self.grid_size
        cell_width = width // self.grid_size
        
        detections = []
        
        # Process each grid cell
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Calculate cell boundaries
                y1 = i * cell_height
                y2 = min((i + 1) * cell_height, height)
                x1 = j * cell_width
                x2 = min((j + 1) * cell_width, width)
                
                # Extract cell region
                cell = frame[y1:y2, x1:x2]
                
                # Skip very small cells
                if cell.shape[0] < 40 or cell.shape[1] < 40:
                    continue
                
                # Classify cell
                detection = self.classify_region_fast(cell, (i, j))
                
                if detection and detection.confidence > self.confidence_threshold and detection.is_waste:
                    # Set bounding box
                    detection.bbox = (x1, y1, x2, y2)
                    detections.append(detection)
        
        return detections
    
    def get_waste_summary(self, detections):
        """Get comprehensive waste summary including uncertainty information"""
        if not detections:
            return {
                'total_items': 0,
                'organic_biodegradable': 0,
                'organic_only': 0,
                'biodegradable_only': 0,
                'inorganic_nonbiodegradable': 0,
                'metal_count': 0,
                'categories': {},
                'material_breakdown': {},
                'uncertain_items': 0,
                'uncertain_categories': {}
            }
        
        # Count by material type
        material_counts = Counter([d.material_type for d in detections])
        
        # Count metal items specifically
        metal_keywords = ['metal', 'aluminum', 'steel']
        metal_count = len([d for d in detections if any(keyword in d.category.lower() for keyword in metal_keywords)])
        
        # Category breakdown
        categories = Counter([d.category for d in detections])
        
        # Uncertain items analysis
        uncertain_detections = [d for d in detections if d.is_uncertain]
        uncertain_categories = Counter([d.category for d in uncertain_detections])
        
        return {
            'total_items': len(detections),
            'organic_biodegradable': material_counts.get('organic_biodegradable', 0),
            'organic_only': material_counts.get('organic_only', 0),
            'biodegradable_only': material_counts.get('biodegradable_only', 0),
            'inorganic_nonbiodegradable': material_counts.get('inorganic_nonbiodegradable', 0),
            'metal_count': metal_count,
            'categories': dict(categories),
            'material_breakdown': dict(material_counts),
            'uncertain_items': len(uncertain_detections),
            'uncertain_categories': dict(uncertain_categories)
        }
    
    def draw_detections(self, frame, detections):
        """Draw detection results with uncertainty indicators"""
        height, width = frame.shape[:2]
        cell_height = height // self.grid_size
        cell_width = width // self.grid_size
        
        # Draw grid lines
        for i in range(1, self.grid_size):
            cv2.line(frame, (i * cell_width, 0), (i * cell_width, height), (200, 200, 200), 1)
            cv2.line(frame, (0, i * cell_height), (width, i * cell_height), (200, 200, 200), 1)
        
        # Draw detections
        for detection in detections:
            if not detection.is_waste:
                continue
                
            x1, y1, x2, y2 = detection.bbox
            
            # Get color based on material type
            color = self.material_colors.get(detection.material_type, (128, 128, 128))
            
            # Use different border style for uncertain detections
            if detection.is_uncertain:
                # Dashed border for uncertain items
                border_color = (0, 0, 255)  # Red for uncertainty
                thickness = 3
                # Draw dashed rectangle
                dash_length = 8
                for i in range(x1, x2, dash_length * 2):
                    cv2.line(frame, (i, y1), (min(i + dash_length, x2), y1), border_color, thickness)
                    cv2.line(frame, (i, y2), (min(i + dash_length, x2), y2), border_color, thickness)
                for i in range(y1, y2, dash_length * 2):
                    cv2.line(frame, (x1, i), (x1, min(i + dash_length, y2)), border_color, thickness)
                    cv2.line(frame, (x2, i), (x2, min(i + dash_length, y2)), border_color, thickness)
            else:
                # Solid border for certain detections
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            category_display = detection.category.replace('_', ' ').title()
            if len(category_display) > 12:
                category_display = category_display[:10] + ".."
            
            # Draw label background
            label_text = f"{category_display}"
            conf_text = f"{detection.confidence:.0%}"
            
            text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)[0]
            bg_color = (0, 0, 200) if detection.is_uncertain else color
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + max(text_size[0], 35) + 4, y1), bg_color, -1)
            
            # Draw text
            cv2.putText(frame, label_text, (x1 + 2, y1 - 14), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            cv2.putText(frame, conf_text, (x1 + 2, y1 - 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            
            # Draw material type indicator
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Different symbols for different material types
            if detection.material_type == 'organic_biodegradable':
                cv2.circle(frame, (center_x, center_y), 8, (0, 255, 0), -1)
                cv2.putText(frame, "O", (center_x-3, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
            elif detection.material_type == 'organic_only':
                cv2.circle(frame, (center_x, center_y), 8, (255, 200, 0), -1)
                cv2.putText(frame, "o", (center_x-3, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
            elif detection.material_type == 'biodegradable_only':
                cv2.circle(frame, (center_x, center_y), 8, (0, 150, 255), -1)
                cv2.putText(frame, "B", (center_x-3, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            else:  # inorganic_nonbiodegradable
                cv2.circle(frame, (center_x, center_y), 8, (255, 0, 0), -1)
                cv2.putText(frame, "X", (center_x-3, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            
            # Add uncertainty indicator
            if detection.is_uncertain:
                cv2.putText(frame, "?", (center_x + 12, center_y - 8), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        return frame
    
    def draw_summary_panel(self, frame, summary):
        """Draw summary panel with all information"""
        height, width = frame.shape[:2]
        
        # Panel dimensions
        panel_width = 320
        panel_height = 160
        
        # Draw panel background
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (255, 255, 255), 2)
        
        # Draw summary text
        y_offset = 30
        font_scale = 0.35
        
        cv2.putText(frame, "Airport Waste Detection System", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale + 0.05, (255, 255, 255), 1)
        y_offset += 20
        
        cv2.putText(frame, f"Total Items: {summary['total_items']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)
        y_offset += 15
        
        cv2.putText(frame, f"O Organic+Biodeg: {summary['organic_biodegradable']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), 1)
        y_offset += 12
        
        cv2.putText(frame, f"o Organic Only: {summary['organic_only']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 200, 0), 1)
        y_offset += 12
        
        cv2.putText(frame, f"B Biodeg Only: {summary['biodegradable_only']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 150, 255), 1)
        y_offset += 12
        
        cv2.putText(frame, f"X Inorganic: {summary['inorganic_nonbiodegradable']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 0, 0), 1)
        y_offset += 15
        
        cv2.putText(frame, f"Metal Items: {summary['metal_count']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (192, 192, 192), 1)
        y_offset += 15
        
        # Uncertainty information
        cv2.putText(frame, f"? Uncertain: {summary['uncertain_items']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), 1)
        
        return frame
    
    def run_live_detection(self, camera_index=0):
        """Run optimized live waste detection"""
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open camera {camera_index}")
            return False
        
        # Optimize camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize lag
        
        print(f"🎥 Live waste detection started on camera {camera_index}")
        print("Controls:")
        print("  'q' - Quit")
        print("  'c' - Capture current frame")
        print("  's' - Show summary")
        print("Legend: O=Organic+Bio, o=Organic, B=Biodeg, X=Inorganic, ?=Uncertain")
        
        frame_count = 0
        fps_counter = deque(maxlen=30)
        last_time = time.time()
        
        # Initialize variables
        detections = []
        summary = self.get_waste_summary([])
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Error: Could not read frame")
                    break
                
                # Calculate FPS
                current_time = time.time()
                if last_time > 0:
                    fps = 1.0 / (current_time - last_time)
                    fps_counter.append(fps)
                last_time = current_time
                
                # Analyze frame every 6 frames for good performance/responsiveness balance
                if frame_count % 6 == 0:
                    detections = self.detect_waste_in_frame(frame)
                    summary = self.get_waste_summary(detections)
                
                # Draw results
                frame = self.draw_detections(frame, detections)
                frame = self.draw_summary_panel(frame, summary)
                
                # Draw FPS
                if fps_counter:
                    avg_fps = np.mean(fps_counter)
                    cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Draw instructions
                cv2.putText(frame, "Q:Quit | C:Capture | S:Summary", (10, frame.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Display frame
                cv2.imshow('Airport Waste Detection - Optimized', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    timestamp = int(time.time())
                    filename = f"waste_detection_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 Captured: {filename}")
                elif key == ord('s'):
                    print(f"\n📊 Current Detection Summary:")
                    print(f"{'='*40}")
                    print(f"Total Items: {summary['total_items']}")
                    print(f"🌱 Organic & Biodegradable: {summary['organic_biodegradable']}")
                    print(f"🍃 Organic Only: {summary['organic_only']}")
                    print(f"♻️ Biodegradable Only: {summary['biodegradable_only']}")
                    print(f"🚫 Inorganic & Non-Biodegradable: {summary['inorganic_nonbiodegradable']}")
                    print(f"🔩 Metal Items: {summary['metal_count']}")
                    print(f"❓ Uncertain Items: {summary['uncertain_items']}")
                    
                    if summary['categories']:
                        print(f"\nDetected Categories:")
                        for category, count in summary['categories'].items():
                            print(f"  - {category.replace('_', ' ').title()}: {count}")
                    
                    if summary['uncertain_categories']:
                        print(f"\nUncertain Categories:")
                        for category, count in summary['uncertain_categories'].items():
                            print(f"  - {category.replace('_', ' ').title()}: {count}")
                    print(f"{'='*40}")
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user")
        except Exception as e:
            print(f"❌ Error during detection: {e}")
            import traceback
            traceback.print_exc()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("🔚 Live detection stopped")
            
        return True

def main():
    """Main function with comprehensive setup"""
    print("✈️ Optimized Airport Waste Detection System")
    print("=" * 60)
    
    # Check dependencies
    missing_deps = []
    try:
        import torch
        import clip
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("💻 Running on CPU - consider GPU for better performance")
    except ImportError as e:
        missing_deps.append(f"PyTorch/CLIP: {e}")
    
    try:
        import cv2
        print(f"✅ OpenCV version: {cv2.__version__}")
    except ImportError as e:
        missing_deps.append(f"OpenCV: {e}")
    
    try:
        from PIL import Image
        import numpy as np
        print("✅ PIL and NumPy available")
    except ImportError as e:
        missing_deps.append(f"PIL/NumPy: {e}")
    
    if missing_deps:
        print("\n❌ Missing dependencies:")
        for dep in missing_deps:
            print(f"  - {dep}")
        print("\n📦 Install with:")
        print("pip install torch torchvision")
        print("pip install git+https://github.com/openai/CLIP.git")
        print("pip install opencv-python pillow numpy")
        print("pip install faiss-cpu  # Optional, for better performance")
        return
    
    print("\n🔍 Initializing detector...")
    
    # Initialize detector with optimizations
    try:
        detector = OptimizedAirportWasteDetector(enable_optimization=True)
    except Exception as e:
        print(f"❌ Failed to initialize detector: {e}")
        print("\nTrying without optimizations...")
        try:
            detector = OptimizedAirportWasteDetector(enable_optimization=False)
        except Exception as e2:
            print(f"❌ Failed to initialize detector even without optimizations: {e2}")
            return
    
    # Check for available cameras
    print("\n📹 Checking available cameras...")
    available_cameras = []
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # Test if camera actually works
            ret, frame = cap.read()
            if ret and frame is not None:
                available_cameras.append(i)
                print(f"  ✅ Camera {i}: Working ({frame.shape[1]}x{frame.shape[0]})")
            else:
                print(f"  ⚠️ Camera {i}: Detected but not working")
            cap.release()
        else:
            print(f"  ❌ Camera {i}: Not available")
    
    if not available_cameras:
        print("❌ No working cameras found!")
        print("Please check your camera connections and permissions.")
        return
    
    print(f"\n✅ Found {len(available_cameras)} working camera(s): {available_cameras}")
    
    # Camera selection
    if len(available_cameras) == 1:
        camera_index = available_cameras[0]
        print(f"🎥 Using camera {camera_index}")
    else:
        print("\n📹 Select camera:")
        for i, cam in enumerate(available_cameras):
            print(f"  {i}: Camera {cam}")
        
        try:
            choice = input(f"Enter choice (0-{len(available_cameras)-1}) or press Enter for Camera {available_cameras[0]}: ").strip()
            if choice == "":
                camera_index = available_cameras[0]
            else:
                choice_idx = int(choice)
                if 0 <= choice_idx < len(available_cameras):
                    camera_index = available_cameras[choice_idx]
                else:
                    camera_index = available_cameras[0]
                    print(f"Invalid choice, using camera {camera_index}")
        except ValueError:
            camera_index = available_cameras[0]
            print(f"Invalid input, using camera {camera_index}")
    
    print(f"\n🚀 Starting live detection on camera {camera_index}...")
    print("🎯 System will detect and classify waste items in real-time")
    print("📊 Items are categorized by biodegradability and material type")
    print("❓ Uncertain detections are marked with '?' and dashed borders")
    
    # Run detection
    try:
        success = detector.run_live_detection(camera_index)
        if success:
            print("\n✅ Detection completed successfully")
        else:
            print("\n⚠️ Detection ended with issues")
    except KeyboardInterrupt:
        print("\n🛑 Detection interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during detection: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()