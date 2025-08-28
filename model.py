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
    material_type: str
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
                self.model.eval()
                
                if self.device == "cuda":
                    print("⚡ Enabling mixed precision for faster inference")
                    self.use_amp = True
                else:
                    self.use_amp = False
                
                try:
                    print("🚀 Optimizing model with TorchScript...")
                    self.model.visual = torch.jit.script(self.model.visual)
                except Exception as e:
                    print(f"⚠️ TorchScript optimization failed: {e}")
            
            print("✅ CLIP model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading CLIP model: {e}")
            raise
        
        # Define optimized waste categories
        self.waste_categories = {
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
            "clean surface nothing visible",
            "airport terminal seating area",
            "clean luggage on floor",
            "person's hands or clothing",
            "airport furniture chair table",
            "electronic screens displays",
            "carpet flooring texture",
            "airplane interior cabin",
            "clean personal belongings",
            "books magazines reading material",
            "travel documents passport",
            "clean water bottle empty",
            "electronic devices in use",
            "airport signage text",
            "clean metal surfaces",
            "fabric upholstery materials"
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
                embedding_dim = self.encoded_text.shape[1]
                self.faiss_index = faiss.IndexFlatIP(embedding_dim)
                embeddings_np = self.encoded_text.cpu().numpy().astype('float32')
                self.faiss_index.add(embeddings_np)
                print("✅ FAISS index created for accelerated search")
            except Exception as e:
                print(f"⚠️ FAISS setup failed: {e}")
                self.faiss_index = None
        
        # Configuration parameters
        self.grid_size = 4
        self.confidence_threshold = 0.12
        self.uncertainty_threshold = 0.08
        self.trash_bias_threshold = 0.6
        
        # Material type colors for visualization
        self.material_colors = {
            'organic_biodegradable': (0, 255, 0),
            'organic_only': (255, 200, 0),
            'biodegradable_only': (0, 150, 255),
            'inorganic_nonbiodegradable': (255, 0, 0),
        }
        
        # Performance tracking
        self.frame_times = deque(maxlen=30)
        self.prediction_times = deque(maxlen=30)
        
        print("🎯 Detector initialized successfully")
        
    def preprocess_image_for_clip(self, image_region):
        """Optimized image preprocessing for CLIP"""
        try:
            if len(image_region.shape) == 3 and image_region.shape[2] == 3:
                rgb_image = cv2.cvtColor(image_region, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image_region
            
            pil_image = Image.fromarray(rgb_image)
            processed_image = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            
            return processed_image
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def classify_region_balanced(self, image_region, grid_pos):
        """Balanced classification that doesn't force trash detection"""
        start_time = time.time()
        
        processed_image = self.preprocess_image_for_clip(image_region)
        if processed_image is None:
            return None
        
        try:
            with torch.no_grad():
                if hasattr(self, 'use_amp') and self.use_amp:
                    with torch.cuda.amp.autocast():
                        image_features = self.model.encode_image(processed_image)
                else:
                    image_features = self.model.encode_image(processed_image)
                
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                if self.faiss_index is not None:
                    query_np = image_features.cpu().numpy().astype('float32')
                    similarities, indices = self.faiss_index.search(query_np, len(self.all_prompts))
                    
                    exp_sims = np.exp(similarities[0] * 100.0)
                    similarities_normalized = exp_sims / np.sum(exp_sims)
                    
                    original_similarities = np.zeros(len(self.all_prompts))
                    for i, idx in enumerate(indices[0]):
                        original_similarities[idx] = similarities_normalized[i]
                    
                    similarities_np = original_similarities
                else:
                    similarities = (100.0 * image_features @ self.encoded_text.T).softmax(dim=-1)
                    similarities_np = similarities.cpu().numpy()[0]
                
                sorted_indices = np.argsort(similarities_np)[::-1]
                best_idx = sorted_indices[0]
                confidence = similarities_np[best_idx]
                
                trash_confidences = similarities_np[:len(self.waste_prompts)]
                non_trash_confidences = similarities_np[len(self.waste_prompts):]
                
                max_trash_confidence = np.max(trash_confidences) if len(trash_confidences) > 0 else 0
                max_non_trash_confidence = np.max(non_trash_confidences) if len(non_trash_confidences) > 0 else 0
                
                is_actually_trash = max_trash_confidence > max_non_trash_confidence and max_trash_confidence > self.trash_bias_threshold
                
                is_uncertain = False
                if len(sorted_indices) > 1:
                    second_best_confidence = similarities_np[sorted_indices[1]]
                    confidence_gap = confidence - second_best_confidence
                    category_gap = abs(max_trash_confidence - max_non_trash_confidence)
                    
                    if confidence_gap < self.uncertainty_threshold or category_gap < 0.1:
                        is_uncertain = True
                
                if best_idx < len(self.waste_prompts) and is_actually_trash:
                    category = self.waste_categories_list[best_idx]
                    category_info = self.waste_categories[category]
                    
                    detection = WasteDetection(
                        category=category,
                        confidence=float(confidence),
                        is_waste=True,
                        material_type=category_info['type'],
                        grid_position=grid_pos,
                        bbox=(0, 0, 0, 0),
                        is_uncertain=is_uncertain
                    )
                else:
                    non_trash_category = "clean"
                    if best_idx >= len(self.waste_prompts):
                        non_trash_idx = best_idx - len(self.waste_prompts)
                        if non_trash_idx < len(self.non_waste_prompts):
                            prompt = self.non_waste_prompts[non_trash_idx]
                            if "seating" in prompt:
                                non_trash_category = "seating"
                            elif "luggage" in prompt:
                                non_trash_category = "luggage"
                            elif "person" in prompt or "hands" in prompt:
                                non_trash_category = "person"
                            elif "furniture" in prompt:
                                non_trash_category = "furniture"
                            elif "electronic" in prompt or "screen" in prompt:
                                non_trash_category = "electronics"
                            elif "documents" in prompt or "passport" in prompt:
                                non_trash_category = "documents"
                            elif "signage" in prompt:
                                non_trash_category = "signage"
                            else:
                                non_trash_category = "clean_area"
                    
                    detection = WasteDetection(
                        category=non_trash_category,
                        confidence=float(confidence),
                        is_waste=False,
                        material_type="none",
                        grid_position=grid_pos,
                        bbox=(0, 0, 0, 0),
                        is_uncertain=is_uncertain
                    )
                
                self.prediction_times.append(time.time() - start_time)
                return detection
                
        except Exception as e:
            print(f"Error in balanced classification: {e}")
            return None
    
    def detect_all_items_in_frame(self, frame):
        """Detect both waste and non-waste items using balanced grid approach"""
        height, width = frame.shape[:2]
        
        cell_height = height // self.grid_size
        cell_width = width // self.grid_size
        
        all_detections = []
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                y1 = i * cell_height
                y2 = min((i + 1) * cell_height, height)
                x1 = j * cell_width
                x2 = min((j + 1) * cell_width, width)
                
                cell = frame[y1:y2, x1:x2]
                
                if cell.shape[0] < 40 or cell.shape[1] < 40:
                    continue
                
                detection = self.classify_region_balanced(cell, (i, j))
                
                if detection and detection.confidence > self.confidence_threshold:
                    detection.bbox = (x1, y1, x2, y2)
                    all_detections.append(detection)
        
        return all_detections
    
    def get_comprehensive_summary(self, detections):
        """Get comprehensive summary including both waste and non-waste items"""
        if not detections:
            return {
                'total_items': 0,
                'waste_items': 0,
                'non_waste_items': 0,
                'organic_biodegradable': 0,
                'organic_only': 0,
                'biodegradable_only': 0,
                'inorganic_nonbiodegradable': 0,
                'metal_count': 0,
                'categories': {},
                'material_breakdown': {},
                'uncertain_items': 0,
                'uncertain_categories': {},
                'non_waste_categories': {},
                'waste_categories': {},
                'detection_confidence': 0.0
            }
        
        waste_detections = [d for d in detections if d.is_waste]
        non_waste_detections = [d for d in detections if not d.is_waste]
        
        material_counts = Counter([d.material_type for d in waste_detections])
        
        metal_keywords = ['metal', 'aluminum', 'steel']
        metal_count = len([d for d in waste_detections if any(keyword in d.category.lower() for keyword in metal_keywords)])
        
        all_categories = Counter([d.category for d in detections])
        waste_categories = Counter([d.category for d in waste_detections])
        non_waste_categories = Counter([d.category for d in non_waste_detections])
        
        uncertain_detections = [d for d in detections if d.is_uncertain]
        uncertain_categories = Counter([d.category for d in uncertain_detections])
        
        avg_confidence = np.mean([d.confidence for d in detections]) if detections else 0.0
        
        return {
            'total_items': len(detections),
            'waste_items': len(waste_detections),
            'non_waste_items': len(non_waste_detections),
            'organic_biodegradable': material_counts.get('organic_biodegradable', 0),
            'organic_only': material_counts.get('organic_only', 0),
            'biodegradable_only': material_counts.get('biodegradable_only', 0),
            'inorganic_nonbiodegradable': material_counts.get('inorganic_nonbiodegradable', 0),
            'metal_count': metal_count,
            'categories': dict(all_categories),
            'waste_categories': dict(waste_categories),
            'non_waste_categories': dict(non_waste_categories),
            'material_breakdown': dict(material_counts),
            'uncertain_items': len(uncertain_detections),
            'uncertain_categories': dict(uncertain_categories),
            'detection_confidence': avg_confidence
        }
    
    def draw_all_detections(self, frame, detections):
        """Draw both waste and non-waste detection results"""
        height, width = frame.shape[:2]
        cell_height = height // self.grid_size
        cell_width = width // self.grid_size
        
        # Draw grid lines
        for i in range(1, self.grid_size):
            cv2.line(frame, (i * cell_width, 0), (i * cell_width, height), (200, 200, 200), 1)
            cv2.line(frame, (0, i * cell_height), (width, i * cell_height), (200, 200, 200), 1)
        
        # Draw detections
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            if detection.is_waste:
                color = self.material_colors.get(detection.material_type, (128, 128, 128))
                border_thickness = 3 if detection.is_uncertain else 2
            else:
                color = (100, 200, 100)
                border_thickness = 2
            
            if detection.is_uncertain:
                border_color = (255, 165, 0) if detection.is_waste else (255, 255, 0)
                thickness = 3
                dash_length = 8
                for i in range(x1, x2, dash_length * 2):
                    cv2.line(frame, (i, y1), (min(i + dash_length, x2), y1), border_color, thickness)
                    cv2.line(frame, (i, y2), (min(i + dash_length, x2), y2), border_color, thickness)
                for i in range(y1, y2, dash_length * 2):
                    cv2.line(frame, (x1, i), (x1, min(i + dash_length, y2)), border_color, thickness)
                    cv2.line(frame, (x2, i), (x2, min(i + dash_length, y2)), border_color, thickness)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, border_thickness)
            
            category_display = detection.category.replace('_', ' ').title()
            if len(category_display) > 12:
                category_display = category_display[:10] + ".."
            
            label_text = f"{category_display}"
            conf_text = f"{detection.confidence:.0%}"
            
            text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)[0]
            
            if detection.is_uncertain:
                bg_color = (255, 165, 0) if detection.is_waste else (255, 255, 0)
            else:
                bg_color = color
                
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + max(text_size[0], 35) + 4, y1), bg_color, -1)
            
            text_color = (0, 0, 0) if not detection.is_waste or detection.is_uncertain else (255, 255, 255)
            cv2.putText(frame, label_text, (x1 + 2, y1 - 14), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)
            cv2.putText(frame, conf_text, (x1 + 2, y1 - 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)
            
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            if detection.is_waste:
                if detection.material_type == 'organic_biodegradable':
                    cv2.circle(frame, (center_x, center_y), 8, (0, 255, 0), -1)
                    cv2.putText(frame, "O", (center_x-3, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
                elif detection.material_type == 'organic_only':
                    cv2.circle(frame, (center_x, center_y), 8, (255, 200, 0), -1)
                    cv2.putText(frame, "o", (center_x-3, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
                elif detection.material_type == 'biodegradable_only':
                    cv2.circle(frame, (center_x, center_y), 8, (0, 150, 255), -1)
                    cv2.putText(frame, "B", (center_x-3, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                else:
                    cv2.circle(frame, (center_x, center_y), 8, (255, 0, 0), -1)
                    cv2.putText(frame, "X", (center_x-3, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            else:
                cv2.circle(frame, (center_x, center_y), 8, (100, 200, 100), -1)
                cv2.putText(frame, "✓", (center_x-4, center_y+3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
            
            if detection.is_uncertain:
                cv2.putText(frame, "?", (center_x + 12, center_y - 8), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)
        
        return frame
    
    def draw_comprehensive_summary_panel(self, frame, summary):
        """Draw comprehensive summary panel including both waste and non-waste"""
        height, width = frame.shape[:2]
        
        panel_width = 350
        panel_height = 180
        
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (255, 255, 255), 2)
        
        y_offset = 30
        font_scale = 0.35
        
        cv2.putText(frame, "Balanced Detection System", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale + 0.05, (255, 255, 255), 1)
        y_offset += 20
        
        cv2.putText(frame, f"Total Detected: {summary['total_items']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)
        y_offset += 12
        
        cv2.putText(frame, f"Waste Items: {summary['waste_items']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 100, 100), 1)
        y_offset += 12
        
        cv2.putText(frame, f"Non-Waste: {summary['non_waste_items']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (100, 200, 100), 1)
        y_offset += 15
        
        if summary['waste_items'] > 0:
            cv2.putText(frame, "Waste Breakdown:", 
                       (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (200, 200, 200), 1)
            y_offset += 12
            
            cv2.putText(frame, f"O Organic+Bio: {summary['organic_biodegradable']}", 
                       (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (0, 255, 0), 1)
            y_offset += 10
            
            cv2.putText(frame, f"o Organic: {summary['organic_only']}", 
                       (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (255, 200, 0), 1)
            y_offset += 10
            
            cv2.putText(frame, f"B Biodeg: {summary['biodegradable_only']}", 
                       (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (0, 150, 255), 1)
            y_offset += 10
            
            cv2.putText(frame, f"X Inorganic: {summary['inorganic_nonbiodegradable']}", 
                       (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (255, 0, 0), 1)
            y_offset += 12
            
            cv2.putText(frame, f"Metal Items: {summary['metal_count']}", 
                       (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (192, 192, 192), 1)
            y_offset += 12
        
        cv2.putText(frame, f"Avg Confidence: {summary['detection_confidence']:.0%}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (100, 255, 255), 1)
        y_offset += 12
        
        cv2.putText(frame, f"? Uncertain: {summary['uncertain_items']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 165, 0), 1)
        
        return frame
    
    def run_balanced_detection(self, camera_index=0):
        """Run optimized balanced detection for both waste and non-waste items"""
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open camera {camera_index}")
            return False
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        print(f"🎥 Balanced detection started on camera {camera_index}")
        print("🎯 Detecting both waste and non-waste items")
        print("Controls:")
        print("  'q' - Quit")
        print("  'c' - Capture current frame")
        print("  's' - Show detailed summary")
        print("  't' - Toggle trash-only mode")
        print("Legend:")
        print("  Waste: O=Organic+Bio, o=Organic, B=Biodeg, X=Inorganic")
        print("  Non-waste: ✓=Clean/Safe items")
        print("  Uncertain: ?=Needs review (orange/yellow border)")
        
        frame_count = 0
        fps_counter = deque(maxlen=30)
        last_time = time.time()
        trash_only_mode = False
        
        all_detections = []
        summary = self.get_comprehensive_summary([])
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Error: Could not read frame")
                    break
                
                current_time = time.time()
                if last_time > 0:
                    fps = 1.0 / (current_time - last_time)
                    fps_counter.append(fps)
                last_time = current_time
                
                if frame_count % 6 == 0:
                    all_detections = self.detect_all_items_in_frame(frame)
                    summary = self.get_comprehensive_summary(all_detections)
                
                display_detections = all_detections
                if trash_only_mode:
                    display_detections = [d for d in all_detections if d.is_waste]
                
                frame = self.draw_all_detections(frame, display_detections)
                frame = self.draw_comprehensive_summary_panel(frame, summary)
                
                if fps_counter:
                    avg_fps = np.mean(fps_counter)
                    cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                mode_text = "TRASH ONLY" if trash_only_mode else "ALL ITEMS"
                mode_color = (0, 0, 255) if trash_only_mode else (0, 255, 0)
                cv2.putText(frame, f"Mode: {mode_text}", (10, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 1)
                
                cv2.putText(frame, "Q:Quit | C:Capture | S:Summary | T:Toggle Mode", (10, frame.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                cv2.imshow('Balanced Airport Detection System', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    timestamp = int(time.time())
                    filename = f"balanced_detection_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 Captured: {filename}")
                elif key == ord('t'):
                    trash_only_mode = not trash_only_mode
                    mode_name = "trash-only" if trash_only_mode else "balanced (all items)"
                    print(f"🔄 Switched to {mode_name} mode")
                elif key == ord('s'):
                    print(f"\n📊 Comprehensive Detection Summary:")
                    print(f"{'='*50}")
                    print(f"Total Items Detected: {summary['total_items']}")
                    print(f"  📦 Waste Items: {summary['waste_items']}")
                    print(f"  ✅ Non-Waste Items: {summary['non_waste_items']}")
                    print(f"  ❓ Uncertain Items: {summary['uncertain_items']}")
                    print(f"  📊 Average Confidence: {summary['detection_confidence']:.1%}")
                    
                    if summary['waste_items'] > 0:
                        print(f"\n🗑️ Waste Breakdown:")
                        print(f"  🌱 Organic & Biodegradable: {summary['organic_biodegradable']}")
                        print(f"  🍃 Organic Only: {summary['organic_only']}")
                        print(f"  ♻️ Biodegradable Only: {summary['biodegradable_only']}")
                        print(f"  🚫 Inorganic & Non-Biodegradable: {summary['inorganic_nonbiodegradable']}")
                        print(f"  🔩 Metal Items: {summary['metal_count']}")
                    
                    if summary['non_waste_categories']:
                        print(f"\n✅ Non-Waste Categories:")
                        for category, count in summary['non_waste_categories'].items():
                            print(f"  - {category.replace('_', ' ').title()}: {count}")
                    
                    if summary['waste_categories']:
                        print(f"\n📦 Waste Categories:")
                        for category, count in summary['waste_categories'].items():
                            print(f"  - {category.replace('_', ' ').title()}: {count}")
                    
                    if summary['uncertain_categories']:
                        print(f"\n❓ Uncertain Categories (need review):")
                        for category, count in summary['uncertain_categories'].items():
                            print(f"  - {category.replace('_', ' ').title()}: {count}")
                    
                    if summary['total_items'] > 0:
                        waste_ratio = (summary['waste_items'] / summary['total_items']) * 100
                        print(f"\n📈 Analysis:")
                        print(f"  Waste Ratio: {waste_ratio:.1f}%")
                        if waste_ratio > 70:
                            print(f"  ⚠️ High waste detection - review disposal practices")
                        elif waste_ratio < 30:
                            print(f"  ✅ Low waste detection - good cleanliness")
                        else:
                            print(f"  📊 Moderate waste detection - normal activity")
                    
                    print(f"{'='*50}")
                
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
            print("🔚 Balanced detection stopped")
            
        return True

def main():
    """Main function with comprehensive setup"""
    print("✈️ Optimized Airport Waste Detection System")
    print("=" * 60)
    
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
    
    print("\n📹 Checking available cameras...")
    available_cameras = []
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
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
    
    print(f"\n🚀 Starting balanced detection on camera {camera_index}...")
    print("🎯 System will detect and classify both waste and non-waste items")
    print("📊 Items are categorized by biodegradability and material type")
    print("❓ Uncertain detections are marked with '?' and dashed borders")
    
    try:
        success = detector.run_balanced_detection(camera_index)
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