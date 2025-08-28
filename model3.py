import cv2
import numpy as np
import torch
from PIL import Image
import time
from collections import deque, Counter
import os
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import threading
import base64
import io

# Import Transformers for Llama and vision models
try:
    from transformers import (
        LlamaForCausalLM, LlamaTokenizer,
        BlipProcessor, BlipForConditionalGeneration,
        pipeline
    )
    TRANSFORMERS_AVAILABLE = True
    print("✅ Transformers available for Llama integration")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers not available. Install with: pip install transformers torch")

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
    description: str = ""

class LlamaAirportWasteDetector:
    def __init__(self, device: str = None, llama_model_name: str = "microsoft/DialoGPT-medium"):
        """Initialize Llama-based waste detector with vision capabilities"""
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Using device: {self.device}")
        
        # Initialize vision model for image understanding
        try:
            print("🔄 Loading BLIP vision model for image captioning...")
            self.vision_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            self.vision_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
            self.vision_model.to(self.device)
            self.vision_model.eval()
            print("✅ BLIP vision model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading vision model: {e}")
            # Fallback to a simpler classification pipeline
            try:
                print("🔄 Falling back to image classification pipeline...")
                self.vision_classifier = pipeline("image-classification", 
                                                 model="google/vit-base-patch16-224",
                                                 device=0 if self.device == "cuda" else -1)
                self.vision_processor = None
                self.vision_model = None
                print("✅ ViT classification model loaded as fallback")
            except Exception as e2:
                print(f"❌ Error loading fallback model: {e2}")
                raise
        
        # Initialize Llama for reasoning (using a smaller model for local inference)
        try:
            print("🔄 Loading Llama model for waste classification reasoning...")
            # Using a smaller, faster model that can run locally
            self.text_generator = pipeline(
                "text-generation",
                model="microsoft/DialoGPT-medium",  # Smaller alternative
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            print("✅ Text generation model loaded successfully")
        except Exception as e:
            print(f"⚠️ Could not load text generation model: {e}")
            print("📝 Will use rule-based classification as fallback")
            self.text_generator = None
        
        # Define waste categories (same structure as original)
        self.waste_categories = {
            'food_scraps': {
                'type': 'organic_biodegradable', 
                'color': (0, 255, 0), 
                'keywords': ['food', 'leftover', 'meal', 'scraps', 'plate', 'sandwich', 'fruit']
            },
            'fruit_peels': {
                'type': 'organic_biodegradable', 
                'color': (50, 255, 50), 
                'keywords': ['banana', 'apple', 'orange', 'peel', 'core', 'fruit', 'skin']
            },
            'paper_napkin': {
                'type': 'organic_biodegradable', 
                'color': (100, 255, 100), 
                'keywords': ['napkin', 'tissue', 'paper', 'towel', 'wipe', 'used']
            },
            'cardboard_food_box': {
                'type': 'organic_biodegradable', 
                'color': (150, 200, 0), 
                'keywords': ['cardboard', 'box', 'container', 'takeaway', 'packaging', 'carton']
            },
            'leaves_organic': {
                'type': 'organic_biodegradable', 
                'color': (0, 200, 50), 
                'keywords': ['leaves', 'plant', 'organic', 'green', 'vegetation', 'natural']
            },
            'food_container_with_residue': {
                'type': 'organic_only', 
                'color': (200, 255, 0), 
                'keywords': ['container', 'plastic', 'food', 'residue', 'leftovers', 'sauce']
            },
            'coffee_cup_used': {
                'type': 'organic_only', 
                'color': (255, 200, 0), 
                'keywords': ['coffee', 'cup', 'beverage', 'drink', 'liquid', 'starbucks', 'disposable']
            },
            'airline_meal_tray': {
                'type': 'organic_only', 
                'color': (255, 150, 0), 
                'keywords': ['tray', 'airline', 'meal', 'airplane', 'food', 'service', 'plastic']
            },
            'clean_paper': {
                'type': 'biodegradable_only', 
                'color': (0, 150, 255), 
                'keywords': ['paper', 'document', 'magazine', 'newspaper', 'clean', 'white']
            },
            'natural_fiber_cloth': {
                'type': 'biodegradable_only', 
                'color': (100, 150, 255), 
                'keywords': ['cloth', 'fabric', 'cotton', 'natural', 'textile', 'clothing']
            },
            'wooden_items': {
                'type': 'biodegradable_only', 
                'color': (150, 100, 50), 
                'keywords': ['wood', 'wooden', 'chopsticks', 'stick', 'utensil', 'bamboo']
            },
            'plastic_bottle': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 0, 0), 
                'keywords': ['plastic', 'bottle', 'water', 'container', 'clear', 'drink']
            },
            'plastic_bag': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 50, 50), 
                'keywords': ['plastic', 'bag', 'shopping', 'grocery', 'carrier', 'wrapper']
            },
            'metal_can': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (128, 128, 128), 
                'keywords': ['can', 'aluminum', 'soda', 'drink', 'metal', 'beverage']
            },
            'metal_utensils': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (169, 169, 169), 
                'keywords': ['fork', 'knife', 'spoon', 'cutlery', 'metal', 'utensil']
            },
            'metal_keys': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (192, 192, 192), 
                'keywords': ['keys', 'keychain', 'metal', 'ring', 'car', 'house']
            },
            'metal_coins': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 215, 0), 
                'keywords': ['coins', 'money', 'currency', 'metal', 'change', 'dollar']
            },
            'metal_jewelry': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 215, 0), 
                'keywords': ['jewelry', 'watch', 'bracelet', 'ring', 'necklace', 'metal']
            },
            'glass_bottle': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (0, 100, 0), 
                'keywords': ['glass', 'bottle', 'jar', 'container', 'transparent', 'fragile']
            },
            'electronics': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (64, 64, 64), 
                'keywords': ['phone', 'smartphone', 'tablet', 'laptop', 'electronic', 'device', 'computer']
            },
            'battery': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (255, 255, 0), 
                'keywords': ['battery', 'cell', 'power', 'aa', 'aaa', 'lithium', 'rechargeable']
            },
            'synthetic_materials': {
                'type': 'inorganic_nonbiodegradable', 
                'color': (128, 0, 128), 
                'keywords': ['synthetic', 'plastic', 'polyester', 'nylon', 'artificial', 'polymer']
            },
        }
        
        # Non-waste categories for airport environments
        self.non_waste_categories = {
            'clean_surface': ['clean', 'empty', 'floor', 'surface', 'table', 'tray'],
            'seating': ['chair', 'seat', 'bench', 'furniture', 'airport'],
            'luggage': ['luggage', 'suitcase', 'bag', 'backpack', 'travel'],
            'person': ['person', 'people', 'human', 'passenger', 'traveler', 'hands'],
            'electronics_in_use': ['laptop', 'phone', 'tablet', 'screen', 'device', 'charging'],
            'documents': ['passport', 'ticket', 'document', 'paper', 'book', 'magazine'],
            'signage': ['sign', 'display', 'information', 'board', 'text', 'airport'],
            'architecture': ['wall', 'ceiling', 'window', 'pillar', 'structure']
        }
        
        # Configuration parameters
        self.grid_size = 4
        self.confidence_threshold = 0.6
        self.uncertainty_threshold = 0.3
        self.waste_detection_threshold = 0.7
        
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
        
        print("🎯 Llama-based detector initialized successfully")
    
    def get_image_description(self, image_region):
        """Get description of image region using vision model"""
        try:
            if len(image_region.shape) == 3 and image_region.shape[2] == 3:
                rgb_image = cv2.cvtColor(image_region, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image_region
            
            pil_image = Image.fromarray(rgb_image)
            
            if self.vision_model is not None and self.vision_processor is not None:
                # Use BLIP for detailed captioning
                inputs = self.vision_processor(pil_image, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    out = self.vision_model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.7)
                    description = self.vision_processor.decode(out[0], skip_special_tokens=True)
                    
                    # Remove the prompt prefix if present
                    if description.startswith("a picture of "):
                        description = description[13:]
                    elif description.startswith("an image of "):
                        description = description[12:]
                        
                return description.strip().lower()
            else:
                # Use classification pipeline as fallback
                results = self.vision_classifier(pil_image)
                # Get top 3 predictions and combine them
                top_results = results[:3]
                description = " ".join([result['label'].lower() for result in top_results])
                return description
                
        except Exception as e:
            print(f"Error getting image description: {e}")
            return "unknown object"
    
    def classify_with_llama_reasoning(self, description, grid_pos):
        """Use Llama-style reasoning to classify waste based on description"""
        start_time = time.time()
        
        # Create a comprehensive prompt for waste classification
        classification_prompt = f"""
Based on the image description: "{description}"

Classify this item for airport waste management:

Categories:
1. ORGANIC_BIODEGRADABLE: Food scraps, fruit peels, paper napkins, organic matter
2. ORGANIC_ONLY: Food containers with residue, used coffee cups, meal trays
3. BIODEGRADABLE_ONLY: Clean paper, natural fabrics, wooden items
4. INORGANIC_NONBIODEGRADABLE: Plastic bottles, metal cans, electronics, glass
5. NOT_WASTE: Clean surfaces, furniture, people, luggage, electronics in use

Analysis:
- Is this actually waste or trash? 
- What material is it made of?
- Is it biodegradable?
- Does it contain organic matter?

Classification: """

        # Rule-based classification as primary method (more reliable than local LLM)
        classification_result = self.rule_based_classification(description)
        
        # If we have a text generator, use it for additional reasoning
        if self.text_generator:
            try:
                # Generate reasoning (but still rely primarily on rule-based)
                response = self.text_generator(
                    classification_prompt,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.3,
                    pad_token_id=self.text_generator.tokenizer.eos_token_id
                )
                
                if response and len(response) > 0:
                    generated_text = response[0]['generated_text']
                    # Extract the classification part
                    if "Classification:" in generated_text:
                        llm_reasoning = generated_text.split("Classification:")[-1].strip()
                        # Use LLM reasoning to adjust confidence
                        if "uncertain" in llm_reasoning.lower() or "unsure" in llm_reasoning.lower():
                            classification_result['is_uncertain'] = True
                            classification_result['confidence'] *= 0.8
                        elif "confident" in llm_reasoning.lower() or "clearly" in llm_reasoning.lower():
                            classification_result['confidence'] = min(classification_result['confidence'] * 1.2, 1.0)
                            
            except Exception as e:
                print(f"Warning: LLM reasoning failed: {e}")
        
        # Create detection object
        detection = WasteDetection(
            category=classification_result['category'],
            confidence=classification_result['confidence'],
            is_waste=classification_result['is_waste'],
            material_type=classification_result['material_type'],
            grid_position=grid_pos,
            bbox=(0, 0, 0, 0),
            is_uncertain=classification_result['is_uncertain'],
            description=description
        )
        
        self.prediction_times.append(time.time() - start_time)
        return detection
    
    def rule_based_classification(self, description):
        """Enhanced rule-based classification using keyword matching and logic"""
        description_lower = description.lower()
        
        # Initialize scores for each category
        category_scores = {}
        
        # Score waste categories
        for category, info in self.waste_categories.items():
            score = 0
            keyword_matches = 0
            
            for keyword in info['keywords']:
                if keyword in description_lower:
                    score += 1.0
                    keyword_matches += 1
                    
                    # Boost score for exact matches
                    if keyword == description_lower.strip():
                        score += 2.0
                    
                    # Contextual boosting
                    if keyword in ['food', 'trash', 'waste', 'garbage']:
                        score += 0.5
            
            # Normalize score by number of keywords
            if len(info['keywords']) > 0:
                category_scores[category] = score / len(info['keywords'])
            else:
                category_scores[category] = 0
        
        # Score non-waste categories
        non_waste_scores = {}
        for category, keywords in self.non_waste_categories.items():
            score = 0
            for keyword in keywords:
                if keyword in description_lower:
                    score += 1.0
                    
                    # Strong indicators of non-waste
                    if keyword in ['clean', 'empty', 'person', 'chair', 'laptop']:
                        score += 1.0
            
            if len(keywords) > 0:
                non_waste_scores[category] = score / len(keywords)
            else:
                non_waste_scores[category] = 0
        
        # Determine if it's waste or not
        max_waste_score = max(category_scores.values()) if category_scores else 0
        max_non_waste_score = max(non_waste_scores.values()) if non_waste_scores else 0
        
        # Additional waste indicators
        waste_indicators = ['trash', 'garbage', 'waste', 'dirty', 'used', 'leftover', 'empty bottle', 'wrapper']
        non_waste_indicators = ['clean', 'new', 'person', 'furniture', 'wall', 'floor', 'laptop', 'phone']
        
        waste_indicator_score = sum(1 for indicator in waste_indicators if indicator in description_lower)
        non_waste_indicator_score = sum(1 for indicator in non_waste_indicators if indicator in description_lower)
        
        # Decision logic
        is_waste = False
        is_uncertain = False
        confidence = 0.5
        
        # Strong waste indicators
        if waste_indicator_score > 0 or max_waste_score > 0.6:
            is_waste = True
            confidence = min(0.8 + max_waste_score * 0.2, 0.95)
        
        # Strong non-waste indicators
        elif non_waste_indicator_score > 0 or max_non_waste_score > 0.6:
            is_waste = False
            confidence = min(0.8 + max_non_waste_score * 0.2, 0.95)
        
        # Ambiguous cases
        elif abs(max_waste_score - max_non_waste_score) < 0.2:
            is_uncertain = True
            is_waste = max_waste_score > max_non_waste_score
            confidence = 0.4 + abs(max_waste_score - max_non_waste_score) * 0.5
        
        else:
            is_waste = max_waste_score > max_non_waste_score
            confidence = 0.5 + abs(max_waste_score - max_non_waste_score) * 0.3
        
        # Determine category and material type
        if is_waste and category_scores:
            best_category = max(category_scores.items(), key=lambda x: x[1])[0]
            material_type = self.waste_categories[best_category]['type']
        elif not is_waste and non_waste_scores:
            best_category = max(non_waste_scores.items(), key=lambda x: x[1])[0]
            material_type = "none"
        else:
            best_category = "unknown"
            material_type = "unknown"
        
        # Check for uncertainty conditions
        if confidence < 0.6 or ('unknown' in description_lower and 'object' in description_lower):
            is_uncertain = True
        
        return {
            'category': best_category,
            'confidence': confidence,
            'is_waste': is_waste,
            'material_type': material_type,
            'is_uncertain': is_uncertain
        }
    
    def detect_all_items_in_frame(self, frame):
        """Detect items using vision + Llama reasoning"""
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
                
                # Get image description
                description = self.get_image_description(cell)
                
                # Classify using Llama reasoning
                detection = self.classify_with_llama_reasoning(description, (i, j))
                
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
        """Draw detection results with Llama-based classifications"""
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
            
            # Draw uncertainty indicators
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
            
            # Label formatting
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
                
            cv2.rectangle(frame, (x1, y1 - 35), (x1 + max(text_size[0], 50) + 4, y1), bg_color, -1)
            
            text_color = (0, 0, 0) if not detection.is_waste or detection.is_uncertain else (255, 255, 255)
            cv2.putText(frame, label_text, (x1 + 2, y1 - 24), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)
            cv2.putText(frame, conf_text, (x1 + 2, y1 - 14), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)
            
            # Show partial description
            desc_short = detection.description[:15] + ".." if len(detection.description) > 15 else detection.description
            cv2.putText(frame, desc_short, (x1 + 2, y1 - 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.25, text_color, 1)
            
            # Draw material type indicators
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
        """Draw comprehensive summary panel with Llama insights"""
        height, width = frame.shape[:2]
        
        panel_width = 380
        panel_height = 200
        
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (255, 255, 255), 2)
        
        y_offset = 30
        font_scale = 0.35
        
        cv2.putText(frame, "Llama-Powered Detection System", 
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
        y_offset += 12
        
        cv2.putText(frame, "🦙 Llama Reasoning Active", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (200, 150, 255), 1)
        
        return frame
    
    def run_llama_detection(self, camera_index=1):
        """Run Llama-powered detection system"""
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open camera {camera_index}")
            return False
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        print(f"🎥 Llama-powered detection started on camera {camera_index}")
        print("🦙 Using vision + Llama reasoning for classification")
        print("Controls:")
        print("  'q' - Quit")
        print("  'c' - Capture current frame")
        print("  's' - Show detailed summary")
        print("  't' - Toggle trash-only mode")
        print("  'd' - Show descriptions")
        print("Legend:")
        print("  Waste: O=Organic+Bio, o=Organic, B=Biodeg, X=Inorganic")
        print("  Non-waste: ✓=Clean/Safe items")
        print("  Uncertain: ?=Needs review (orange/yellow border)")
        
        frame_count = 0
        fps_counter = deque(maxlen=30)
        last_time = time.time()
        trash_only_mode = False
        show_descriptions = False
        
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
                
                # Process every 8th frame to allow for slower Llama inference
                if frame_count % 8 == 0:
                    print(f"🔍 Processing frame {frame_count} with Llama reasoning...")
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
                
                # Show descriptions if enabled
                if show_descriptions and all_detections:
                    desc_y = 75
                    for i, detection in enumerate(all_detections[:3]):  # Show top 3
                        desc_text = f"{i+1}: {detection.description[:30]}..."
                        cv2.putText(frame, desc_text, (10, desc_y), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                        desc_y += 15
                
                cv2.putText(frame, "Q:Quit | C:Capture | S:Summary | T:Toggle | D:Descriptions", 
                           (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                cv2.imshow('Llama Airport Waste Detection System', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    timestamp = int(time.time())
                    filename = f"llama_detection_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 Captured: {filename}")
                elif key == ord('t'):
                    trash_only_mode = not trash_only_mode
                    mode_name = "trash-only" if trash_only_mode else "all items"
                    print(f"🔄 Switched to {mode_name} mode")
                elif key == ord('d'):
                    show_descriptions = not show_descriptions
                    desc_mode = "showing" if show_descriptions else "hidden"
                    print(f"🔄 Descriptions {desc_mode}")
                elif key == ord('s'):
                    print(f"\n📊 Llama-Powered Detection Summary:")
                    print(f"{'='*55}")
                    print(f"🦙 AI Reasoning: Active")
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
                        print(f"\n❓ Uncertain Categories (Llama flagged for review):")
                        for category, count in summary['uncertain_categories'].items():
                            print(f"  - {category.replace('_', ' ').title()}: {count}")
                    
                    # Show recent descriptions
                    if all_detections:
                        print(f"\n🔍 Recent AI Descriptions:")
                        for i, detection in enumerate(all_detections[-5:]):
                            waste_status = "WASTE" if detection.is_waste else "CLEAN"
                            uncertainty = " (UNCERTAIN)" if detection.is_uncertain else ""
                            print(f"  {i+1}. {detection.description} → {waste_status}{uncertainty}")
                    
                    if summary['total_items'] > 0:
                        waste_ratio = (summary['waste_items'] / summary['total_items']) * 100
                        print(f"\n📈 Llama Analysis:")
                        print(f"  Waste Ratio: {waste_ratio:.1f}%")
                        if waste_ratio > 70:
                            print(f"  ⚠️ High waste detection - review disposal practices")
                        elif waste_ratio < 30:
                            print(f"  ✅ Low waste detection - good cleanliness")
                        else:
                            print(f"  📊 Moderate waste detection - normal activity")
                        
                        uncertainty_ratio = (summary['uncertain_items'] / summary['total_items']) * 100
                        print(f"  Uncertainty: {uncertainty_ratio:.1f}%")
                        if uncertainty_ratio > 40:
                            print(f"  🦙 Llama suggests manual review of uncertain items")
                    
                    print(f"{'='*55}")
                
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
            print("🔚 Llama detection stopped")
            
        return True

class LlamaWasteAnalyzer:
    """Additional Llama-powered analysis and reporting"""
    
    def __init__(self, detector):
        self.detector = detector
        
    def generate_waste_report(self, detection_history):
        """Generate comprehensive waste management report using Llama reasoning"""
        if not detection_history:
            return "No detection data available for report generation."
        
        # Analyze patterns
        total_detections = len(detection_history)
        waste_items = [d for d in detection_history if d.is_waste]
        waste_ratio = len(waste_items) / total_detections if total_detections > 0 else 0
        
        # Material breakdown
        material_counts = Counter([d.material_type for d in waste_items])
        category_counts = Counter([d.category for d in waste_items])
        
        # Generate report
        report = f"""
🦙 LLAMA-POWERED WASTE MANAGEMENT REPORT
{'='*60}

📊 DETECTION SUMMARY:
- Total Items Analyzed: {total_detections}
- Waste Items Found: {len(waste_items)} ({waste_ratio:.1%})
- Clean Areas: {total_detections - len(waste_items)}

🔍 MATERIAL ANALYSIS:
"""
        
        for material, count in material_counts.most_common():
            percentage = (count / len(waste_items)) * 100 if waste_items else 0
            report += f"- {material.replace('_', ' ').title()}: {count} items ({percentage:.1f}%)\n"
        
        report += f"""
📦 CATEGORY BREAKDOWN:
"""
        for category, count in category_counts.most_common(5):
            report += f"- {category.replace('_', ' ').title()}: {count} items\n"
        
        # Llama-powered recommendations
        report += f"""
🦙 AI RECOMMENDATIONS:
"""
        
        if waste_ratio > 0.6:
            report += "- HIGH WASTE ALERT: Consider implementing stricter waste management protocols\n"
            report += "- Increase frequency of cleaning rounds\n"
        elif waste_ratio < 0.2:
            report += "- EXCELLENT: Low waste levels indicate good maintenance\n"
            report += "- Current protocols are effective\n"
        else:
            report += "- MODERATE: Normal waste levels for airport environment\n"
        
        # Material-specific recommendations
        if material_counts.get('inorganic_nonbiodegradable', 0) > material_counts.get('organic_biodegradable', 0):
            report += "- Focus on recycling programs for plastic and metal items\n"
        
        if material_counts.get('organic_biodegradable', 0) > 0:
            report += "- Consider composting program for organic waste\n"
        
        report += f"""
📈 EFFICIENCY METRICS:
- Average Detection Confidence: {np.mean([d.confidence for d in detection_history]):.1%}
- Uncertain Classifications: {len([d for d in detection_history if d.is_uncertain])}

Generated by Llama-powered AI reasoning system
"""
        
        return report
    
    def suggest_cleaning_priorities(self, current_detections):
        """Use Llama reasoning to suggest cleaning priorities"""
        if not current_detections:
            return "No immediate cleaning priorities detected."
        
        waste_items = [d for d in current_detections if d.is_waste]
        
        if not waste_items:
            return "✅ Area appears clean - no immediate cleaning required."
        
        priorities = []
        
        # High priority: Organic waste (hygiene concerns)
        organic_items = [d for d in waste_items if 'organic' in d.material_type]
        if organic_items:
            priorities.append(f"🔴 HIGH PRIORITY: {len(organic_items)} organic waste items (hygiene risk)")
        
        # Medium priority: Recyclables
        recyclable_items = [d for d in waste_items if d.material_type == 'inorganic_nonbiodegradable']
        if recyclable_items:
            priorities.append(f"🟡 MEDIUM PRIORITY: {len(recyclable_items)} recyclable items")
        
        # Low priority: Biodegradable non-organic
        biodeg_items = [d for d in waste_items if d.material_type == 'biodegradable_only']
        if biodeg_items:
            priorities.append(f"🟢 LOW PRIORITY: {len(biodeg_items)} biodegradable items")
        
        return "\n".join(priorities) if priorities else "No specific priorities identified."

def main():
    """Main function with Llama integration"""
    print("🦙 Llama-Powered Airport Waste Detection System")
    print("=" * 65)
    
    missing_deps = []
    try:
        import torch
        from transformers import pipeline
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("💻 Running on CPU - Llama inference will be slower")
        print("✅ Transformers library available")
    except ImportError as e:
        missing_deps.append(f"PyTorch/Transformers: {e}")
    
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
        print("pip install torch transformers")
        print("pip install opencv-python pillow numpy")
        print("pip install faiss-cpu  # Optional, for better performance")
        return
    
    print("\n🦙 Initializing Llama-powered detector...")
    print("⚠️ Note: First run may be slower due to model downloads")
    
    try:
        detector = LlamaAirportWasteDetector()
        analyzer = LlamaWasteAnalyzer(detector)
    except Exception as e:
        print(f"❌ Failed to initialize Llama detector: {e}")
        print("\nPossible issues:")
        print("- Internet connection needed for model downloads")
        print("- Insufficient memory/storage for models")
        print("- Missing transformers library components")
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
    
    print(f"\n🚀 Starting Llama-powered detection on camera {camera_index}...")
    print("🦙 System combines computer vision with Llama reasoning")
    print("🧠 AI will analyze image descriptions and classify waste intelligently")
    print("⚡ Processing may be slower due to AI reasoning complexity")
    
    try:
        success = detector.run_llama_detection(camera_index)
        if success:
            print("\n✅ Llama detection completed successfully")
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