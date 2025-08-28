import cv2
import numpy as np
import time
from collections import deque, Counter
import os
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import threading

# Simplified imports to avoid bus errors on macOS
try:
    import torch
    TORCH_AVAILABLE = torch.cuda.is_available()
    print(f"✅ PyTorch available - CUDA: {TORCH_AVAILABLE}")
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️ PyTorch not available - using CPU-only mode")

@dataclass
class WasteDetection:
    """Lightweight data class for waste detection results"""
    category: str
    confidence: float
    is_waste: bool
    material_type: str
    grid_position: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    is_uncertain: bool = False

class StableMacOSWasteDetector:
    def __init__(self, device: str = "cpu"):
        """Initialize stable waste detector optimized for macOS"""
        self.device = device
        print(f"🍎 macOS-optimized detector using: {self.device}")
        
        # Skip heavy ML models to avoid bus errors - use pure computer vision
        print("⚡ Using lightweight computer vision (no heavy ML models)")
        
        # Pre-compiled waste detection patterns optimized for speed
        self.waste_patterns = {
            # High confidence waste indicators
            'obvious_trash': {
                'color_ranges': [(0, 50), (200, 255)],  # Very dark or very bright (often trash)
                'texture_threshold': 60,  # High texture variance
                'size_factor': 1.2,
                'type': 'inorganic_nonbiodegradable'
            },
            'round_objects': {  # Bottles, cans, cups
                'circularity_min': 0.3,
                'area_range': (500, 5000),
                'type': 'inorganic_nonbiodegradable'
            },
            'rectangular_items': {  # Boxes, papers, phones
                'aspect_ratio_range': (0.5, 2.0),
                'area_range': (800, 8000),
                'type': 'biodegradable_only'
            },
            'organic_colors': {  # Food items
                'color_ranges': [(10, 40), (80, 120), (140, 180)],  # Browns, greens, oranges
                'saturation_min': 30,
                'type': 'organic_biodegradable'
            }
        }
        
        # Material classifications
        self.material_types = {
            'organic_biodegradable': {'color': (0, 255, 0), 'symbol': 'O'},
            'organic_only': {'color': (255, 200, 0), 'symbol': 'o'},
            'biodegradable_only': {'color': (0, 150, 255), 'symbol': 'B'},
            'inorganic_nonbiodegradable': {'color': (255, 0, 0), 'symbol': 'X'},
            'none': {'color': (100, 200, 100), 'symbol': '✓'}
        }
        
        # Configuration optimized for performance
        self.grid_size = 3
        self.confidence_threshold = 0.4
        self.processing_interval = 4  # Process every 4th frame
        
        # Performance tracking
        self.frame_times = deque(maxlen=20)
        self.detection_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        
        print("🎯 Stable macOS detector initialized successfully")
    
    def analyze_region_computer_vision(self, region, grid_pos):
        """Pure computer vision analysis - no ML models to avoid bus errors"""
        start_time = time.time()
        
        try:
            # Create region signature for caching
            region_hash = hash(region.tobytes()[::500])  # Sample for speed
            
            if region_hash in self.detection_cache:
                self.cache_hits += 1
                cached_result = self.detection_cache[region_hash]
                cached_result.grid_position = grid_pos  # Update position
                return cached_result
            
            self.cache_misses += 1
            
            # Convert to different color spaces for analysis
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            
            # Feature extraction
            features = self.extract_visual_features(region, hsv, gray)
            
            # Classification based on visual features
            classification = self.classify_by_features(features)
            
            # Create detection result
            detection = WasteDetection(
                category=classification['category'],
                confidence=classification['confidence'],
                is_waste=classification['is_waste'],
                material_type=classification['material_type'],
                grid_position=grid_pos,
                bbox=(0, 0, 0, 0),
                is_uncertain=classification['is_uncertain']
            )
            
            # Cache result
            if len(self.detection_cache) < 50:  # Limit cache size
                self.detection_cache[region_hash] = detection
            
            processing_time = time.time() - start_time
            self.frame_times.append(processing_time)
            
            return detection
            
        except Exception as e:
            print(f"⚠️ Analysis error: {e}")
            return WasteDetection("unknown", 0.3, False, "none", grid_pos, (0,0,0,0), True)
    
    def extract_visual_features(self, region, hsv, gray):
        """Extract visual features using pure OpenCV"""
        features = {}
        
        try:
            height, width = region.shape[:2]
            
            # Color analysis
            mean_brightness = np.mean(gray)
            brightness_std = np.std(gray)
            
            # HSV analysis
            h_mean = np.mean(hsv[:,:,0])
            s_mean = np.mean(hsv[:,:,1])
            v_mean = np.mean(hsv[:,:,2])
            
            # Texture analysis
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Edge detection
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (width * height)
            
            # Contour analysis
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Shape analysis
            largest_contour_area = 0
            circularity = 0
            aspect_ratio = 1.0
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                largest_contour_area = cv2.contourArea(largest_contour)
                
                if largest_contour_area > 100:
                    # Calculate circularity
                    perimeter = cv2.arcLength(largest_contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * largest_contour_area / (perimeter * perimeter)
                    
                    # Calculate aspect ratio
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    aspect_ratio = w / h if h > 0 else 1.0
            
            # Color dominance
            bgr_mean = np.mean(region, axis=(0,1))
            dominant_color = np.argmax(bgr_mean)  # 0=Blue, 1=Green, 2=Red
            
            features = {
                'brightness': mean_brightness,
                'brightness_std': brightness_std,
                'hue': h_mean,
                'saturation': s_mean,
                'value': v_mean,
                'texture': laplacian_var,
                'edge_density': edge_density,
                'contour_area': largest_contour_area,
                'circularity': circularity,
                'aspect_ratio': aspect_ratio,
                'dominant_color': dominant_color,
                'total_area': width * height
            }
            
        except Exception as e:
            print(f"⚠️ Feature extraction error: {e}")
            features = {'brightness': 128, 'texture': 0, 'edge_density': 0, 'circularity': 0}
        
        return features
    
    def classify_by_features(self, features):
        """Classify waste based on visual features"""
        is_waste = False
        confidence = 0.3
        material_type = "none"
        category = "clean_surface"
        is_uncertain = False
        
        try:
            # Waste detection logic based on visual cues
            waste_score = 0
            
            # Dark objects often indicate waste
            if features.get('brightness', 128) < 80:
                waste_score += 0.3
                material_type = "inorganic_nonbiodegradable"
                category = "dark_object"
            
            # High texture variance (crumpled items, food waste)
            if features.get('texture', 0) > 100:
                waste_score += 0.4
                if features.get('saturation', 0) > 50:  # Colorful textured items
                    material_type = "organic_biodegradable"
                    category = "food_scraps"
                else:
                    material_type = "biodegradable_only"
                    category = "paper_waste"
            
            # Round objects (bottles, cans, cups)
            if features.get('circularity', 0) > 0.4 and features.get('contour_area', 0) > 500:
                waste_score += 0.5
                material_type = "inorganic_nonbiodegradable"
                category = "round_container"
            
            # Small scattered objects
            if features.get('contour_area', 0) < 200 and features.get('edge_density', 0) > 0.1:
                waste_score += 0.3
                material_type = "organic_biodegradable"
                category = "small_debris"
            
            # Rectangular objects (phones, papers, boxes)
            aspect_ratio = features.get('aspect_ratio', 1.0)
            if 0.3 < aspect_ratio < 3.0 and features.get('contour_area', 0) > 1000:
                if features.get('brightness', 128) > 150:  # Bright rectangular = clean
                    waste_score -= 0.2
                    category = "clean_object"
                else:  # Dark rectangular = potential waste
                    waste_score += 0.2
                    material_type = "biodegradable_only"
                    category = "rectangular_item"
            
            # Color-based classification
            if features.get('dominant_color', 0) == 1 and features.get('saturation', 0) > 40:  # Green
                if features.get('brightness', 128) < 100:
                    waste_score += 0.3
                    material_type = "organic_biodegradable"
                    category = "organic_matter"
            
            # Very clean/bright areas
            if features.get('brightness', 128) > 200 and features.get('texture', 0) < 20:
                waste_score = 0
                category = "clean_surface"
                material_type = "none"
            
            # Final decision
            is_waste = waste_score > 0.4
            confidence = min(max(waste_score, 0.2), 0.9)
            
            # Uncertainty detection
            if 0.3 < waste_score < 0.6:
                is_uncertain = True
            
            if not is_waste:
                material_type = "none"
                if category == "clean_surface":
                    pass  # Keep clean_surface
                elif "object" in category:
                    category = "clean_object"
                else:
                    category = "non_waste_item"
            
        except Exception as e:
            print(f"⚠️ Classification error: {e}")
            is_uncertain = True
        
        return {
            'category': category,
            'confidence': confidence,
            'is_waste': is_waste,
            'material_type': material_type,
            'is_uncertain': is_uncertain
        }
    
    def detect_items_in_frame(self, frame):
        """Detect items using stable computer vision"""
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
                
                # Skip very small regions
                if cell.shape[0] < 30 or cell.shape[1] < 30:
                    continue
                
                try:
                    detection = self.analyze_region_computer_vision(cell, (i, j))
                    
                    if detection and detection.confidence > self.confidence_threshold:
                        detection.bbox = (x1, y1, x2, y2)
                        all_detections.append(detection)
                        
                except Exception as e:
                    print(f"⚠️ Region detection error: {e}")
                    continue
        
        return all_detections
    
    def get_summary(self, detections):
        """Fast summary generation"""
        if not detections:
            return {
                'total_items': 0, 'waste_items': 0, 'non_waste_items': 0,
                'organic_biodegradable': 0, 'organic_only': 0, 'biodegradable_only': 0,
                'inorganic_nonbiodegradable': 0, 'uncertain_items': 0,
                'detection_confidence': 0.0
            }
        
        waste_items = [d for d in detections if d.is_waste]
        material_counts = Counter([d.material_type for d in waste_items])
        
        return {
            'total_items': len(detections),
            'waste_items': len(waste_items),
            'non_waste_items': len(detections) - len(waste_items),
            'organic_biodegradable': material_counts.get('organic_biodegradable', 0),
            'organic_only': material_counts.get('organic_only', 0),
            'biodegradable_only': material_counts.get('biodegradable_only', 0),
            'inorganic_nonbiodegradable': material_counts.get('inorganic_nonbiodegradable', 0),
            'uncertain_items': sum(1 for d in detections if d.is_uncertain),
            'detection_confidence': sum(d.confidence for d in detections) / len(detections)
        }
    
    def draw_detections(self, frame, detections):
        """Simple, stable detection drawing"""
        if not detections:
            return frame
        
        try:
            height, width = frame.shape[:2]
            cell_height = height // self.grid_size
            cell_width = width // self.grid_size
            
            # Draw simple grid
            for i in range(1, self.grid_size):
                cv2.line(frame, (i * cell_width, 0), (i * cell_width, height), (150, 150, 150), 1)
                cv2.line(frame, (0, i * cell_height), (width, i * cell_height), (150, 150, 150), 1)
            
            # Draw detections
            for detection in detections:
                x1, y1, x2, y2 = detection.bbox
                
                # Get color and symbol
                material_info = self.material_types.get(detection.material_type, 
                                                       {'color': (128, 128, 128), 'symbol': '?'})
                color = material_info['color']
                symbol = material_info['symbol']
                
                # Draw rectangle
                thickness = 3 if detection.is_uncertain else 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Draw label background
                label_text = detection.category.replace('_', ' ')[:8]
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + 80, y1), color, -1)
                
                # Draw text
                cv2.putText(frame, label_text, (x1 + 2, y1 - 12), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
                cv2.putText(frame, f"{detection.confidence:.0%}", (x1 + 2, y1 - 2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
                
                # Draw center symbol
                center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(frame, (center_x, center_y), 6, color, -1)
                cv2.putText(frame, symbol, (center_x-3, center_y+2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
                
                # Uncertainty indicator
                if detection.is_uncertain:
                    cv2.putText(frame, "?", (center_x + 10, center_y - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)
        
        except Exception as e:
            print(f"⚠️ Drawing error: {e}")
        
        return frame
    
    def draw_summary_panel(self, frame, summary, fps=0):
        """Simple summary panel"""
        try:
            height, width = frame.shape[:2]
            
            # Simple black panel
            cv2.rectangle(frame, (width - 280, 10), (width - 10, 120), (0, 0, 0), -1)
            cv2.rectangle(frame, (width - 280, 10), (width - 10, 120), (255, 255, 255), 1)
            
            y = 25
            cv2.putText(frame, "🍎 macOS Stable Detection", (width - 275, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y += 15
            
            cv2.putText(frame, f"Items: {summary['total_items']} | Waste: {summary['waste_items']}", 
                       (width - 275, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            y += 12
            
            cv2.putText(frame, f"FPS: {fps:.1f} | Cache: {self.cache_hits}/{self.cache_hits + self.cache_misses}", 
                       (width - 275, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            y += 15
            
            if summary['waste_items'] > 0:
                cv2.putText(frame, f"O:{summary['organic_biodegradable']} B:{summary['biodegradable_only']} X:{summary['inorganic_nonbiodegradable']}", 
                           (width - 275, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 200, 0), 1)
                y += 12
            
            cv2.putText(frame, f"Confidence: {summary['detection_confidence']:.0%}", 
                       (width - 275, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 255, 255), 1)
            
        except Exception as e:
            print(f"⚠️ Panel drawing error: {e}")
        
        return frame
    
    def run_stable_detection(self, camera_index=0):
        """Run stable detection optimized for macOS phone cameras"""
        
        # Enhanced camera initialization for macOS
        print("🍎 Initializing macOS camera connection...")
        
        # Try AVFoundation backend first (best for macOS)
        cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        
        if not cap.isOpened():
            print("⚠️ AVFoundation failed, trying default backend...")
            cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("❌ Could not open camera 0")
            print("📱 macOS Phone Camera Troubleshooting:")
            print("   1. Close all camera apps (Photo Booth, FaceTime, etc.)")
            print("   2. Check System Preferences > Security & Privacy > Camera")
            print("   3. Make sure Terminal/Python has camera permissions")
            print("   4. Try disconnecting and reconnecting USB cable")
            print("   5. For iPhone: Trust this computer when prompted")
            return False
        
        # Verify camera is working
        ret, test_frame = cap.read()
        if not ret or test_frame is None:
            print("❌ Camera opened but can't read frames")
            cap.release()
            return False
        
        print(f"✅ Camera 0 connected successfully")
        print(f"📐 Resolution: {test_frame.shape[1]}x{test_frame.shape[0]}")
        
        # Optimize camera settings for macOS
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print("🔧 Camera settings optimized")
        except Exception as e:
            print(f"⚠️ Some camera settings couldn't be applied: {e}")
        
        print("🚀 Starting stable detection...")
        print("Controls:")
        print("  'q' - Quit")
        print("  'c' - Capture")
        print("  's' - Summary")
        print("  't' - Toggle mode")
        print("  'r' - Reset cache")
        
        frame_count = 0
        fps_counter = deque(maxlen=20)
        last_time = time.time()
        trash_only_mode = False
        
        all_detections = []
        summary = self.get_summary([])
        
        consecutive_failures = 0
        max_failures = 5
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= max_failures:
                        print("❌ Lost camera connection")
                        break
                    continue
                else:
                    consecutive_failures = 0
                
                # Calculate FPS
                current_time = time.time()
                if last_time > 0:
                    fps = 1.0 / (current_time - last_time)
                    fps_counter.append(fps)
                last_time = current_time
                
                # Process frames
                if frame_count % self.processing_interval == 0:
                    try:
                        all_detections = self.detect_items_in_frame(frame)
                        summary = self.get_summary(all_detections)
                    except Exception as e:
                        print(f"⚠️ Detection error: {e}")
                        all_detections = []
                
                # Display
                try:
                    display_detections = [d for d in all_detections if d.is_waste] if trash_only_mode else all_detections
                    frame = self.draw_detections(frame, display_detections)
                    
                    avg_fps = np.mean(fps_counter) if fps_counter else 0
                    frame = self.draw_summary_panel(frame, summary, avg_fps)
                    
                    # Status
                    mode = "TRASH ONLY" if trash_only_mode else "ALL ITEMS"
                    cv2.putText(frame, f"📱 Phone | {mode}", (10, 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    
                    cv2.putText(frame, "Q:Quit C:Cap S:Sum T:Mode R:Reset", 
                               (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    
                    cv2.imshow('🍎 Stable macOS Waste Detection', frame)
                    
                except Exception as e:
                    print(f"⚠️ Display error: {e}")
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    try:
                        filename = f"macos_detection_{int(time.time())}.jpg"
                        cv2.imwrite(filename, frame)
                        print(f"📸 Saved: {filename}")
                    except Exception as e:
                        print(f"❌ Save failed: {e}")
                elif key == ord('t'):
                    trash_only_mode = not trash_only_mode
                    print(f"🔄 Mode: {'trash only' if trash_only_mode else 'all items'}")
                elif key == ord('r'):
                    self.detection_cache.clear()
                    self.cache_hits = 0
                    self.cache_misses = 0
                    print("🗑️ Cache reset")
                elif key == ord('s'):
                    self.print_summary(summary, avg_fps)
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\n🛑 Stopped by user")
        except Exception as e:
            print(f"❌ Runtime error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            try:
                cap.release()
                cv2.destroyAllWindows()
                print("🔚 Detection stopped safely")
            except Exception as e:
                print(f"⚠️ Cleanup error: {e}")
        
        return True
    
    def print_summary(self, summary, fps):
        """Print detection summary"""
        print(f"\n🍎 macOS DETECTION SUMMARY")
        print(f"{'='*35}")
        print(f"📊 Performance: {fps:.1f} FPS")
        print(f"📦 Total Items: {summary['total_items']}")
        print(f"🗑️ Waste Items: {summary['waste_items']}")
        print(f"✅ Clean Items: {summary['non_waste_items']}")
        print(f"❓ Uncertain: {summary['uncertain_items']}")
        print(f"📈 Avg Confidence: {summary['detection_confidence']:.0%}")
        
        if summary['waste_items'] > 0:
            print(f"\n🔍 Waste Breakdown:")
            print(f"   🌱 Organic+Bio: {summary['organic_biodegradable']}")
            print(f"   ♻️ Biodegradable: {summary['biodegradable_only']}")
            print(f"   🚫 Inorganic: {summary['inorganic_nonbiodegradable']}")
        
        cache_total = self.cache_hits + self.cache_misses
        if cache_total > 0:
            cache_ratio = self.cache_hits / cache_total
            print(f"⚡ Cache Efficiency: {cache_ratio:.0%}")
        
        print(f"{'='*35}")

def check_macos_permissions():
    """Check macOS camera permissions"""
    print("🍎 macOS Camera Permission Check:")
    print("   📋 Go to: System Preferences > Security & Privacy > Privacy > Camera")
    print("   ✅ Make sure Terminal (or your Python IDE) is allowed")
    print("   🔄 You may need to restart Terminal after granting permission")
    print()

def main():
    """Main function optimized for macOS"""
    print("🍎 macOS STABLE WASTE DETECTION")
    print("=" * 40)
    print("⚡ Lightweight computer vision (no heavy AI models)")
    print("🚀 Optimized to avoid bus errors on macOS")
    
    # Check dependencies
    try:
        import cv2
        import numpy as np
        from PIL import Image
        print("✅ Core dependencies available")
        print(f"📹 OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"❌ Missing dependencies: {e}")
        print("📦 Install: pip install opencv-python pillow numpy")
        return
    
    # Check camera permissions
    check_macos_permissions()
    
    print("\n🔧 Initializing stable detector...")
    
    try:
        detector = StableMacOSWasteDetector()
    except Exception as e:
        print(f"❌ Detector initialization failed: {e}")
        return
    
    print(f"\n📱 Connecting to camera 0 (phone camera)...")
    print("🔍 Note: Make sure your phone camera app is closed")
    
    try:
        success = detector.run_stable_detection(camera_index=0)
        if success:
            print("\n✅ Detection completed successfully")
        else:
            print("\n❌ Detection failed")
            print("\n💡 Alternative options:")
            print("   • Use DroidCam app for wireless phone camera")
            print("   • Try built-in MacBook camera (usually camera 1)")
            print("   • Use OBS Virtual Camera")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n🛠️ This might help:")
        print("   • Restart Terminal")
        print("   • Check camera permissions in System Preferences")
        print("   • Close all other camera applications")

# Additional macOS-specific optimizations
def optimize_for_macos():
    """Apply macOS-specific optimizations"""
    try:
        # Set OpenCV to use fewer threads on macOS to avoid conflicts
        cv2.setNumThreads(1)
        cv2.setUseOptimized(True)
        
        # macOS memory optimization
        import gc
        gc.set_threshold(700, 10, 10)  # More aggressive garbage collection
        
        print("🍎 macOS optimizations applied")
    except Exception as e:
        print(f"⚠️ Optimization warning: {e}")

def test_camera_only():
    """Simple camera test without any AI processing"""
    print("\n🧪 Testing camera 0 connection only...")
    
    try:
        # Try AVFoundation first (best for macOS)
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera 0")
            return False
        
        print("✅ Camera opened successfully")
        
        # Test frame reading
        for i in range(5):
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"✅ Frame {i+1}: {frame.shape}")
            else:
                print(f"❌ Frame {i+1}: Failed")
                
        cap.release()
        return True
        
    except Exception as e:
        print(f"❌ Camera test error: {e}")
        return False

def simple_camera_viewer():
    """Simple camera viewer without any processing"""
    print("\n📹 Simple Camera Viewer (no AI processing)")
    print("Press 'q' to quit, 'c' to capture")
    
    try:
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
            
        if not cap.isOpened():
            print("❌ Cannot access camera")
            return
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Cannot read frame")
                break
                
            # Just show the frame with minimal processing
            cv2.putText(frame, f"Frame: {frame_count} | Press Q to quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('📱 Phone Camera Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                filename = f"test_capture_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Saved: {filename}")
            
            frame_count += 1
            
    except Exception as e:
        print(f"❌ Viewer error: {e}")
    finally:
        try:
            cap.release()
            cv2.destroyAllWindows()
        except:
            pass

if __name__ == "__main__":
    # Apply macOS optimizations first
    optimize_for_macos()
    
    print("🍎 macOS Camera Setup Options:")
    print("1. Run full waste detection")
    print("2. Test camera connection only") 
    print("3. Simple camera viewer (no AI)")
    
    try:
        choice = input("Choose option (1-3) or Enter for option 1: ").strip()
        
        if choice == "2":
            test_camera_only()
        elif choice == "3":
            simple_camera_viewer()
        else:
            main()
            
    except KeyboardInterrupt:
        print("\n🛑 Cancelled by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n🛠️ Try running option 2 or 3 to test camera connection first")