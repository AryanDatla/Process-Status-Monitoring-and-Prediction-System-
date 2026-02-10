#!/usr/bin/env python3
"""
Color State Detection and Prediction System
Detects red and green colors from webcam feed and predicts state durations
"""

import cv2
import numpy as np
from collections import deque
from datetime import datetime
import time
import json


class ColorStateDetector:
    """Detects and tracks color states (ON/OFF/BLINK) from video feed"""
    
    def __init__(self, color_name, hsv_lower, hsv_upper, min_area=500):
        self.color_name = color_name
        self.hsv_lower = np.array(hsv_lower)
        self.hsv_upper = np.array(hsv_upper)
        self.min_area = min_area
        
        # State tracking
        self.current_state = "OFF"
        self.state_start_time = time.time()
        self.state_history = deque(maxlen=1000)  # Store last 1000 state changes
        
        # Blink detection
        self.blink_threshold = 0.5  # seconds - max duration for a blink
        self.blink_pattern = deque(maxlen=10)  # Track recent ON/OFF patterns
        
        # Statistics
        self.total_on_time = 0
        self.total_off_time = 0
        self.total_blinks = 0
        
    def detect_color(self, frame):
        """Detect color in frame and return whether it's present"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        
        # Morphological operations to reduce noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Check if any significant color region exists
        color_present = False
        largest_area = 0
        largest_contour = None
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_area:
                color_present = True
                if area > largest_area:
                    largest_area = area
                    largest_contour = contour
        
        return color_present, mask, largest_contour, largest_area
    
    def update_state(self, color_present):
        """Update state based on color presence and detect blinks"""
        current_time = time.time()
        duration = current_time - self.state_start_time
        
        new_state = "ON" if color_present else "OFF"
        
        # State change detected
        if new_state != self.current_state:
            # Check if this was a blink (very short ON or OFF period)
            if duration < self.blink_threshold:
                self.blink_pattern.append((self.current_state, duration))
                
                # Detect blink pattern (rapid ON-OFF-ON or OFF-ON-OFF)
                if len(self.blink_pattern) >= 3:
                    if self.is_blink_pattern():
                        state_to_record = "BLINK"
                        self.total_blinks += 1
                    else:
                        state_to_record = self.current_state
                else:
                    state_to_record = self.current_state
            else:
                state_to_record = self.current_state
                self.blink_pattern.clear()
            
            # Record state change
            self.state_history.append({
                'state': state_to_record,
                'duration': duration,
                'timestamp': datetime.now().isoformat(),
                'end_time': current_time
            })
            
            # Update statistics
            if self.current_state == "ON":
                self.total_on_time += duration
            elif self.current_state == "OFF":
                self.total_off_time += duration
            
            # Update current state
            self.current_state = new_state
            self.state_start_time = current_time
    
    def is_blink_pattern(self):
        """Detect if recent pattern constitutes a blink"""
        if len(self.blink_pattern) < 3:
            return False
        
        # Get last 3 state changes
        recent = list(self.blink_pattern)[-3:]
        states = [s[0] for s in recent]
        durations = [s[1] for s in recent]
        
        # Check for ON-OFF-ON or OFF-ON-OFF pattern with short durations
        if states == ["ON", "OFF", "ON"] or states == ["OFF", "ON", "OFF"]:
            if all(d < self.blink_threshold for d in durations):
                return True
        
        return False
    
    def get_current_duration(self):
        """Get duration of current state"""
        return time.time() - self.state_start_time
    
    def get_statistics(self):
        """Get statistics about state history"""
        return {
            'color': self.color_name,
            'current_state': self.current_state,
            'current_duration': self.get_current_duration(),
            'total_on_time': self.total_on_time,
            'total_off_time': self.total_off_time,
            'total_blinks': self.total_blinks,
            'state_changes': len(self.state_history)
        }


class StatePredictor:
    """Predicts future state durations based on historical patterns"""
    
    def __init__(self, detector):
        self.detector = detector
        
    def get_average_durations(self):
        """Calculate average duration for each state"""
        if not self.detector.state_history:
            return {'ON': 0, 'OFF': 0, 'BLINK': 0}
        
        durations = {'ON': [], 'OFF': [], 'BLINK': []}
        
        for entry in self.detector.state_history:
            state = entry['state']
            duration = entry['duration']
            if state in durations:
                durations[state].append(duration)
        
        averages = {}
        for state, dur_list in durations.items():
            averages[state] = np.mean(dur_list) if dur_list else 0
        
        return averages
    
    def predict_next_state_duration(self, method='average'):
        """Predict how long the next state will last"""
        if method == 'average':
            averages = self.get_average_durations()
            current_state = self.detector.current_state
            return averages.get(current_state, 0)
        
        elif method == 'recent':
            # Use average of last 5 occurrences of current state
            recent_durations = []
            current_state = self.detector.current_state
            
            for entry in reversed(list(self.detector.state_history)):
                if entry['state'] == current_state:
                    recent_durations.append(entry['duration'])
                if len(recent_durations) >= 5:
                    break
            
            return np.mean(recent_durations) if recent_durations else 0
        
        elif method == 'trend':
            # Simple trend analysis - is duration increasing or decreasing?
            current_state = self.detector.current_state
            state_durations = []
            
            for entry in list(self.detector.state_history):
                if entry['state'] == current_state:
                    state_durations.append(entry['duration'])
            
            if len(state_durations) < 3:
                return np.mean(state_durations) if state_durations else 0
            
            # Simple linear trend
            recent = state_durations[-5:]
            if len(recent) >= 2:
                trend = (recent[-1] - recent[0]) / len(recent)
                predicted = recent[-1] + trend
                return max(0, predicted)
            
            return np.mean(state_durations)
        
        return 0
    
    def predict_remaining_time(self, method='average'):
        """Predict remaining time for current state"""
        predicted_total = self.predict_next_state_duration(method)
        current_duration = self.detector.get_current_duration()
        remaining = predicted_total - current_duration
        return max(0, remaining)
    
    def get_prediction_report(self):
        """Generate comprehensive prediction report"""
        return {
            'current_state': self.detector.current_state,
            'current_duration': self.detector.get_current_duration(),
            'predictions': {
                'average_method': {
                    'total_predicted': self.predict_next_state_duration('average'),
                    'remaining': self.predict_remaining_time('average')
                },
                'recent_method': {
                    'total_predicted': self.predict_next_state_duration('recent'),
                    'remaining': self.predict_remaining_time('recent')
                },
                'trend_method': {
                    'total_predicted': self.predict_next_state_duration('trend'),
                    'remaining': self.predict_remaining_time('trend')
                }
            },
            'average_durations': self.get_average_durations()
        }


# noinspection PyUnusedLocal
class MultiColorTracker:
    """Track multiple colors simultaneously"""

    def __init__(self):
        # Define color ranges in HSV
        # Red has two ranges due to hue wrapping at 0/180
        self.detectors = {
            'red': ColorStateDetector('red', [0, 120, 70], [10, 255, 255], min_area=500),
            'red2': ColorStateDetector('red', [170, 120, 70], [180, 255, 255], min_area=500),
            'green': ColorStateDetector('green', [40, 40, 40], [80, 255, 255], min_area=500)
        }

        self.predictors = {
            'red': StatePredictor(self.detectors['red']),
            'green': StatePredictor(self.detectors['green'])
        }

        # Advanced predictors for ML-based predictions
        from src.system_2.advanced_predictor import AdvancedStatePredictor
        self.advanced_predictors = {
            'red': AdvancedStatePredictor(self.detectors['red']),
            'green': AdvancedStatePredictor(self.detectors['green'])
        }

        # Model files
        self.model_filenames = {
            'red': 'red_advanced_predictor_model.pkl',
            'green': 'green_advanced_predictor_model.pkl'
        }

        # Auto-save settings
        import time
        self.last_save_time = time.time()
        self.auto_save_interval = 300  # Save every 5 minutes

        # Try to load existing models
        for color, predictor in self.advanced_predictors.items():
            if predictor.load_model(self.model_filenames[color]):
                print(f"✅ Loaded pre-trained {color} model - predictions available immediately!")
            else:
                print(f"ℹ️  No pre-trained {color} model found - will train after collecting data")
        
    def process_frame(self, frame):
        """Process frame for all colors"""
        results = {}
        
        # Handle red (two ranges)
        red_present_1, mask1, contour1, area1 = self.detectors['red'].detect_color(frame)
        red_present_2, mask2, contour2, area2 = self.detectors['red2'].detect_color(frame)
        red_present = red_present_1 or red_present_2
        red_mask = cv2.bitwise_or(mask1, mask2)
        red_contour = contour1 if area1 > area2 else contour2
        
        self.detectors['red'].update_state(red_present)
        
        # Handle green
        green_present, green_mask, green_contour, _ = self.detectors['green'].detect_color(frame)
        self.detectors['green'].update_state(green_present)
        
        results = {
            'red': {
                'present': red_present,
                'mask': red_mask,
                'contour': red_contour
            },
            'green': {
                'present': green_present,
                'mask': green_mask,
                'contour': green_contour
            }
        }
        
        return results

    @staticmethod
    def draw_overlay(frame, results):
        """Draw detection overlay on frame"""
        overlay = frame.copy()

        # Draw contours
        if results['red']['contour'] is not None:
            cv2.drawContours(overlay, [results['red']['contour']], -1, (0, 0, 255), 3)
            M = cv2.moments(results['red']['contour'])
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(overlay, (cx, cy), 7, (0, 0, 255), -1)
                cv2.putText(overlay, "RED", (cx - 20, cy - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if results['green']['contour'] is not None:
            cv2.drawContours(overlay, [results['green']['contour']], -1, (0, 255, 0), 3)
            M = cv2.moments(results['green']['contour'])
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(overlay, (cx, cy), 7, (0, 255, 0), -1)
                cv2.putText(overlay, "GREEN", (cx - 30, cy - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return overlay

    def draw_info_panel(self, frame):
        """Draw information panel with state and predictions"""
        h, w = frame.shape[:2]
        panel_height = 300  # Increased height for ML predictions
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)

        y_offset = 25
        line_height = 20  # Slightly smaller for more info

        # Red color info
        red_stats = self.detectors['red'].get_statistics()
        red_pred = self.predictors['red'].get_prediction_report()
        red_advanced = self.advanced_predictors['red']

        cv2.putText(panel, f"RED - State: {red_stats['current_state']}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        y_offset += line_height

        cv2.putText(panel, f"  Current: {red_stats['current_duration']:.2f}s", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height

        cv2.putText(panel, f"  Predicted (avg): {red_pred['predictions']['average_method']['remaining']:.2f}s remaining", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height

        # ML predictions for red
        if red_advanced.is_trained:
            ml_pred = red_advanced.predict_next_duration_ml('ensemble')
            if ml_pred:
                cv2.putText(panel, f"  ML Prediction: {ml_pred:.2f}s total", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                y_offset += line_height

        cv2.putText(panel, f"  Blinks: {red_stats['total_blinks']}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height + 10

        # Green color info
        green_stats = self.detectors['green'].get_statistics()
        green_pred = self.predictors['green'].get_prediction_report()
        green_advanced = self.advanced_predictors['green']

        cv2.putText(panel, f"GREEN - State: {green_stats['current_state']}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_offset += line_height

        cv2.putText(panel, f"  Current: {green_stats['current_duration']:.2f}s", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height

        cv2.putText(panel, f"  Predicted (avg): {green_pred['predictions']['average_method']['remaining']:.2f}s remaining", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height

        # ML predictions for green
        if green_advanced.is_trained:
            ml_pred = green_advanced.predict_next_duration_ml('ensemble')
            if ml_pred:
                cv2.putText(panel, f"  ML Prediction: {ml_pred:.2f}s total", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                y_offset += line_height

        cv2.putText(panel, f"  Blinks: {green_stats['total_blinks']}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height + 10

        # Model status
        cv2.putText(panel, "MODEL STATUS:", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_offset += line_height

        red_trained = "Trained" if red_advanced.is_trained else "Training"
        green_trained = "Trained" if green_advanced.is_trained else "Training"
        cv2.putText(panel, f"  Red: {red_trained} | Green: {green_trained}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += line_height + 10

        # Controls
        cv2.putText(panel, "Controls: Q-Quit | S-Save Data | R-Reset | M-Toggle Masks", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return panel
    
    def save_data(self, filename='color_state_data.json'):
        """Save state history to JSON file"""
        data = {
            'timestamp': datetime.now().isoformat(),
            'red': {
                'statistics': self.detectors['red'].get_statistics(),
                'history': list(self.detectors['red'].state_history),
                'predictions': self.predictors['red'].get_prediction_report()
            },
            'green': {
                'statistics': self.detectors['green'].get_statistics(),
                'history': list(self.detectors['green'].state_history),
                'predictions': self.predictors['green'].get_prediction_report()
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Data saved to {filename}")
    
    def reset(self):
        """Reset all detectors"""
        self.detectors['red'].state_history.clear()
        self.detectors['red'].total_on_time = 0
        self.detectors['red'].total_off_time = 0
        self.detectors['red'].total_blinks = 0

        self.detectors['green'].state_history.clear()
        self.detectors['green'].total_on_time = 0
        self.detectors['green'].total_off_time = 0
        self.detectors['green'].total_blinks = 0

        # Reset advanced predictors
        for predictor in self.advanced_predictors.values():
            predictor.is_trained = False

        print("All data reset")


def main():
    """Main function to run the color detection system"""
    print("Color State Detection and Prediction System")
    print("=" * 50)
    print("Initializing webcam...")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    tracker = MultiColorTracker()
    show_masks = False
    
    print("\nSystem ready!")
    print("\nControls:")
    print("  Q - Quit")
    print("  S - Save data to JSON")
    print("  R - Reset all data")
    print("  M - Toggle color masks display")
    print("\nDetecting red and green colors...")
    print("=" * 50)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break

        # Process frame
        results = tracker.process_frame(frame)

        # Check auto-save
        current_time = time.time()
        if current_time - tracker.last_save_time >= tracker.auto_save_interval:
            tracker.save_data('auto_save_color_data.json')
            print(f"Auto-saved data and models")
            tracker.last_save_time = current_time

        # Draw overlay
        display = tracker.draw_overlay(frame, results)

        # Draw info panel
        info_panel = tracker.draw_info_panel(frame)

        # Combine frame and panel
        combined = np.vstack([display, info_panel])

        # Show masks if enabled
        if show_masks:
            red_mask_color = cv2.cvtColor(results['red']['mask'], cv2.COLOR_GRAY2BGR)
            green_mask_color = cv2.cvtColor(results['green']['mask'], cv2.COLOR_GRAY2BGR)
            masks = np.hstack([red_mask_color, green_mask_color])

            # Resize masks to match width
            h_ratio = combined.shape[0] / masks.shape[0]
            masks_resized = cv2.resize(masks, (combined.shape[1], int(masks.shape[0] * h_ratio)))

            combined = np.hstack([combined, masks_resized])

        cv2.imshow('Color State Detector', combined)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            tracker.save_data()
        elif key == ord('r'):
            tracker.reset()
        elif key == ord('m'):
            show_masks = not show_masks
            print(f"Masks display: {'ON' if show_masks else 'OFF'}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    # Final save
    tracker.save_data('final_color_data.json')

    # Print final statistics
    print("\n" + "=" * 50)
    print("Final Statistics:")
    print("=" * 50)

    red_stats = tracker.detectors['red'].get_statistics()
    green_stats = tracker.detectors['green'].get_statistics()

    print(f"\nRED:")
    print(f"  Total ON time: {red_stats['total_on_time']:.2f}s")
    print(f"  Total OFF time: {red_stats['total_off_time']:.2f}s")
    print(f"  Total blinks: {red_stats['total_blinks']}")
    print(f"  State changes: {red_stats['state_changes']}")
    print(f"  Model trained: {tracker.advanced_predictors['red'].is_trained}")

    print(f"\nGREEN:")
    print(f"  Total ON time: {green_stats['total_on_time']:.2f}s")
    print(f"  Total OFF time: {green_stats['total_off_time']:.2f}s")
    print(f"  Total blinks: {green_stats['total_blinks']}")
    print(f"  State changes: {green_stats['state_changes']}")
    print(f"  Model trained: {tracker.advanced_predictors['green'].is_trained}")


if __name__ == "__main__":
    main()
