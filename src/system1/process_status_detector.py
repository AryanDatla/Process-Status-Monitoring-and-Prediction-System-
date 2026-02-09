#!/usr/bin/env python3
"""
Process Status Color Detector
Detects and tracks process states based on color indicators:
- GREEN: In Process
- YELLOW: Paused/Finished
- RED: Total Stop
"""

import cv2
import numpy as np
from collections import deque
from datetime import datetime
import time
import json


class ProcessStateDetector:
    """Detects and tracks process states from color indicators"""
    
    def __init__(self, color_name, state_label, hsv_lower, hsv_upper, min_area=500):
        self.color_name = color_name
        self.state_label = state_label  # "In Process", "Paused/Finished", "Total Stop"
        self.hsv_lower = np.array(hsv_lower)
        self.hsv_upper = np.array(hsv_upper)
        self.min_area = min_area
        
        # State tracking
        self.is_active = False
        self.state_start_time = time.time()
        self.activation_history = deque(maxlen=1000)
        
        # Statistics
        self.total_active_time = 0
        self.total_inactive_time = 0
        self.activation_count = 0
        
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
        """Update state based on color presence"""
        current_time = time.time()
        duration = current_time - self.state_start_time
        
        # State change detected
        if color_present != self.is_active:
            # Record state change
            self.activation_history.append({
                'active': self.is_active,
                'duration': duration,
                'timestamp': datetime.now().isoformat(),
                'end_time': current_time
            })
            
            # Update statistics
            if self.is_active:
                self.total_active_time += duration
            else:
                self.total_inactive_time += duration
            
            if color_present:
                self.activation_count += 1
            
            # Update current state
            self.is_active = color_present
            self.state_start_time = current_time
    
    def get_current_duration(self):
        """Get duration of current state"""
        return time.time() - self.state_start_time
    
    def get_statistics(self):
        """Get statistics about state history"""
        return {
            'color': self.color_name,
            'state_label': self.state_label,
            'is_active': self.is_active,
            'current_duration': self.get_current_duration(),
            'total_active_time': self.total_active_time,
            'total_inactive_time': self.total_inactive_time,
            'activation_count': self.activation_count,
            'total_events': len(self.activation_history)
        }


class ProcessStatusTracker:
    """Track process status using three colors"""
    
    def __init__(self):
        # Define color ranges in HSV for process states
        self.detectors = {
            'green': ProcessStateDetector(
                'green', 
                'In Process',
                [40, 40, 40],     # Lower HSV
                [80, 255, 255],   # Upper HSV
                min_area=500
            ),
            'yellow': ProcessStateDetector(
                'yellow',
                'Paused/Finished',
                [20, 100, 100],
                [30, 255, 255],
                min_area=500
            ),
            'red_1': ProcessStateDetector(
                'red',
                'Total Stop',
                [0, 120, 70],
                [10, 255, 255],
                min_area=500
            ),
            'red_2': ProcessStateDetector(
                'red',
                'Total Stop',
                [170, 120, 70],
                [180, 255, 255],
                min_area=500
            )
        }
        
        # Current process state
        self.current_process_state = "UNKNOWN"
        self.process_state_start_time = time.time()
        self.process_state_history = deque(maxlen=1000)
        
        # State priorities (for when multiple colors detected)
        self.state_priority = {
            'Total Stop': 3,      # RED - Highest priority
            'Paused/Finished': 2, # YELLOW
            'In Process': 1,      # GREEN
            'UNKNOWN': 0
        }
        
    def process_frame(self, frame):
        """Process frame for all colors"""

        # Detect green
        green_present, green_mask, green_contour, green_area = \
            self.detectors['green'].detect_color(frame)
        self.detectors['green'].update_state(green_present)
        
        # Detect yellow
        yellow_present, yellow_mask, yellow_contour, yellow_area = \
            self.detectors['yellow'].detect_color(frame)
        self.detectors['yellow'].update_state(yellow_present)
        
        # Detect red (two ranges)
        red_present_1, red_mask_1, red_contour_1, red_area_1 = \
            self.detectors['red_1'].detect_color(frame)
        red_present_2, red_mask_2, red_contour_2, red_area_2 = \
            self.detectors['red_2'].detect_color(frame)
        
        red_present = red_present_1 or red_present_2
        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)
        red_contour = red_contour_1 if red_area_1 > red_area_2 else red_contour_2
        
        self.detectors['red_1'].update_state(red_present)
        
        # Determine current process state based on active colors
        new_state = self._determine_process_state(green_present, yellow_present, red_present)
        self._update_process_state(new_state)
        
        results = {
            'green': {
                'present': green_present,
                'mask': green_mask,
                'contour': green_contour,
                'state': 'In Process'
            },
            'yellow': {
                'present': yellow_present,
                'mask': yellow_mask,
                'contour': yellow_contour,
                'state': 'Paused/Finished'
            },
            'red': {
                'present': red_present,
                'mask': red_mask,
                'contour': red_contour,
                'state': 'Total Stop'
            }
        }
        
        return results
    
    @staticmethod
    def _determine_process_state(green_on, yellow_on, red_on):
        """Determine overall process state based on which colors are active"""
        if red_on:
            return "Total Stop"
        elif yellow_on:
            return "Paused/Finished"
        elif green_on:
            return "In Process"
        else:
            return "UNKNOWN"
    
    def _update_process_state(self, new_state):
        """Update the overall process state"""
        current_time = time.time()
        
        if new_state != self.current_process_state:
            duration = current_time - self.process_state_start_time
            
            # Record state change
            self.process_state_history.append({
                'state': self.current_process_state,
                'duration': duration,
                'timestamp': datetime.now().isoformat(),
                'end_time': current_time
            })
            
            self.current_process_state = new_state
            self.process_state_start_time = current_time
    
    def get_process_state_duration(self):
        """Get duration of current process state"""
        return time.time() - self.process_state_start_time
    
    @staticmethod
    def draw_overlay(frame, results):
        """Draw detection overlay on frame"""
        overlay = frame.copy()
        
        # Draw contours for each color
        # find center and add label to it specifying the state of process
        if results['green']['contour'] is not None:
            cv2.drawContours(overlay, [results['green']['contour']], -1, (0, 255, 0), 3)
            M = cv2.moments(results['green']['contour'])
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(overlay, (cx, cy), 7, (0, 255, 0), -1)
                cv2.putText(overlay, "IN PROCESS", (cx - 50, cy - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        if results['yellow']['contour'] is not None:
            cv2.drawContours(overlay, [results['yellow']['contour']], -1, (0, 255, 255), 3)
            M = cv2.moments(results['yellow']['contour'])
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(overlay, (cx, cy), 7, (0, 255, 255), -1)
                cv2.putText(overlay, "PAUSED/FINISHED", (cx - 70, cy - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        if results['red']['contour'] is not None:
            cv2.drawContours(overlay, [results['red']['contour']], -1, (0, 0, 255), 3)
            M = cv2.moments(results['red']['contour'])
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(overlay, (cx, cy), 7, (0, 0, 255), -1)
                cv2.putText(overlay, "TOTAL STOP", (cx - 50, cy - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return overlay
    
    def draw_info_panel(self, frame):
        """Draw information panel with current status"""
        h, w = frame.shape[:2]
        panel_height = 300
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        
        y_offset = 30
        line_height = 30
        
        # Overall process state (large, centered)
        state_text = f"PROCESS STATE: {self.current_process_state}"
        state_duration = self.get_process_state_duration()
        
        # Choose color based on state
        state_colors = {
            'In Process': (0, 255, 0),
            'Paused/Finished': (0, 255, 255),
            'Total Stop': (0, 0, 255),
            'UNKNOWN': (128, 128, 128)
        }
        state_color = state_colors.get(self.current_process_state, (255, 255, 255))
        
        cv2.putText(panel, state_text, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2)
        y_offset += line_height
        
        cv2.putText(panel, f"Duration: {state_duration:.1f}s", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_offset += line_height + 10
        
        # Individual color states
        for color_key, color_name, display_color in [
            ('green', 'GREEN (In Process)', (0, 255, 0)),
            ('yellow', 'YELLOW (Paused/Finished)', (0, 255, 255)),
            ('red_1', 'RED (Total Stop)', (0, 0, 255))
        ]:
            if color_key in self.detectors:
                detector = self.detectors[color_key]
                stats = detector.get_statistics()
                
                status = "ACTIVE" if stats['is_active'] else "Inactive"
                cv2.putText(panel, f"{color_name}: {status}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, display_color, 1)
                y_offset += line_height - 5
                
                if stats['is_active']:
                    cv2.putText(panel,
                                f"  Current: {stats['current_duration']:.1f}s",
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (255, 255, 255),
                                1)
                else:
                    cv2.putText(panel,
                                f"  Last active: {stats['total_active_time']:.1f}s ago",
                               (10, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (150, 150, 150),
                                1)
                y_offset += line_height - 5
        
        # Statistics
        y_offset += 10
        cv2.putText(panel,
                    "STATISTICS:",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (200, 200, 200),
                    1)

        y_offset += line_height - 5
        
        # Calculate time in each state
        state_times = {'In Process': 0, 'Paused/Finished': 0, 'Total Stop': 0, 'UNKNOWN': 0}
        for entry in self.process_state_history:
            if entry['state'] in state_times:
                state_times[entry['state']] += entry['duration']
        
        cv2.putText(panel,
                    f"  In Process: {state_times['In Process']:.1f}s",
                   (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0),
                    1)

        y_offset += line_height - 8
        
        cv2.putText(panel,
                    f"  Paused/Finished: {state_times['Paused/Finished']:.1f}s",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1)

        y_offset += line_height - 8
        
        cv2.putText(panel,
                    f"  Total Stop: {state_times['Total Stop']:.1f}s",
                   (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,(0, 0, 255),
                    1)

        y_offset += line_height
        
        # Controls
        cv2.putText(panel,
                    "Q-Quit | S-Save | R-Reset | M-Masks | C-Calibrate",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (200, 200, 200),
                    1)
        
        return panel
    
    def save_data(self, filename='process_status_data.json'):
        """Save tracking data to JSON file"""
        data = {
            'timestamp': datetime.now().isoformat(),
            'current_state': self.current_process_state,
            'current_duration': self.get_process_state_duration(),
            'process_history': list(self.process_state_history),
            'colors': {}
        }
        
        for key in ['green', 'yellow', 'red_1']:
            if key in self.detectors:
                detector = self.detectors[key]
                data['colors'][detector.color_name] = {
                    'state_label': detector.state_label,
                    'statistics': detector.get_statistics(),
                    'history': list(detector.activation_history)
                }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\nData saved to {filename}")
        return filename
    
    def reset(self):
        """Reset all tracking data"""
        for detector in self.detectors.values():
            detector.activation_history.clear()
            detector.total_active_time = 0
            detector.total_inactive_time = 0
            detector.activation_count = 0
        
        self.process_state_history.clear()
        self.current_process_state = "UNKNOWN"
        self.process_state_start_time = time.time()
        
        print("\nAll data reset")


def main():
    """Main function to run the process status tracker"""
    print("="*70)
    print("PROCESS STATUS COLOR DETECTOR")
    print("="*70)
    print("\nColor States:")
    print("  GREEN   = In Process")
    print("  YELLOW  = Paused/Finished")
    print("  RED    = Total Stop")
    print("="*70)
    print("\nInitializing webcam...")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 700)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 700)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    tracker = ProcessStatusTracker()
    show_masks = False
    
    print("\nSystem ready!")
    print("\nControls:")
    print("  Q - Quit")
    print("  S - Save data to JSON")
    print("  R - Reset all data")
    print("  M - Toggle color masks display")
    print("  C - Calibration mode (shows HSV values)")
    print("\nShow colored objects to the camera...")
    print("="*70 + "\n")
    
    calibration_mode = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Process frame
        results = tracker.process_frame(frame)
        
        # Draw overlay
        display = tracker.draw_overlay(frame, results)
        
        # Draw info panel
        info_panel = tracker.draw_info_panel(frame)
        
        # Combine frame and panel
        combined = np.vstack([display, info_panel])
        
        # Show masks if enabled
        if show_masks:
            # Create color masks view
            green_mask_color = cv2.cvtColor(results['green']['mask'], cv2.COLOR_GRAY2BGR)
            yellow_mask_color = cv2.cvtColor(results['yellow']['mask'], cv2.COLOR_GRAY2BGR)
            red_mask_color = cv2.cvtColor(results['red']['mask'], cv2.COLOR_GRAY2BGR)
            
            masks = np.vstack([green_mask_color, yellow_mask_color, red_mask_color])
            
            # Resize to match height
            h_ratio = combined.shape[0] / masks.shape[0]
            masks_resized = cv2.resize(masks, (int(masks.shape[1] * h_ratio), combined.shape[0]))
            
            combined = np.hstack([combined, masks_resized])
        
        # Calibration mode - show HSV values on click
        if calibration_mode:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            cv2.putText(combined, "CALIBRATION MODE - Click on colors", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow('Process Status Detector', combined)
        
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
        elif key == ord('c'):
            calibration_mode = not calibration_mode
            print(f"Calibration mode: {'ON' if calibration_mode else 'OFF'}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    # Save final data automatically
    filename = tracker.save_data()
    
    # Print final statistics
    print("\n" + "="*70)
    print("SESSION SUMMARY")
    print("="*70)
    
    # Calculate time in each state
    state_times = {'In Process': 0, 'Paused/Finished': 0, 'Total Stop': 0, 'UNKNOWN': 0}
    for entry in tracker.process_state_history:
        if entry['state'] in state_times:
            state_times[entry['state']] += entry['duration']
    
    total_time = sum(state_times.values())
    
    if total_time > 0:
        print(f"\nTotal Session Time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
        print("\nTime Distribution:")
        print(f"  🟢 In Process:      {state_times['In Process']:.1f}s ({state_times['In Process']/total_time*100:.1f}%)")
        print(f"  🟡 Paused/Finished: {state_times['Paused/Finished']:.1f}s ({state_times['Paused/Finished']/total_time*100:.1f}%)")
        print(f"  🔴 Total Stop:      {state_times['Total Stop']:.1f}s ({state_times['Total Stop']/total_time*100:.1f}%)")
        print(f"  ⚪ Unknown:         {state_times['UNKNOWN']:.1f}s ({state_times['UNKNOWN']/total_time*100:.1f}%)")
        
        print(f"\nState Changes: {len(tracker.process_state_history)}")
    
    print(f"\nData saved to: {filename}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
