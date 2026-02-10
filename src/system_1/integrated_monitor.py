#!/usr/bin/env python3
"""
Integrated Process Status Monitor with Predictions
Combines real-time detection with ML-based predictions
"""

import cv2
import numpy as np
from src.system_1.process_status_detector import ProcessStatusTracker
from src.system_1.process_predictor import ProcessStatePredictor
import time


class IntegratedProcessMonitor:

    def __init__(self):
        self.tracker = ProcessStatusTracker()
        self.predictor = ProcessStatePredictor(self.tracker)
        
        # Auto-save settings
        self.last_save_time = time.time()
        self.auto_save_interval = 300  # Save every 5 minutes

        # Model file
        self.model_filename = 'process_predictor_model.pkl'

        # Try to load existing model
        if self.predictor.load_model(self.model_filename):
            print("✅ Loaded pre-trained model - predictions available immediately!")
        else:
            print("ℹ️  No pre-trained model found - will train after collecting data")

    def draw_enhanced_info_panel(self, frame):
        """Enhanced info panel with predictions"""
        h, w = frame.shape[:2]
        panel_height = 370
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        
        y_offset = 25
        line_height = 25
        
        # Current state (large display)
        state_text = f"STATE: {self.tracker.current_process_state}"
        state_duration = self.tracker.get_process_state_duration()
        
        state_colors = {
            'In Process': (0, 255, 0),
            'Paused/Finished': (0, 255, 255),
            'Total Stop': (0, 0, 255),
            'UNKNOWN': (128, 128, 128)
        }
        state_color = state_colors.get(self.tracker.current_process_state, (255, 255, 255))
        
        cv2.putText(panel,
                    state_text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    state_color,
                    2)

        y_offset += line_height
        
        cv2.putText(panel,
                    f"Duration: {state_duration:.1f}s",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1)

        y_offset += line_height + 10
        
        # Predictions
        cv2.putText(panel,
                    "PREDICTIONS:",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2)

        y_offset += line_height
        
        if len(self.tracker.process_state_history) >= 5:
            # Get predictions
            try:
                remaining = self.predictor.predict_remaining_time('ensemble')
                next_state = self.predictor.predict_next_state()
                confidence = self.predictor.get_confidence_score()

                #display remaining time
                cv2.putText(panel,
                            f"  Remaining Time: {remaining:.1f}s",
                            (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            1)

                y_offset += line_height - 5

                #display next predicted state
                cv2.putText(panel,
                            f"  Next State: {next_state}",
                            (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            1)

                y_offset += line_height - 5

                #display the confidence level of prediction
                cv2.putText(panel,
                            f"  Confidence: {confidence:.0%}",
                            (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            1)

                y_offset += line_height
                
            except Exception as _:
                cv2.putText(panel,
                            "  Collecting data...",
                            (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (150, 150, 150),
                            1)

                y_offset += line_height
        else:
            #display remaining number of samples needed
            cv2.putText(panel,
                        f"  Need {100 - len(self.tracker.process_state_history)} more samples",
                        (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (150, 150, 150),
                        1)

            y_offset += line_height
        
        y_offset += 10
        
        # Individual color indicators
        cv2.putText(panel,
                    "COLOR INDICATORS:",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (200, 200, 200),
                    1)

        y_offset += line_height - 5
        
        indicators = [
            ('green', 'In Process', (0, 255, 0)),
            ('yellow', 'Paused/Finished', (0, 255, 255)),
            ('red_1', 'Total Stop', (0, 0, 255))
        ]
        
        for key, label, color in indicators:
            if key in self.tracker.detectors:
                detector = self.tracker.detectors[key]
                status = "●" if detector.is_active else "○"
                cv2.putText(panel, f"  {status} {label}", 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                if detector.is_active:
                    cv2.putText(panel, f"{detector.get_current_duration():.1f}s", 
                               (250, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                y_offset += line_height - 5
        
        y_offset += 10
        
        # Statistics
        state_times = {'In Process': 0, 'Paused/Finished': 0, 'Total Stop': 0}
        for entry in self.tracker.process_state_history:
            if entry['state'] in state_times:
                state_times[entry['state']] += entry['duration']
        
        total_time = sum(state_times.values())
        
        cv2.putText(panel, "SESSION STATISTICS:", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        y_offset += line_height - 5
        
        if total_time > 0:
            for state_name, state_time in state_times.items():
                percentage = (state_time / total_time * 100)
                color = state_colors.get(state_name, (255, 255, 255))
                cv2.putText(panel, f"  {state_name}: {state_time:.0f}s ({percentage:.0f}%)", 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                y_offset += line_height - 8
        
        y_offset += 5
        cv2.putText(panel, f"  Total: {total_time:.0f}s | Changes: {len(self.tracker.process_state_history)}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        y_offset += line_height
        
        # Controls
        cv2.putText(panel, "Q-Quit | S-Save | R-Reset | M-Masks | P-Prediction Report", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        
        return panel
    
    def check_auto_save(self):
        """Auto-save data at intervals"""
        current_time = time.time()
        if current_time - self.last_save_time >= self.auto_save_interval:
            filename = self.tracker.save_data('auto_save_process_data.json')
            print(f"Auto-saved to {filename}")
            self.last_save_time = current_time

            if self.predictor.is_trained:
                self.predictor.save_model(self.model_filename)
                print("✅ Model auto-saved!")

            self.last_save_time = current_time
    
    def run(self):
        """Main run loop"""
        print("="*70)
        print("INTEGRATED PROCESS STATUS MONITOR")
        print("="*70)
        print("\nProcess States:")
        print("  🟢 GREEN   = In Process")
        print("  🟡 YELLOW  = Paused/Finished")
        print("  🔴 RED     = Total Stop")
        print("\nFeatures:")
        print("  ✓ Real-time color detection")
        print("  ✓ ML-based duration predictions")
        print("  ✓ Next state forecasting")
        print("  ✓ Confidence scoring")
        print("  ✓ Auto-save every 5 minutes")
        print("="*70)
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("\nError: Could not open webcam")
            print("Tip: Check camera permissions or try a different camera index")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 700)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 700)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        show_masks = False
        
        print("\nSystem ready! Show colored objects to camera...")
        print("="*70 + "\n")
        
        while True:
            ret, frame = cap.read()
            frame_flipped = cv2.flip(frame, 1)
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Process frame
            results = self.tracker.process_frame(frame_flipped)
            
            # Draw overlay
            display = self.tracker.draw_overlay(frame_flipped, results)
            
            # Draw enhanced info panel
            info_panel = self.draw_enhanced_info_panel(frame_flipped)
            
            # Combine
            combined = np.vstack([display, info_panel])
            
            # Show masks if enabled
            if show_masks:
                green_mask = cv2.cvtColor(results['green']['mask'], cv2.COLOR_GRAY2BGR)
                yellow_mask = cv2.cvtColor(results['yellow']['mask'], cv2.COLOR_GRAY2BGR)
                red_mask = cv2.cvtColor(results['red']['mask'], cv2.COLOR_GRAY2BGR)
                
                masks = np.vstack([green_mask, yellow_mask, red_mask])
                h_ratio = combined.shape[0] / masks.shape[0]
                masks_resized = cv2.resize(masks, (int(masks.shape[1] * h_ratio), combined.shape[0]))
                
                combined = np.hstack([combined, masks_resized])
            
            cv2.imshow('Process Monitor', combined)
            
            # Check auto-save
            self.check_auto_save()
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.tracker.save_data()
            elif key == ord('r'):
                self.tracker.reset()
                self.predictor = ProcessStatePredictor(self.tracker)
            elif key == ord('m'):
                show_masks = not show_masks
                print(f"Masks: {'ON' if show_masks else 'OFF'}")
            elif key == ord('p'):
                self.predictor.print_report()
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final save and report
        self.tracker.save_data('final_process_data.json')

        if self.predictor.is_trained:
            self.predictor.save_model(self.model_filename)
            print("✅ Model saved for next session!")

        self.predictor.print_report()


if __name__ == "__main__":
    monitor = IntegratedProcessMonitor()
    monitor.run()