#!/usr/bin/env python3
"""
Quick Start Test Script
Tests the prediction system with simulated data (no webcam required)
"""

import time
import random
import json
from src.system_2.color_state_detector import ColorStateDetector
from src.system_2.advanced_predictor import AdvancedStatePredictor, CyclicPatternDetector


def simulate_led_pattern(detector, pattern_type='random'):
    """Simulate LED state changes for testing"""
    
    print(f"Simulating {pattern_type} pattern...\n")
    
    if pattern_type == 'random':
        # Random state changes with varying durations
        for i in range(50):
            is_on = random.choice([True, False])
            duration = random.uniform(0.5, 5.0)
            
            detector.update_state(is_on)
            time.sleep(0.01)  # Small delay to simulate time passing
            detector.state_start_time = time.time() - duration  # Simulate duration
            
    elif pattern_type == 'periodic':
        # Regular periodic pattern: 2s ON, 1s OFF
        for i in range(30):
            # ON state
            detector.update_state(True)
            detector.state_start_time = time.time() - 2.0
            
            # OFF state
            detector.update_state(False)
            detector.state_start_time = time.time() - 1.0
            
    elif pattern_type == 'blink':
        # Blinking pattern: short ON/OFF cycles
        for i in range(40):
            detector.update_state(True)
            detector.state_start_time = time.time() - 0.3
            
            detector.update_state(False)
            detector.state_start_time = time.time() - 0.3
            
    elif pattern_type == 'increasing':
        # Increasing duration trend
        for i in range(20):
            is_on = i % 2 == 0
            duration = 1.0 + (i * 0.2)  # Durations increase
            
            detector.update_state(is_on)
            detector.state_start_time = time.time() - duration
    
    # Final update
    detector.update_state(random.choice([True, False]))


def test_basic_prediction():
    """Test basic statistical prediction methods"""
    print("="*70)
    print("TEST 1: Basic Statistical Predictions")
    print("="*70 + "\n")
    
    detector = ColorStateDetector('test_red', [0, 120, 70], [10, 255, 255])
    
    # Simulate data
    simulate_led_pattern(detector, 'random')
    
    # Get statistics
    stats = detector.get_statistics()
    print("Statistics:")
    print(f"  Total ON time: {stats['total_on_time']:.2f}s")
    print(f"  Total OFF time: {stats['total_off_time']:.2f}s")
    print(f"  Total blinks: {stats['total_blinks']}")
    print(f"  State changes: {stats['state_changes']}")
    print(f"  Current state: {stats['current_state']}")
    
    # Calculate averages manually
    on_durations = [s['duration'] for s in detector.state_history if s['state'] == 'ON']
    off_durations = [s['duration'] for s in detector.state_history if s['state'] == 'OFF']
    
    if on_durations:
        print(f"\n  Average ON duration: {sum(on_durations)/len(on_durations):.2f}s")
    if off_durations:
        print(f"  Average OFF duration: {sum(off_durations)/len(off_durations):.2f}s")
    
    print("\n" + "="*70 + "\n")


def test_advanced_prediction():
    """Test advanced ML-based predictions"""
    print("="*70)
    print("TEST 2: Advanced ML Predictions")
    print("="*70 + "\n")
    
    detector = ColorStateDetector('test_green', [40, 40, 40], [80, 255, 255])
    predictor = AdvancedStatePredictor(detector)
    
    # Simulate periodic pattern (easier to predict)
    simulate_led_pattern(detector, 'periodic')
    
    # Get comprehensive predictions
    report = predictor.get_comprehensive_prediction()
    
    print("Prediction Report:")
    print(f"  Current State: {report['current_state']}")
    print(f"  Current Duration: {report['current_duration']:.2f}s")
    print(f"  Model Trained: {report['is_model_trained']}")
    print(f"  Sample Count: {report['sample_count']}")
    
    if 'statistical' in report:
        print("\n  Statistical Analysis:")
        for key, value in report['statistical'].items():
            print(f"    {key}: {value:.2f}s")
    
    if 'ml_predictions' in report:
        print("\n  ML Predictions:")
        for method, prediction in report['ml_predictions'].items():
            print(f"    {method}: {prediction:.2f}s")
    
    if 'detected_patterns' in report:
        print("\n  Detected Patterns:")
        for i, pattern in enumerate(report['detected_patterns'][:3], 1):
            pattern_str = ' → '.join(pattern['pattern'])
            print(f"    {i}. {pattern_str} (occurred {pattern['occurrences']} times)")
    
    # Confidence score
    confidence = predictor.get_confidence_score()
    print(f"\n  Prediction Confidence: {confidence:.2%}")
    
    print("\n" + "="*70 + "\n")


def test_pattern_detection():
    """Test pattern detection capabilities"""
    print("="*70)
    print("TEST 3: Pattern Detection")
    print("="*70 + "\n")
    
    detector = ColorStateDetector('test_blue', [100, 150, 0], [140, 255, 255])
    predictor = AdvancedStatePredictor(detector)
    cyclic_detector = CyclicPatternDetector(detector)
    
    # Simulate blink pattern
    simulate_led_pattern(detector, 'blink')
    
    # Detect patterns
    patterns = predictor.detect_patterns()
    
    if patterns:
        print("Top 5 Repeating Patterns:")
        for i, (pattern, count) in enumerate(patterns, 1):
            pattern_str = ' → '.join(pattern)
            print(f"  {i}. {pattern_str}")
            print(f"     Occurrences: {count}")
    
    # Detect periodicity
    periodicity = cyclic_detector.detect_periodicity()
    
    if periodicity:
        print("\nPeriodicity Analysis:")
        print(f"  Is Periodic: {periodicity['is_periodic']}")
        print(f"  Mean Interval: {periodicity['mean_interval']:.2f}s")
        print(f"  Std Deviation: {periodicity['std_interval']:.2f}s")
        print(f"  Coefficient of Variation: {periodicity['coefficient_of_variation']:.2f}")
        print(f"  Confidence: {periodicity['confidence']:.2%}")
    
    # Predict next state
    next_state = predictor.predict_next_state()
    print(f"\n  Predicted Next State: {next_state}")
    
    print("\n" + "="*70 + "\n")


def test_trend_analysis():
    """Test trend detection in durations"""
    print("="*70)
    print("TEST 4: Trend Analysis")
    print("="*70 + "\n")
    
    detector = ColorStateDetector('test_yellow', [20, 100, 100], [30, 255, 255])
    predictor = AdvancedStatePredictor(detector)
    
    # Simulate increasing duration pattern
    simulate_led_pattern(detector, 'increasing')
    
    # Get predictions with different methods
    avg_pred = predictor.predict_next_duration_ml('ensemble') if predictor.train_models() else None
    
    print("Trend Detection:")
    
    # Analyze ON states
    on_durations = [s['duration'] for s in detector.state_history if s['state'] == 'ON']
    if len(on_durations) >= 2:
        print(f"  ON State Durations: {len(on_durations)} samples")
        print(f"    First duration: {on_durations[0]:.2f}s")
        print(f"    Last duration: {on_durations[-1]:.2f}s")
        print(f"    Change: {((on_durations[-1] - on_durations[0]) / on_durations[0] * 100):.1f}%")
    
    # Analyze OFF states
    off_durations = [s['duration'] for s in detector.state_history if s['state'] == 'OFF']
    if len(off_durations) >= 2:
        print(f"\n  OFF State Durations: {len(off_durations)} samples")
        print(f"    First duration: {off_durations[0]:.2f}s")
        print(f"    Last duration: {off_durations[-1]:.2f}s")
        print(f"    Change: {((off_durations[-1] - off_durations[0]) / off_durations[0] * 100):.1f}%")
    
    if avg_pred:
        print(f"\n  ML Ensemble Prediction: {avg_pred:.2f}s")
    
    print("\n" + "="*70 + "\n")


def test_data_export():
    """Test data export functionality"""
    print("="*70)
    print("TEST 5: Data Export")
    print("="*70 + "\n")
    
    detector = ColorStateDetector('test_export', [0, 120, 70], [10, 255, 255])
    
    # Simulate data
    simulate_led_pattern(detector, 'random')
    
    # Create export data structure
    export_data = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'statistics': detector.get_statistics(),
        'history': list(detector.state_history)
    }
    
    # Save to file
    filename = 'test_export.json'
    with open(filename, 'w') as f:
        json.dump(export_data, f, indent=2)
    
    print(f"Data exported to: {filename}")
    print(f"  Total records: {len(export_data['history'])}")
    print(f"  File size: {len(json.dumps(export_data))} bytes")
    
    # Read it back
    with open(filename, 'r') as f:
        loaded_data = json.load(f)
    
    print(f"  Successfully loaded: {len(loaded_data['history'])} records")
    
    print("\n" + "="*70 + "\n")


def run_all_tests():
    """Run all test cases"""
    print("\n" + "="*70)
    print("COLOR STATE DETECTION - TEST SUITE")
    print("="*70 + "\n")
    
    tests = [
        ("Basic Statistical Predictions", test_basic_prediction),
        ("Advanced ML Predictions", test_advanced_prediction),
        ("Pattern Detection", test_pattern_detection),
        ("Trend Analysis", test_trend_analysis),
        ("Data Export", test_data_export)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            print(f"Running: {test_name}...")
            test_func()
            results.append((test_name, "PASSED"))
        except Exception as e:
            print(f"ERROR in {test_name}: {e}\n")
            results.append((test_name, "FAILED"))
    
    # Summary
    print("="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for test_name, status in results:
        status_icon = "✓" if status == "PASSED" else "✗"
        print(f"  {status_icon} {test_name}: {status}")
    
    passed = sum(1 for _, status in results if status == "PASSED")
    total = len(results)
    
    print(f"\nTotal: {passed}/{total} tests passed ({passed/total*100:.0f}%)")
    print("="*70 + "\n")


if __name__ == "__main__":
    run_all_tests()
