#!/usr/bin/env python3
"""
Advanced State Prediction Module
Uses ensemble learning and time series analysis for state duration prediction
"""

import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')


class AdvancedStatePredictor:
    """Advanced prediction using ensemble learning and time series analysis"""
    
    def __init__(self, detector, window_size=10):
        self.detector = detector
        self.window_size = window_size
        
        # ML models
        self.rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
        self.linear_model = LinearRegression()
        
        # Training flags
        self.is_trained = False
        self.min_samples = 20
        
    def extract_features(self, state_history):
        """Extract features from state history"""
        features = []
        targets = []
        
        history_list = list(state_history)
        
        for i in range(self.window_size, len(history_list)):
            # Get previous states and durations
            window = history_list[i-self.window_size:i]
            
            # Feature engineering
            durations = [s['duration'] for s in window]
            states = [1 if s['state'] == 'ON' else (0.5 if s['state'] == 'BLINK' else 0) 
                     for s in window]
            
            feature_vector = [
                np.mean(durations),           # Average duration in window
                np.std(durations),            # Standard deviation
                np.max(durations),            # Max duration
                np.min(durations),            # Min duration
                np.mean(states),              # Average state (numerical)
                durations[-1],                # Most recent duration
                durations[-2] if len(durations) > 1 else 0,  # Second most recent
                len([s for s in window if s['state'] == 'BLINK']),  # Blink count
                np.sum(durations),            # Total time in window
                np.median(durations)          # Median duration
            ]
            
            features.append(feature_vector)
            targets.append(history_list[i]['duration'])
        
        return np.array(features), np.array(targets)
    
    def train_models(self):
        """Train model on historical data"""
        if len(self.detector.state_history) < self.min_samples:
            return False
        
        try:
            X, y = self.extract_features(self.detector.state_history)
            
            if len(X) < 5:  # Need minimum samples
                return False
            
            # Train Random Forest
            self.rf_model.fit(X, y)
            
            # Train Linear Regression
            self.linear_model.fit(X, y)
            
            self.is_trained = True
            return True
            
        except Exception as e:
            print(f"Training error: {e}")
            return False
    
    def predict_next_duration_ml(self, method='random_forest'):
        """Predict next state duration"""
        if not self.is_trained:
            if not self.train_models():
                return None
        
        # Get recent history for feature extraction
        history_list = list(self.detector.state_history)
        
        if len(history_list) < self.window_size:
            return None
        
        # Extract features from most recent window
        window = history_list[-self.window_size:]
        durations = [s['duration'] for s in window]
        states = [1 if s['state'] == 'ON' else (0.5 if s['state'] == 'BLINK' else 0) 
                 for s in window]
        
        feature_vector = np.array([[
            np.mean(durations),
            np.std(durations),
            np.max(durations),
            np.min(durations),
            np.mean(states),
            durations[-1],
            durations[-2] if len(durations) > 1 else 0,
            len([s for s in window if s['state'] == 'BLINK']),
            np.sum(durations),
            np.median(durations)
        ]])
        
        if method == 'random_forest':
            prediction = self.rf_model.predict(feature_vector)[0]
        elif method == 'linear':
            prediction = self.linear_model.predict(feature_vector)[0]
        elif method == 'ensemble':
            rf_pred = self.rf_model.predict(feature_vector)[0]
            lr_pred = self.linear_model.predict(feature_vector)[0]
            prediction = (rf_pred + lr_pred) / 2
        else:
            return None
        
        return max(0, prediction)
    
    def detect_patterns(self):
        """Detect repeating patterns"""
        if len(self.detector.state_history) < 10:
            return None
        
        history_list = list(self.detector.state_history)
        
        # Extract state sequence
        state_sequence = [s['state'] for s in history_list[-50:]]  # Last 50 states
        
        patterns = {}
        
        # Look for repeating patterns of length 2-5
        for pattern_length in range(2, 6):
            for i in range(len(state_sequence) - pattern_length):
                pattern = tuple(state_sequence[i:i+pattern_length])
                
                if pattern in patterns:
                    patterns[pattern] += 1
                else:
                    patterns[pattern] = 1
        
        # Find top 5 patterns
        if patterns:
            sorted_patterns = sorted(patterns.items(), key=lambda x: x[1], reverse=True)
            return sorted_patterns[:5]
        
        return None
    
    def predict_next_state(self):
        """Predict what the next state will be based on patterns"""
        patterns = self.detect_patterns()
        
        if not patterns:
            # Default to alternating behavior
            return "OFF" if self.detector.current_state == "ON" else "ON"
        
        # Get current state sequence
        history_list = list(self.detector.state_history)
        recent_states = [s['state'] for s in history_list[-5:]]
        
        # Try to match with known patterns
        for pattern, count in patterns:
            pattern_list = list(pattern)
            # Check if recent states match beginning of pattern
            if len(recent_states) >= len(pattern_list) - 1:
                if recent_states[-(len(pattern_list)-1):] == pattern_list[:-1]:
                    return pattern_list[-1]
        
        # Default prediction
        return "OFF" if self.detector.current_state == "ON" else "ON"
    
    def get_comprehensive_prediction(self):
        """Get all predictions and confidence metrics"""
        report = {
            'current_state': self.detector.current_state,
            'current_duration': self.detector.get_current_duration(),
            'is_model_trained': self.is_trained,
            'sample_count': len(self.detector.state_history)
        }
        
        # Statistical predictions
        if len(self.detector.state_history) > 0:
            state_durations = [s['duration'] for s in self.detector.state_history 
                             if s['state'] == self.detector.current_state]
            
            if state_durations:
                report['statistical'] = {
                    'mean': np.mean(state_durations),
                    'median': np.median(state_durations),
                    'std': np.std(state_durations),
                    'min': np.min(state_durations),
                    'max': np.max(state_durations),
                    'recent_avg': np.mean(state_durations[-5:]) if len(state_durations) >= 5 else np.mean(state_durations)
                }
        
        # ML predictions
        if self.is_trained or self.train_models():
            try:
                report['ml_predictions'] = {
                    'random_forest': self.predict_next_duration_ml('random_forest'),
                    'linear_regression': self.predict_next_duration_ml('linear'),
                    'ensemble': self.predict_next_duration_ml('ensemble')
                }
                
                # Calculate remaining time
                current_dur = self.detector.get_current_duration()
                report['remaining_time_ml'] = {
                    'random_forest': max(0, report['ml_predictions']['random_forest'] - current_dur),
                    'linear_regression': max(0, report['ml_predictions']['linear_regression'] - current_dur),
                    'ensemble': max(0, report['ml_predictions']['ensemble'] - current_dur)
                }
            except Exception as e:
                report['ml_error'] = str(e)
        
        # Pattern detection
        patterns = self.detect_patterns()
        if patterns:
            report['detected_patterns'] = [
                {'pattern': list(p), 'occurrences': count} 
                for p, count in patterns
            ]
            report['predicted_next_state'] = self.predict_next_state()
        
        return report
    
    def save_model(self, filename='advanced_predictor_model.pkl'):
        """Save trained models to file"""
        if not self.is_trained:
            print("Warning: Model not trained yet. Nothing to save.")
            return False

        try:
            model_data = {
                'rf_model': self.rf_model,
                'linear_model': self.linear_model,
                'window_size': self.window_size,
                'min_samples': self.min_samples,
                'is_trained': self.is_trained
            }

            with open(filename, 'wb') as f:
                pickle.dump(model_data, f)

            print(f"✅ Model saved to {filename}")
            return True

        except Exception as e:
            print(f"Error saving model: {e}")
            return False

    def load_model(self, filename='advanced_predictor_model.pkl'):
        """Load trained models from file"""
        if not os.path.exists(filename):
            print(f"No saved model found at {filename}")
            return False

        try:
            with open(filename, 'rb') as f:
                model_data = pickle.load(f)

            self.rf_model = model_data['rf_model']
            self.linear_model = model_data['linear_model']
            self.window_size = model_data['window_size']
            self.min_samples = model_data['min_samples']
            self.is_trained = model_data['is_trained']

            print(f"✅ Model loaded from {filename}")
            return True

        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def get_confidence_score(self):
        """Calculate confidence score for predictions (0-1)"""
        if len(self.detector.state_history) < 5:
            return 0.0

        # Factors affecting confidence
        sample_size = min(len(self.detector.state_history) / 100, 1.0)  # More samples = more confident

        # Calculate consistency (low variance = more confident)
        state_durations = [s['duration'] for s in self.detector.state_history
                         if s['state'] == self.detector.current_state]

        if len(state_durations) < 2:
            consistency = 0.0
        else:
            mean_dur = np.mean(state_durations)
            std_dur = np.std(state_durations)
            cv = std_dur / mean_dur if mean_dur > 0 else 1.0  # Coefficient of variation
            consistency = max(0, int(1 - cv))  # Lower CV = higher consistency

        # Model training status
        model_factor = 1.0 if self.is_trained else 0.5

        # Combined confidence score
        confidence = (sample_size * 0.4 + consistency * 0.4 + model_factor * 0.2)

        return confidence


class CyclicPatternDetector:
    """Detect cyclic/periodic patterns in state changes"""
    
    def __init__(self, detector):
        self.detector = detector
        
    def detect_periodicity(self):
        """Detect if there's a periodic pattern in state changes"""
        if len(self.detector.state_history) < 10:
            return None
        
        history_list = list(self.detector.state_history)
        
        # Get state change timestamps
        timestamps = [s['end_time'] for s in history_list]
        
        if len(timestamps) < 5:
            return None
        
        # Calculate intervals between state changes
        intervals = np.diff(timestamps)
        
        if len(intervals) < 3:
            return None
        
        # Check for periodicity using autocorrelation-like measure
        mean_interval = np.mean(intervals)
        std_interval = np.std(intervals)
        
        # If intervals are consistent, there might be periodicity
        cv = std_interval / mean_interval if mean_interval > 0 else float('inf')
        
        is_periodic = cv < 0.3  # Coefficient of variation threshold
        
        return {
            'is_periodic': is_periodic,
            'mean_interval': mean_interval,
            'std_interval': std_interval,
            'coefficient_of_variation': cv,
            'confidence': max(0, int(1 - cv)) if is_periodic else 0
        }
    
    def predict_next_change_time(self):
        """Predict when the next state change will occur"""
        periodicity = self.detect_periodicity()
        
        if not periodicity or not periodicity['is_periodic']:
            return None
        
        # Predict based on mean interval
        last_change = self.detector.state_start_time
        predicted_next = last_change + periodicity['mean_interval']
        
        return {
            'predicted_time': predicted_next,
            'mean_interval': periodicity['mean_interval'],
            'confidence': periodicity['confidence']
        }


def create_prediction_visualization_data(detector, predictor):
    """Create data structure for visualization of predictions"""
    
    if len(detector.state_history) < 2:
        return None
    
    history_list = list(detector.state_history)
    
    # Prepare historical data
    historical_data = {
        'timestamps': [],
        'states': [],
        'durations': []
    }
    
    for entry in history_list:
        historical_data['timestamps'].append(entry['timestamp'])
        historical_data['states'].append(entry['state'])
        historical_data['durations'].append(entry['duration'])
    
    # Get predictions
    if predictor.is_trained or predictor.train_models():
        prediction_data = predictor.get_comprehensive_prediction()
    else:
        prediction_data = None
    
    return {
        'historical': historical_data,
        'predictions': prediction_data,
        'confidence': predictor.get_confidence_score()
    }
