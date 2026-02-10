#!/usr/bin/env python3
"""
Process Status Predictor
Predicts how long each process state will last based on historical patterns
"""

import numpy as np
import  pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class ProcessStatePredictor:
    """Predict process state durations and transitions"""
    
    def __init__(self, tracker, window_size=10):
        self.tracker = tracker
        self.window_size = window_size
        
        # ML models
        self.rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
        self.linear_model = LinearRegression()
        
        # Training flags
        self.is_trained = False
        self.min_samples = 20
        
    def extract_features(self, history):
        """Extract features from process state history"""
        features = []
        targets = []
        
        history_list = list(history)
        
        if len(history_list) < self.window_size + 1:
            return None, None
        
        # Create state encoding
        state_encoding = {
            'In Process': 1.0,
            'Paused/Finished': 0.5,
            'Total Stop': 0.0,
            'UNKNOWN': -1.0
        }
        
        for i in range(self.window_size, len(history_list)):
            window = history_list[i-self.window_size:i]
            
            # Extract durations and encoded states
            durations = [s['duration'] for s in window]
            states = [state_encoding.get(s['state'], -1.0) for s in window]
            
            # Count state occurrences in window
            state_counts = Counter([s['state'] for s in window])
            
            # Feature engineering
            feature_vector = [
                # Duration statistics
                np.mean(durations),
                np.std(durations),
                np.max(durations),
                np.min(durations),
                np.median(durations),
                
                # Recent durations
                durations[-1],
                durations[-2] if len(durations) > 1 else 0,
                durations[-3] if len(durations) > 2 else 0,
                
                # State statistics
                np.mean(states),
                states[-1],  # Most recent state
                
                # State counts
                state_counts.get('In Process', 0),
                state_counts.get('Paused/Finished', 0),
                state_counts.get('Total Stop', 0),
                
                # Trends
                np.sum(durations),
                len([s for s in window if s['state'] == window[-1]['state']]) / len(window)
            ]
            
            features.append(feature_vector)
            targets.append(history_list[i]['duration'])
        
        return np.array(features), np.array(targets)
    
    def train_models(self):
        """Train models (Linear Regression and Random Forest) on historical data"""
        if len(self.tracker.process_state_history) < self.min_samples:
            return False

        try:
            X, y = self.extract_features(self.tracker.process_state_history)

            if X is None or len(X) < 5:
                return False

            # Train models
            self.rf_model.fit(X, y)
            self.linear_model.fit(X, y)

            self.is_trained = True

            # Save model immediately after successful training
            self.save_model()

            return True

        except Exception as e:
            print(f"Training error: {e}")
            return False

    def save_model(self, filename='process_predictor_model.pkl'):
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

    def load_model(self, filename='process_predictor_model.pkl'):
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
    
    def predict_current_state_duration(self, method='ensemble'):
        """Predict how long the current state will last"""
        if not self.is_trained:
            if not self.train_models():
                return self._fallback_prediction()
        
        history_list = list(self.tracker.process_state_history)
        
        if len(history_list) < self.window_size:
            return self._fallback_prediction()
        
        # Extract features from most recent window
        window = history_list[-self.window_size:]
        
        state_encoding = {
            'In Process': 1.0,
            'Paused/Finished': 0.5,
            'Total Stop': 0.0,
            'UNKNOWN': -1.0
        }
        
        durations = [s['duration'] for s in window]
        states = [state_encoding.get(s['state'], -1.0) for s in window]
        state_counts = Counter([s['state'] for s in window])
        
        feature_vector = np.array([[
            np.mean(durations),
            np.std(durations),
            np.max(durations),
            np.min(durations),
            np.median(durations),
            durations[-1],
            durations[-2] if len(durations) > 1 else 0,
            durations[-3] if len(durations) > 2 else 0,
            np.mean(states),
            states[-1],
            state_counts.get('In Process', 0),
            state_counts.get('Paused/Finished', 0),
            state_counts.get('Total Stop', 0),
            np.sum(durations),
            len([s for s in window if s['state'] == window[-1]['state']]) / len(window)
        ]])
        
        try:
            if method == 'random_forest':
                prediction = self.rf_model.predict(feature_vector)[0]
            elif method == 'linear':
                prediction = self.linear_model.predict(feature_vector)[0]
            elif method == 'ensemble':
                rf_pred = self.rf_model.predict(feature_vector)[0]
                lr_pred = self.linear_model.predict(feature_vector)[0]
                prediction = (rf_pred + lr_pred) / 2
            else:
                return self._fallback_prediction()
            
            return max(0, prediction)
            
        except Exception as _:
            return self._fallback_prediction()
    
    def _fallback_prediction(self):
        """Fallback to simple average when ML not available"""
        current_state = self.tracker.current_process_state
        
        # Get all durations for current state
        durations = [s['duration'] for s in self.tracker.process_state_history 
                    if s['state'] == current_state]
        
        if durations:
            return np.mean(durations)
        
        return 0
    
    def predict_remaining_time(self, method='ensemble'):
        """Predict remaining time in current state"""
        predicted_total = self.predict_current_state_duration(method)
        current_duration = self.tracker.get_process_state_duration()
        remaining = predicted_total - current_duration
        
        return max(0, remaining)
    
    def predict_next_state(self):
        """Predict what state will come next"""
        if len(self.tracker.process_state_history) < 3:
            return "UNKNOWN"
        
        # Analyze transition patterns
        transitions = []
        history_list = list(self.tracker.process_state_history)
        
        for i in range(len(history_list) - 1):
            from_state = history_list[i]['state']
            to_state = history_list[i + 1]['state']
            transitions.append((from_state, to_state))
        
        # Count transitions from current state
        current_state = self.tracker.current_process_state
        next_states = [to_state for from_state, to_state in transitions 
                      if from_state == current_state]
        
        if next_states:
            # Return most common next state
            counter = Counter(next_states)
            return counter.most_common(1)[0][0]
        
        return "UNKNOWN"
    
    def get_transition_probabilities(self):
        """Calculate transition probabilities between states"""
        if len(self.tracker.process_state_history) < 2:
            return {}
        
        transitions = {}
        history_list = list(self.tracker.process_state_history)
        
        # Count all transitions
        for i in range(len(history_list) - 1):
            from_state = history_list[i]['state']
            to_state = history_list[i + 1]['state']
            key = f"{from_state} → {to_state}"
            transitions[key] = transitions.get(key, 0) + 1
        
        # Calculate probabilities
        total = sum(transitions.values())
        probabilities = {k: v/total for k, v in transitions.items()}
        
        return probabilities
    
    def get_state_statistics(self):
        """Get detailed statistics for each state"""
        stats = {}
        
        for state in ['In Process', 'Paused/Finished', 'Total Stop', 'UNKNOWN']:
            state_durations = [s['duration'] for s in self.tracker.process_state_history if s['state'] == state]
            
            if state_durations:
                stats[state] = {
                    'count': len(state_durations),
                    'total_time': sum(state_durations),
                    'mean': np.mean(state_durations),
                    'median': np.median(state_durations),
                    'std': np.std(state_durations),
                    'min': np.min(state_durations),
                    'max': np.max(state_durations)
                }
            else:
                stats[state] = {
                    'count': 0,
                    'total_time': 0,
                    'mean': 0,
                    'median': 0,
                    'std': 0,
                    'min': 0,
                    'max': 0
                }
        
        return stats
    
    def get_comprehensive_report(self):
        """Generate comprehensive prediction report"""
        report = {
            'current_state': self.tracker.current_process_state,
            'current_duration': self.tracker.get_process_state_duration(),
            'is_trained': self.is_trained,
            'sample_count': len(self.tracker.process_state_history)
        }
        
        # Predictions
        if self.is_trained or self.train_models():
            report['predictions'] = {
                'total_duration': {
                    'ensemble': self.predict_current_state_duration('ensemble'),
                    'random_forest': self.predict_current_state_duration('random_forest'),
                    'linear': self.predict_current_state_duration('linear')
                },
                'remaining_time': {
                    'ensemble': self.predict_remaining_time('ensemble'),
                    'random_forest': self.predict_remaining_time('random_forest'),
                    'linear': self.predict_remaining_time('linear')
                }
            }
        else:
            # Fallback predictions
            fallback = self._fallback_prediction()
            current_dur = self.tracker.get_process_state_duration()
            report['predictions'] = {
                'total_duration': {'average': fallback},
                'remaining_time': {'average': max(0, fallback - current_dur)}
            }
        
        # Next state prediction
        report['predicted_next_state'] = self.predict_next_state()
        
        # Statistics
        report['state_statistics'] = self.get_state_statistics()
        
        # Transition probabilities
        report['transition_probabilities'] = self.get_transition_probabilities()
        
        return report
    
    def get_confidence_score(self):
        """Calculate confidence score for predictions"""
        if len(self.tracker.process_state_history) < 5:
            return 0.0
        
        # Sample size factor
        sample_size = min(len(self.tracker.process_state_history) / 50, 1.0)
        
        # Consistency factor (low variance = high confidence)
        current_state = self.tracker.current_process_state
        state_durations = [s['duration'] for s in self.tracker.process_state_history if s['state'] == current_state]
        
        if len(state_durations) < 2:
            consistency = 0.0
        else:
            mean_dur = np.mean(state_durations)
            std_dur = np.std(state_durations)
            cv = std_dur / mean_dur if mean_dur > 0 else 1.0
            consistency = max(0, int(1 - cv))
        
        # Model training factor
        model_factor = 1.0 if self.is_trained else 0.5
        
        # Combined confidence
        confidence = (sample_size * 0.3 + consistency * 0.5 + model_factor * 0.2)
        
        return confidence
    
    def print_report(self):
        """Print a formatted prediction report"""
        report = self.get_comprehensive_report()
        
        print("\n" + "="*70)
        print("PROCESS STATE PREDICTION REPORT")
        print("="*70)
        
        print(f"\nCurrent State: {report['current_state']}")
        print(f"Current Duration: {report['current_duration']:.1f}s")
        print(f"Model Trained: {report['is_trained']}")
        print(f"Confidence: {self.get_confidence_score():.1%}")
        
        if 'predictions' in report:
            print("\nPredictions:")
            if 'ensemble' in report['predictions']['total_duration']:
                print(f"  Total Duration (Ensemble): {report['predictions']['total_duration']['ensemble']:.1f}s")
                print(f"  Remaining Time (Ensemble): {report['predictions']['remaining_time']['ensemble']:.1f}s")
            elif 'average' in report['predictions']['total_duration']:
                print(f"  Total Duration (Average): {report['predictions']['total_duration']['average']:.1f}s")
                print(f"  Remaining Time (Average): {report['predictions']['remaining_time']['average']:.1f}s")
        
        print(f"\nPredicted Next State: {report['predicted_next_state']}")
        
        print("\nState Statistics:")
        for state, stats in report['state_statistics'].items():
            if stats['count'] > 0:
                print(f"\n  {state}:")
                print(f"    Occurrences: {stats['count']}")
                print(f"    Total Time: {stats['total_time']:.1f}s")
                print(f"    Average: {stats['mean']:.1f}s")
                print(f"    Range: {stats['min']:.1f}s - {stats['max']:.1f}s")
        
        if report['transition_probabilities']:
            print("\nTop Transitions:")
            sorted_trans = sorted(report['transition_probabilities'].items(), 
                                key=lambda x: x[1], reverse=True)
            for trans, prob in sorted_trans[:5]:
                print(f"  {trans}: {prob:.1%}")
        
        print("\n" + "="*70 + "\n")