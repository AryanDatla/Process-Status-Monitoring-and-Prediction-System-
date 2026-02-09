#!/usr/bin/env python3
"""
Data Analysis and Visualization Tool
Analyzes saved color state data and generates insights
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import pandas as pd
from collections import Counter
from typing import Dict, List, Any, Optional, Tuple


def load_data(filename: str = 'color_state_data.json') -> Optional[Dict[str, Any]]:
    """Load saved state data from JSON file"""
    try:
        with open(filename, 'r') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        print(f"Error: {filename} not found")
        return None
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON in {filename}")
        return None


def analyze_color_data(color_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Analyze data for a specific color"""
    history = color_data['history']
    
    if not history:
        return None
    
    # Convert to DataFrame for easier analysis
    df = pd.DataFrame(history)
    
    analysis: Dict[str, Any] = {
        'total_states': len(df),
        'state_distribution': df['state'].value_counts().to_dict(),
        'duration_stats': {}
    }
    
    # Analyze durations by state
    for state in df['state'].unique():
        state_df = df[df['state'] == state]
        durations = state_df['duration']
        
        analysis['duration_stats'][str(state)] = {
            'count': int(len(state_df)),
            'mean': float(durations.mean()),
            'median': float(durations.median()),
            'std': float(durations.std()),
            'min': float(np.min(durations)),
            'max': float(np.max(durations)),
            'total_time': float(durations.sum())
        }
    
    # Detect patterns
    if len(df) >= 4:
        sequences: List[Tuple[Any, ...]] = []
        for i in range(len(df) - 3):
            seq = tuple(df.iloc[i:i+4]['state'].values)
            sequences.append(seq)
        
        pattern_counts: Counter = Counter(sequences)
        # Convert Counter to list of tuples for common_patterns
        analysis['common_patterns'] = list(pattern_counts.most_common(5))
    
    # Calculate state transition probabilities
    transitions: Dict[str, int] = {}
    for i in range(len(df) - 1):
        current = str(df.iloc[i]['state'])
        next_state = str(df.iloc[i + 1]['state'])
        key = f"{current} -> {next_state}"
        
        if key in transitions:
            transitions[key] += 1
        else:
            transitions[key] = 1
    
    analysis['transitions'] = transitions
    
    return analysis


def plot_state_timeline(color_data: Dict[str, Any], color_name: str) -> None:
    """Plot timeline of states"""
    history = color_data['history']
    
    if not history:
        print(f"No data to plot for {color_name}")
        return
    
    # Prepare data
    timestamps = [datetime.fromisoformat(h['timestamp']) for h in history]
    states = [h['state'] for h in history]
    durations = [h['duration'] for h in history]
    
    # Convert states to numerical values for plotting
    state_map = {'OFF': 0, 'BLINK': 0.5, 'ON': 1}
    state_values = [state_map.get(s, 0) for s in states]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    # Plot 1: State timeline
    colors_map = {'OFF': 'red', 'BLINK': 'yellow', 'ON': 'green'}
    for i in range(len(timestamps)):
        color = colors_map.get(states[i], 'gray')
        ax1.bar(i, state_values[i], color=color, alpha=0.7)
    
    ax1.set_xlabel('State Change Index')
    ax1.set_ylabel('State')
    ax1.set_title(f'{color_name.upper()} - State Timeline')
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_yticklabels(['OFF', 'BLINK', 'ON'])
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Duration distribution
    ax2.plot(durations, marker='o', linestyle='-', markersize=4)
    ax2.set_xlabel('State Change Index')
    ax2.set_ylabel('Duration (seconds)')
    ax2.set_title(f'{color_name.upper()} - State Durations')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{color_name}_timeline.png', dpi=150)
    print(f"Timeline plot saved as {color_name}_timeline.png")
    plt.close()


def plot_duration_histograms(color_data: Dict[str, Any], color_name: str) -> None:
    """Plot histograms of state durations"""
    history = color_data['history']
    
    if not history:
        return
    
    df = pd.DataFrame(history)
    states = df['state'].unique()
    
    fig, axes = plt.subplots(1, len(states), figsize=(5*len(states), 4))
    
    if len(states) == 1:
        axes = [axes]
    
    for i, state in enumerate(states):
        state_data = df[df['state'] == state]['duration']
        
        axes[i].hist(state_data, bins=20, edgecolor='black', alpha=0.7)
        axes[i].set_xlabel('Duration (seconds)')
        axes[i].set_ylabel('Frequency')
        axes[i].set_title(f'{state} State Durations')
        axes[i].grid(True, alpha=0.3)
        
        # Add statistics text
        mean = state_data.mean()
        median = state_data.median()
        axes[i].axvline(mean, color='red', linestyle='--', label=f'Mean: {mean:.2f}s')
        axes[i].axvline(median, color='green', linestyle='--', label=f'Median: {median:.2f}s')
        axes[i].legend()
    
    plt.tight_layout()
    plt.savefig(f'{color_name}_durations.png', dpi=150)
    print(f"Duration histogram saved as {color_name}_durations.png")
    plt.close()


def plot_state_distribution(color_data: Dict[str, Any], color_name: str) -> None:
    """Plot pie chart of state distribution"""
    stats = color_data['statistics']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Count distribution
    state_counts = {}
    for entry in color_data['history']:
        state = entry['state']
        state_counts[state] = state_counts.get(state, 0) + 1
    
    if state_counts:
        ax1.pie(state_counts.values(), labels=state_counts.keys(), autopct='%1.1f%%',
                startangle=90, colors=['lightcoral', 'yellow', 'lightgreen'])
        ax1.set_title(f'{color_name.upper()} - State Occurrence Distribution')
    
    # Plot 2: Time distribution
    time_dist = {
        'ON Time': stats['total_on_time'],
        'OFF Time': stats['total_off_time']
    }
    
    ax2.pie(time_dist.values(), labels=time_dist.keys(), autopct='%1.1f%%',
            startangle=90, colors=['lightgreen', 'lightcoral'])
    ax2.set_title(f'{color_name.upper()} - Time Distribution')
    
    plt.tight_layout()
    plt.savefig(f'{color_name}_distribution.png', dpi=150)
    print(f"Distribution plot saved as {color_name}_distribution.png")
    plt.close()


def plot_transition_matrix(analysis: Dict[str, Any], color_name: str) -> None:
    """Plot state transition matrix"""
    if 'transitions' not in analysis or not analysis['transitions']:
        return
    
    # Create transition matrix
    states = ['OFF', 'BLINK', 'ON']
    matrix = np.zeros((len(states), len(states)))
    
    for transition, count in analysis['transitions'].items():
        from_state, to_state = transition.split(' -> ')
        if from_state in states and to_state in states:
            i = states.index(from_state)
            j = states.index(to_state)
            matrix[i][j] = count
    
    # Normalize to probabilities
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # Avoid division by zero
    matrix_norm = matrix / row_sums
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(matrix_norm, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    
    # Set ticks
    ax.set_xticks(np.arange(len(states)))
    ax.set_yticks(np.arange(len(states)))
    ax.set_xticklabels(states)
    ax.set_yticklabels(states)
    
    # Add text annotations
    for i in range(len(states)):
        for j in range(len(states)):
            ax.text(j, i, f'{matrix_norm[i, j]:.2f}',
                   ha="center", va="center", color="black")
    
    ax.set_title(f'{color_name.upper()} - State Transition Probabilities')
    ax.set_xlabel('To State')
    ax.set_ylabel('From State')
    
    plt.colorbar(im, ax=ax, label='Probability')
    plt.tight_layout()
    plt.savefig(f'{color_name}_transitions.png', dpi=150)
    print(f"Transition matrix saved as {color_name}_transitions.png")
    plt.close()


def generate_report(data: Dict[str, Any]) -> None:
    """Generate comprehensive text report"""
    print("\n" + "="*70)
    print("COLOR STATE DETECTION - ANALYSIS REPORT")
    print("="*70)
    print(f"\nReport Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Data Collected: {data['timestamp']}")
    
    for color in ['red', 'green']:
        if color not in data:
            continue
        
        print(f"\n{'='*70}")
        print(f"{color.upper()} COLOR ANALYSIS")
        print(f"{'='*70}")
        
        stats = data[color]['statistics']
        analysis = analyze_color_data(data[color])
        
        # Basic statistics
        print(f"\nBasic Statistics:")
        print(f"  Current State: {stats['current_state']}")
        print(f"  Current Duration: {stats['current_duration']:.2f}s")
        print(f"  Total ON Time: {stats['total_on_time']:.2f}s")
        print(f"  Total OFF Time: {stats['total_off_time']:.2f}s")
        print(f"  Total Blinks: {stats['total_blinks']}")
        print(f"  State Changes: {stats['state_changes']}")
        
        if analysis:
            # State distribution
            print(f"\nState Distribution:")
            for state, count in analysis['state_distribution'].items():
                percentage = (count / analysis['total_states']) * 100
                print(f"  {state}: {count} ({percentage:.1f}%)")
            
            # Duration statistics
            print(f"\nDuration Statistics by State:")
            for state, dur_stats in analysis['duration_stats'].items():
                print(f"\n  {state}:")
                print(f"    Count: {dur_stats['count']}")
                print(f"    Mean: {dur_stats['mean']:.2f}s")
                print(f"    Median: {dur_stats['median']:.2f}s")
                print(f"    Std Dev: {dur_stats['std']:.2f}s")
                print(f"    Min: {dur_stats['min']:.2f}s")
                print(f"    Max: {dur_stats['max']:.2f}s")
                print(f"    Total Time: {dur_stats['total_time']:.2f}s")
            
            # Common patterns
            if 'common_patterns' in analysis and analysis['common_patterns']:
                print(f"\nMost Common 4-State Patterns:")
                for i, pattern_tuple in enumerate(analysis['common_patterns'][:5], 1):
                    pattern, count = pattern_tuple
                    pattern_str = ' -> '.join(pattern)
                    print(f"  {i}. {pattern_str}: {count} occurrences")
            
            # Transitions
            if analysis['transitions']:
                print(f"\nState Transitions:")
                total_transitions = sum(analysis['transitions'].values())
                for transition, count in sorted(analysis['transitions'].items(), 
                                               key=lambda x: x[1], reverse=True):
                    percentage = (count / total_transitions) * 100
                    print(f"  {transition}: {count} ({percentage:.1f}%)")
        
        # Predictions
        if 'predictions' in data[color]:
            pred = data[color]['predictions']
            print(f"\nPredictions:")
            
            if 'average_durations' in pred:
                print(f"  Average Durations:")
                for state, dur in pred['average_durations'].items():
                    print(f"    {state}: {dur:.2f}s")
            
            if 'predictions' in pred:
                print(f"\n  Prediction Methods:")
                for method, values in pred['predictions'].items():
                    print(f"    {method.replace('_', ' ').title()}:")
                    print(f"      Total Predicted: {values['total_predicted']:.2f}s")
                    print(f"      Remaining: {values['remaining']:.2f}s")
    
    print(f"\n{'='*70}\n")


def main() -> None:
    """Main analysis function"""
    import sys
    
    filename = 'color_state_data.json' if len(sys.argv) < 2 else sys.argv[1]
    
    print(f"Loading data from {filename}...")
    data = load_data(filename)
    
    if not data:
        return
    
    print("Analyzing data...")
    
    # Generate text report
    generate_report(data)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    for color in ['red', 'green']:
        if color in data and data[color]['history']:
            print(f"\nProcessing {color} color...")
            
            analysis = analyze_color_data(data[color])
            
            plot_state_timeline(data[color], color)
            plot_duration_histograms(data[color], color)
            plot_state_distribution(data[color], color)
            
            if analysis:
                plot_transition_matrix(analysis, color)
    
    print("\n" + "="*70)
    print("Analysis complete! Check the generated PNG files for visualizations.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
