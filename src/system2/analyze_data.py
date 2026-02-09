#!/usr/bin/env python3
"""
Process Status Data Analyzer
Analyzes saved process status data_generated and generates insights
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import pandas as pd
from collections import Counter
from typing import Dict, List, Any, Optional
import sys
import os


def load_data(filename: str = 'process_status_data.json') -> Optional[Dict[str, Any]]:
    """Load saved state data_generated from JSON file"""
    try:
        with open(filename, 'r') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        print(f"❌ Error: {filename} not found")
        print(f"\nMake sure you've run the monitor and saved data_generated (press S key)")
        return None
    except json.JSONDecodeError:
        print(f"❌ Error: Invalid JSON in {filename}")
        return None


def analyze_process_history(process_history: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Analyze process state history"""
    if not process_history:
        return None
    
    df = pd.DataFrame(process_history)
    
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
            'mean': float(np.mean(durations)),
            'median': float(np.median(durations)),
            'std': float(np.std(durations)),
            'min': float(np.min(durations)),
            'max': float(np.max(durations)),
            'total_time': float(np.sum(durations))
        }
    
    # Detect patterns
    if len(df) >= 4:
        sequences: List[tuple] = []
        for i in range(len(df) - 3):
            seq = tuple(df.iloc[i:i+4]['state'].values)
            sequences.append(seq)
        
        pattern_counts: Counter = Counter(sequences)
        analysis['common_patterns'] = list(pattern_counts.most_common(5))
    
    # Calculate state transitions
    transitions: Dict[str, int] = {}
    for i in range(len(df) - 1):
        current = str(df.iloc[i]['state'])
        next_state = str(df.iloc[i + 1]['state'])
        key = f"{current} → {next_state}"
        
        transitions[key] = transitions.get(key, 0) + 1
    
    analysis['transitions'] = transitions
    
    return analysis


def plot_process_timeline(process_history: List[Dict[str, Any]], filename_prefix: str = 'process') -> None:
    """Plot timeline of process states"""
    if not process_history:
        print("No data_generated to plot")
        return
    
    timestamps = [datetime.fromisoformat(h['timestamp']) for h in process_history]
    states = [h['state'] for h in process_history]
    durations = [h['duration'] for h in process_history]
    
    # Convert states to numerical values
    state_map = {
        'In Process': 1.0,
        'Paused/Finished': 0.5,
        'Total Stop': 0.0,
        'UNKNOWN': -0.5
    }
    state_values = [state_map.get(s, -0.5) for s in states]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    # Plot 1: State timeline
    colors_map = {
        'In Process': 'green',
        'Paused/Finished': 'yellow',
        'Total Stop': 'red',
        'UNKNOWN': 'gray'
    }
    
    for i in range(len(timestamps)):
        color = colors_map.get(states[i], 'gray')
        ax1.bar(i, state_values[i], color=color, alpha=0.7, edgecolor='black')
    
    ax1.set_xlabel('State Change Index', fontsize=12)
    ax1.set_ylabel('Process State', fontsize=12)
    ax1.set_title('Process State Timeline', fontsize=14, fontweight='bold')
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_yticklabels(['Total Stop', 'Paused/Finished', 'In Process'])
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Duration distribution
    ax2.plot(durations, marker='o', linestyle='-', markersize=4, color='blue', alpha=0.6)
    ax2.set_xlabel('State Change Index', fontsize=12)
    ax2.set_ylabel('Duration (seconds)', fontsize=12)
    ax2.set_title('State Durations Over Time', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = f'{filename_prefix}_timeline.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Timeline plot saved as {output_file}")
    plt.close()


def plot_duration_histograms(process_history: List[Dict[str, Any]], filename_prefix: str = 'process') -> None:
    """Plot histograms of state durations"""
    if not process_history:
        return
    
    df = pd.DataFrame(process_history)
    states = df['state'].unique()
    
    n_states = len(states)
    fig, axes = plt.subplots(1, n_states, figsize=(5*n_states, 4))
    
    if n_states == 1:
        axes = [axes]
    
    colors = {
        'In Process': 'green',
        'Paused/Finished': 'yellow',
        'Total Stop': 'red',
        'UNKNOWN': 'gray'
    }
    
    for i, state in enumerate(states):
        state_data = df[df['state'] == state]['duration']
        
        color = colors.get(state, 'blue')
        axes[i].hist(state_data, bins=min(20, len(state_data)), 
                    edgecolor='black', alpha=0.7, color=color)
        axes[i].set_xlabel('Duration (seconds)', fontsize=11)
        axes[i].set_ylabel('Frequency', fontsize=11)
        axes[i].set_title(f'{state}\nDurations', fontsize=12, fontweight='bold')
        axes[i].grid(True, alpha=0.3, axis='y')
        
        # Add statistics
        mean = float(np.mean(state_data))
        median = float(np.median(state_data))
        axes[i].axvline(mean, color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {mean:.1f}s')
        axes[i].axvline(median, color='blue', linestyle='--', linewidth=2, 
                       label=f'Median: {median:.1f}s')
        axes[i].legend(fontsize=9)
    
    plt.tight_layout()
    output_file = f'{filename_prefix}_durations.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Duration histogram saved as {output_file}")
    plt.close()


def plot_state_distribution(data: Dict[str, Any], filename_prefix: str = 'process') -> None:
    """Plot pie charts of state distribution"""
    process_history = data.get('process_history', [])
    
    if not process_history:
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Count distribution
    state_counts: Dict[str, int] = {}
    for entry in process_history:
        state = entry['state']
        state_counts[state] = state_counts.get(state, 0) + 1
    
    colors_list = []
    for state in state_counts.keys():
        if 'Process' in state:
            colors_list.append('lightgreen')
        elif 'Paused' in state or 'Finished' in state:
            colors_list.append('lightyellow')
        elif 'Stop' in state:
            colors_list.append('lightcoral')
        else:
            colors_list.append('lightgray')
    
    if state_counts:
        ax1.pie(state_counts.values(), labels=state_counts.keys(), autopct='%1.1f%%',
                startangle=90, colors=colors_list, textprops={'fontsize': 10})
        ax1.set_title('State Occurrence Distribution', fontsize=12, fontweight='bold')
    
    # Plot 2: Time distribution
    time_dist: Dict[str, float] = {}
    for entry in process_history:
        state = entry['state']
        time_dist[state] = time_dist.get(state, 0) + entry['duration']
    
    if time_dist:
        ax2.pie(time_dist.values(), labels=time_dist.keys(), autopct='%1.1f%%',
                startangle=90, colors=colors_list, textprops={'fontsize': 10})
        ax2.set_title('Time Distribution by State', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    output_file = f'{filename_prefix}_distribution.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Distribution plot saved as {output_file}")
    plt.close()


def plot_transition_matrix(analysis: Dict[str, Any], filename_prefix: str = 'process') -> None:
    """Plot state transition matrix"""
    if 'transitions' not in analysis or not analysis['transitions']:
        return
    
    # All possible states
    states = ['In Process', 'Paused/Finished', 'Total Stop', 'UNKNOWN']
    matrix = np.zeros((len(states), len(states)))
    
    for transition, count in analysis['transitions'].items():
        parts = transition.split(' → ')
        if len(parts) == 2:
            from_state, to_state = parts
            if from_state in states and to_state in states:
                i = states.index(from_state)
                j = states.index(to_state)
                matrix[i][j] = count
    
    # Normalize to probabilities
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix_norm = matrix / row_sums
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(matrix_norm, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(len(states)))
    ax.set_yticks(np.arange(len(states)))
    ax.set_xticklabels(states, fontsize=10)
    ax.set_yticklabels(states, fontsize=10)
    
    # Rotate x labels for readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    for i in range(len(states)):
        for j in range(len(states)):
            ax.text(j, i, f'{matrix_norm[i, j]:.2f}',
                   ha="center", va="center", color="black", fontsize=10)
    
    ax.set_title('State Transition Probabilities', fontsize=14, fontweight='bold')
    ax.set_xlabel('To State', fontsize=12)
    ax.set_ylabel('From State', fontsize=12)
    
    plt.colorbar(im, ax=ax, label='Probability')
    plt.tight_layout()
    output_file = f'{filename_prefix}_transitions.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Transition matrix saved as {output_file}")
    plt.close()


def generate_report(data: Dict[str, Any]) -> None:
    """Generate comprehensive text report"""
    print("\n" + "="*70)
    print("PROCESS STATUS MONITORING - ANALYSIS REPORT")
    print("="*70)
    print(f"\nReport Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Data Collected: {data.get('timestamp', 'Unknown')}")
    
    # Overall process statistics
    print(f"\n{'='*70}")
    print("OVERALL PROCESS ANALYSIS")
    print(f"{'='*70}")
    
    print(f"\nCurrent State: {data.get('current_state', 'Unknown')}")
    print(f"Current Duration: {data.get('current_duration', 0):.2f}s")
    
    process_history = data.get('process_history', [])
    
    if process_history:
        analysis = analyze_process_history(process_history)
        
        if analysis:
            print(f"\nTotal State Changes: {analysis['total_states']}")
            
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
                    pattern_str = ' → '.join(pattern)
                    print(f"  {i}. {pattern_str}: {count} occurrences")
            
            # Transitions
            if analysis['transitions']:
                print(f"\nState Transitions:")
                total_transitions = sum(analysis['transitions'].values())
                sorted_trans = sorted(analysis['transitions'].items(), 
                                    key=lambda x: x[1], reverse=True)
                for transition, count in sorted_trans[:10]:
                    percentage = (count / total_transitions) * 100
                    print(f"  {transition}: {count} ({percentage:.1f}%)")
    
    # Color-specific data_generated
    colors_data = data.get('colors', {})
    if colors_data:
        print(f"\n{'='*70}")
        print("COLOR INDICATOR ANALYSIS")
        print(f"{'='*70}")
        
        for color_name, color_info in colors_data.items():
            print(f"\n{color_name.upper()} ({color_info.get('state_label', '')})")
            print("-" * 40)
            
            stats = color_info.get('statistics', {})
            print(f"  Active: {'Yes' if stats.get('is_active') else 'No'}")
            print(f"  Total Active Time: {stats.get('total_active_time', 0):.2f}s")
            print(f"  Activation Count: {stats.get('activation_count', 0)}")
            print(f"  Total Events: {stats.get('total_events', 0)}")
    
    print(f"\n{'='*70}\n")


def main() -> None:
    """Main analysis function"""
    filename = 'process_status_data.json' if len(sys.argv) < 2 else sys.argv[1]
    
    print(f"Loading data_generated from {filename}...")
    data = load_data(filename)
    
    if not data:
        print("\n💡 Tip: Run the monitor first and save data_generated using:")
        print("   python integrated_monitor.py")
        print("   (Press S to save, or Q to quit and save)")
        return
    
    print("✅ Data loaded successfully!")
    print("\nAnalyzing data_generated...")
    
    # Generate text report
    generate_report(data)
    
    # Generate visualizations
    process_history = data.get('process_history', [])
    
    if process_history and len(process_history) > 0:
        print("\nGenerating visualizations...")
        
        analysis = analyze_process_history(process_history)
        
        plot_process_timeline(process_history)
        plot_duration_histograms(process_history)
        plot_state_distribution(data)
        
        if analysis:
            plot_transition_matrix(analysis)
        
        print("\n" + "="*70)
        print("✅ Analysis complete!")
        print("="*70)
        print("\nGenerated files:")
        print("  📊 process_timeline.png - State changes over time")
        print("  📊 process_durations.png - Duration histograms")
        print("  📊 process_distribution.png - State distribution")
        print("  📊 process_transitions.png - Transition probabilities")
        print("="*70 + "\n")
    else:
        print("\n⚠️  No process history data_generated found in file.")
        print("   Make sure to run the monitor and collect some data_generated first.")


if __name__ == "__main__":
    main()
