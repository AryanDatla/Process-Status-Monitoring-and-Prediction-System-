#!/usr/bin/env python3
"""
Process Status Monitor - Launcher
Simple script to start the monitoring system
"""

import sys
import os
from src.system_1.integrated_monitor import IntegratedProcessMonitor

def clear_screen():
    """Clear the terminal screen"""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_header():
    """Print the application header"""
    print("="*70)
    print("         PROCESS STATUS MONITORING SYSTEM")
    print("="*70)
    print()


def check_dependencies():
    """Check if required packages are installed"""
    try:
        import cv2
        import numpy
        import sklearn
        return True
    except ImportError as e:
        print("❌ Missing dependencies!")
        print(f"\nError: {e}")
        print("\nPlease install required packages:")
        print("  pip install -r requirements.txt")
        print("\nOr manually:")
        print("  pip install opencv-python numpy scikit-learn matplotlib pandas")
        return False


def check_camera():
    """Check if camera is available"""
    # noinspection PyBroadException
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cap.release()
            return True
        return False
    except:
        return False


def run_process_monitor():
    """Run the integrated process status monitor"""
    clear_screen()
    print_header()
    print("Starting PROCESS STATUS MONITOR...")
    print("\nMonitoring States:")
    print("  🟢 GREEN   = In Process")
    print("  🟡 YELLOW  = Paused/Finished")
    print("  🔴 RED     = Total Stop")
    print("\nControls:")
    print("  Q - Quit | S - Save | R - Reset | M - Masks | P - Predictions")
    print("\n" + "="*70)
    print("Initializing...\n")
    
    try:

        monitor = IntegratedProcessMonitor()
        monitor.run()
    except FileNotFoundError:
        print("\n❌ Error: integrated_monitor.py not found!")
        print("Make sure all files are in the same directory.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nIf this is a camera error, check:")
        print("  1. Camera is connected")
        print("  2. No other app is using the camera")
        print("  3. Camera permissions are granted")


def run_basic_detector():
    """Run the basic process status detector"""
    clear_screen()
    print_header()
    print("Starting BASIC PROCESS DETECTOR...")
    print("\nMonitoring States:")
    print("  🟢 GREEN   = In Process")
    print("  🟡 YELLOW  = Paused/Finished")
    print("  🔴 RED     = Total Stop")
    print("\nControls:")
    print("  Q - Quit | S - Save | R - Reset | M - Masks | C - Calibrate")
    print("\n" + "="*70)
    print("Initializing...\n")
    
    try:
        from src.system_1.process_status_detector import main

        main()
    except FileNotFoundError:
        print("\n❌ Error: process_status_detector.py not found!")
        print("Make sure all files are in the same directory.")
    except Exception as e:
        print(f"\n❌ Error: {e}")


def run_generic_detector():
    """Run the generic color state detector"""
    clear_screen()
    print_header()
    print("Starting GENERIC COLOR DETECTOR...")
    print("\nDetecting Colors: RED and GREEN")
    print("States: ON, OFF, BLINK")
    print("\nControls:")
    print("  Q - Quit | S - Save | R - Reset | M - Masks")
    print("\n" + "="*70)
    print("Initializing...\n")
    
    try:
        from src.system_2.color_state_detector import main
        main()
    except FileNotFoundError:
        print("\n❌ Error: color_state_detector.py not found!")
        print("Make sure all files are in the same directory.")
    except Exception as e:
        print(f"\n❌ Error: {e}")


def run_test_system():
    """Run the test system without camera"""
    clear_screen()
    print_header()
    print("Starting TEST SYSTEM (No Camera Required)...")
    print("\nThis will test the prediction system with simulated data.")
    print("\n" + "="*70)
    print()
    
    try:
        from src.system_2.test_system import run_all_tests
        run_all_tests()
    except FileNotFoundError:
        print("\n❌ Error: test_system.py not found!")
        print("Make sure all files are in the same directory.")
    except Exception as e:
        print(f"\n❌ Error: {e}")


def run_data_analysis():
    """Run data analysis on saved files"""
    clear_screen()
    print_header()
    print("DATA ANALYSIS TOOL")
    print("\n" + "="*70)
    
    # List available JSON files
    import glob
    json_files = glob.glob("*.json")
    
    if not json_files:
        print("\n❌ No saved data files found!")
        print("\nRun the monitor first and save data (press S key)")
        input("\nPress Enter to continue...")
        return
    
    print("\nAvailable data files:")
    for i, file in enumerate(json_files, 1):
        print(f"  {i}. {file}")
    
    print(f"  {len(json_files) + 1}. Cancel")
    
    try:
        choice = input(f"\nSelect file (1-{len(json_files) + 1}): ").strip()
        choice_num = int(choice)
        
        if 1 <= choice_num <= len(json_files):
            filename = json_files[choice_num - 1]
            print(f"\nAnalyzing {filename}...\n")
            print("="*70 + "\n")
            
            try:
                from src.system_2.analyze_data import main
                # Temporarily override sys.argv to pass filename
                original_argv = sys.argv
                sys.argv = ['analyze_data.py', filename]
                main()
                sys.argv = original_argv
            except FileNotFoundError:
                print("\n❌ Error: analyze_data.py not found!")
            except Exception as e:
                print(f"\n❌ Error during analysis: {e}")
        else:
            return
            
    except (ValueError, IndexError):
        print("\n❌ Invalid selection!")
    
    input("\nPress Enter to continue...")


def main_menu():
    """Display main menu and handle user choice"""
    while True:
        clear_screen()
        print_header()
        
        # System check
        print("System Check:")
        deps_ok = check_dependencies()
        camera_ok = check_camera()
        
        if deps_ok:
            print("  ✅ Dependencies installed")
        else:
            print("  ❌ Dependencies missing")
        
        if camera_ok:
            print("  ✅ Camera detected")
        else:
            print("  ⚠️  Camera not detected (required for live monitoring)")
        
        print("\n" + "="*70)
        print("\nChoose an option:")
        print()
        print("  1. 🌟 Process Monitor with Predictions (RECOMMENDED)")
        print("     → Green/Yellow/Red states with ML predictions")
        print()
        print("  2. 📊 Basic Process Detector")
        print("     → Green/Yellow/Red states, no predictions")
        print()
        print("  3. 🔧 Generic Color Detector")
        print("     → Red/Green only, with blink detection")
        print()
        print("  4. 🧪 Test System (No Camera)")
        print("     → Test predictions with simulated data")
        print()
        print("  5. 📈 Analyze Saved Data")
        print("     → Generate reports and visualizations")
        print()
        print("  6. ❌ Exit")
        print()
        print("="*70)
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            if not deps_ok:
                print("\n❌ Please install dependencies first!")
                input("\nPress Enter to continue...")
                continue
            if not camera_ok:
                print("\n⚠️  Warning: Camera not detected!")
                confirm = input("Continue anyway? (y/n): ").strip().lower()
                if confirm != 'y':
                    continue
            run_process_monitor()
            
        elif choice == '2':
            if not deps_ok:
                print("\n❌ Please install dependencies first!")
                input("\nPress Enter to continue...")
                continue
            if not camera_ok:
                print("\n⚠️  Warning: Camera not detected!")
                confirm = input("Continue anyway? (y/n): ").strip().lower()
                if confirm != 'y':
                    continue
            run_basic_detector()
            
        elif choice == '3':
            if not deps_ok:
                print("\n❌ Please install dependencies first!")
                input("\nPress Enter to continue...")
                continue
            if not camera_ok:
                print("\n⚠️  Warning: Camera not detected!")
                confirm = input("Continue anyway? (y/n): ").strip().lower()
                if confirm != 'y':
                    continue
            run_generic_detector()
            
        elif choice == '4':
            if not deps_ok:
                print("\n❌ Please install dependencies first!")
                input("\nPress Enter to continue...")
                continue
            run_test_system()
            input("\nPress Enter to continue...")
            
        elif choice == '5':
            if not deps_ok:
                print("\n❌ Please install dependencies first!")
                input("\nPress Enter to continue...")
                continue
            run_data_analysis()
            
        elif choice == '6':
            clear_screen()
            print("\n" + "="*70)
            print("         Thank you for using Process Status Monitor!")
            print("="*70 + "\n")
            sys.exit(0)
            
        else:
            print("\n❌ Invalid choice! Please enter 1-6.")
            input("\nPress Enter to continue...")


def main():
    """Main entry point"""
    try:
        main_menu()
    except KeyboardInterrupt:
        clear_screen()
        print("\n" + "="*70)
        print("         Process Status Monitor - Interrupted")
        print("="*70 + "\n")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        input("\nPress Enter to exit...")
        sys.exit(1)


if __name__ == "__main__":
    main()
